"""Offline FP8 conversion of the OBLITERATED Qwen4 checkpoint, mirroring the
official Qwen/Qwen4-35B-A3B-FP8 checkpoint layout exactly:

- MoE experts: fused stacks split into per-expert tensors with official
  names (...mlp.experts.{e}.{gate,up,down}_proj.weight), each block-quantized
  128x128 E4M3 with a float32 `.weight_scale_inv` (= amax/448, the dequant
  multiplier, per TokenSpeed modelopt_mixed.py).
- PLE n-gram table: FP8 codes with ONE checkpoint-wide scale stored as
  `...ple.ple_embedding.ngram_embedding.weight_scale` (the name TokenSpeed's
  _load_ple_weight_scale looks for; "checkpoint-wide scale for split,
  pre-quantized PLE shards").
- Everything else: BF16 passthrough, byte-identical values.
- config.json gains the official FP8 quantization_config verbatim.

Processing is per OUTPUT shard (bounded RAM). Every quantized expert matrix
is verified by dequantization (relative Frobenius error reported).
"""
import json
import math
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import snapshot_download

SRC = sys.argv[1] if len(sys.argv) > 1 else "/srv/hub/models/qwen4-obliterated-src"
DST = sys.argv[2] if len(sys.argv) > 2 else "/srv/hub/models/qwen4-obliterated-fp8block"
BS = 128
E4M3_MAX = 448.0

PLE_MARK = "ple.ple_embedding.ngram_embedding"
EXPERT_GATE_UP = ".mlp.experts.gate_up_proj"
EXPERT_DOWN = ".mlp.experts.down_proj"
OUT_SHARDS = [
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
]


def quantize_2d(w: torch.Tensor):
    w = w.float()
    n, k = w.shape
    nb, kb = math.ceil(n / BS), math.ceil(k / BS)
    wp = torch.zeros(nb * BS, kb * BS, dtype=torch.float32)
    wp[:n, :k] = w
    blocks = wp.view(nb, BS, kb, BS)
    amax = blocks.abs().amax(dim=(1, 3))
    s = (amax / E4M3_MAX).clamp(min=1e-12)
    codes = (blocks / s[:, None, :, None]).view(nb * BS, kb * BS)[:n, :k]
    return codes.to(torch.float8_e4m3fn).contiguous(), s.float().contiguous()


def dequant_2d(codes: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    nb, kb = s.shape
    cp = torch.zeros(nb * BS, kb * BS, dtype=torch.float32)
    cp[:n, :k] = codes.float()
    blocks = cp.view(nb, BS, kb, BS)
    return (blocks * s[:, None, :, None]).view(nb * BS, kb * BS)[:n, :k]


def layer_of(name: str) -> int | None:
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def out_shard_for(name: str) -> str:
    layer = layer_of(name)
    if layer is not None:
        if layer < 14:
            return OUT_SHARDS[0]
        if layer < 28:
            return OUT_SHARDS[1]
    return OUT_SHARDS[2]


def main() -> None:
    t0 = time.time()
    os.makedirs(DST, exist_ok=True)

    off = snapshot_download("Qwen/Qwen4-35B-A3B-FP8", allow_patterns=["config.json"])
    off_cfg = json.load(open(off + "/config.json"))
    quant_cfg = off_cfg["quantization_config"]

    idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
    src_shard_of = idx["weight_map"]

    # ---- Pass 0: global amax over the whole PLE n-gram table -------------
    ple_names = [n for n in src_shard_of if PLE_MARK in n and n.endswith(".weight")]
    print(f"PLE shard tensors: {len(ple_names)}", flush=True)
    ple_amax = 0.0
    by_shard: dict[str, list[str]] = {}
    for n in ple_names:
        by_shard.setdefault(src_shard_of[n], []).append(n)
    for shard, names in by_shard.items():
        with safe_open(os.path.join(SRC, shard), framework="pt") as f:
            for n in names:
                ple_amax = max(ple_amax, f.get_tensor(n).float().abs().max().item())
    ple_scale = ple_amax / E4M3_MAX
    print(f"PLE global amax={ple_amax:.4f} -> weight_scale={ple_scale:.6f}", flush=True)
    ple_scale_name = (
        ple_names[0].split(".ngram_embedding.")[0] + ".ngram_embedding.weight_scale"
    )

    # ---- Plan: which source tensors feed which output shard --------------
    plan: dict[str, list[str]] = {s: [] for s in OUT_SHARDS}
    for name in src_shard_of:
        if name.endswith(EXPERT_GATE_UP) or name.endswith(EXPERT_DOWN):
            plan[out_shard_for(name)].append(name)
        elif PLE_MARK in name and name.endswith(".weight"):
            plan[out_shard_for(name)].append(name)
        else:
            plan[out_shard_for(name)].append(name)
    plan[out_shard_for(ple_scale_name)].append(ple_scale_name)  # virtual entry

    new_map: dict[str, str] = {}
    total_bytes = 0
    worst: list[tuple[float, str]] = []
    n_expert_tensors = 0

    handles = {s: safe_open(os.path.join(SRC, s), framework="pt") for s in by_shard}
    all_src_shards = sorted(set(src_shard_of.values()))
    open_handles = {}
    for s in all_src_shards:
        open_handles[s] = safe_open(os.path.join(SRC, s), framework="pt")
        open_handles[s].__enter__()

    def get(name: str) -> torch.Tensor:
        return open_handles[src_shard_of[name]].get_tensor(name)

    try:
        for out_shard in OUT_SHARDS:
            out: dict[str, torch.Tensor] = {}

            def emit(name: str, tensor: torch.Tensor) -> None:
                nonlocal total_bytes
                out[name] = tensor
                new_map[name] = out_shard
                total_bytes += tensor.numel() * tensor.element_size()

            for name in plan[out_shard]:
                if name == ple_scale_name:
                    emit(name, torch.tensor(ple_scale, dtype=torch.float32))
                    continue
                t = get(name)
                if name.endswith(EXPERT_GATE_UP):
                    assert t.dim() == 3 and t.shape[1] % 2 == 0, (name, t.shape)
                    base = name[: -len(".experts.gate_up_proj")]
                    inter = t.shape[1] // 2
                    for e in range(t.shape[0]):
                        for proj, rows in (
                            ("gate_proj", t[e, :inter]),
                            ("up_proj", t[e, inter:]),
                        ):
                            codes, s = quantize_2d(rows)
                            dq = dequant_2d(codes, s)
                            rel = (
                                (dq - rows.float()).norm()
                                / rows.float().norm().clamp(min=1e-12)
                            ).item()
                            worst.append((rel, f"{base}.experts.{e}.{proj}"))
                            emit(f"{base}.experts.{e}.{proj}.weight", codes)
                            emit(f"{base}.experts.{e}.{proj}.weight_scale_inv", s)
                            n_expert_tensors += 1
                    del t
                elif name.endswith(EXPERT_DOWN):
                    assert t.dim() == 3, (name, t.shape)
                    base = name[: -len(".experts.down_proj")]
                    for e in range(t.shape[0]):
                        codes, s = quantize_2d(t[e])
                        dq = dequant_2d(codes, s)
                        rel = (
                            (dq - t[e].float()).norm()
                            / t[e].float().norm().clamp(min=1e-12)
                        ).item()
                        worst.append((rel, f"{base}.experts.{e}.down_proj"))
                        emit(f"{base}.experts.{e}.down_proj.weight", codes)
                        emit(f"{base}.experts.{e}.down_proj.weight_scale_inv", s)
                        n_expert_tensors += 1
                    del t
                elif PLE_MARK in name and name.endswith(".weight"):
                    codes = (t.float() / ple_scale).to(torch.float8_e4m3fn)
                    emit(name, codes.contiguous())
                    del t
                else:
                    emit(name, t)
            save_file(out, os.path.join(DST, out_shard), metadata={"format": "pt"})
            print(
                f"wrote {out_shard}: {len(out)} tensors ({time.time() - t0:.0f}s)",
                flush=True,
            )
            del out
    finally:
        for h in open_handles.values():
            h.__exit__(None, None, None)

    json.dump(
        {"metadata": {"total_size": total_bytes}, "weight_map": new_map},
        open(os.path.join(DST, "model.safetensors.index.json"), "w"),
        indent=1,
    )

    for fn in os.listdir(SRC):
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            continue
        src_p, dst_p = os.path.join(SRC, fn), os.path.join(DST, fn)
        if os.path.isfile(src_p):
            shutil.copy2(src_p, dst_p)

    cfg = json.load(open(os.path.join(DST, "config.json")))
    cfg["quantization_config"] = quant_cfg
    json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=1)

    worst.sort(reverse=True)
    print(f"per-expert quantized matrices: {n_expert_tensors}")
    print("worst relative errors (experts):")
    for rel, name in worst[:5]:
        print(f"  {rel:.4f}  {name}")
    print(f"total stored: {total_bytes / 2**30:.1f} GiB | elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
