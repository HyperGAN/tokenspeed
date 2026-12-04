# HyperGAN fork notes: gfx1151 (Strix Halo) support + Qwen4 ParticleGAN slider plan

This fork (of lightseekorg/tokenspeed, MIT) carries HyperGAN's work to run
TokenSpeed on consumer AMD RDNA 3.5 hardware — the Radeon 8065S iGPU
(`gfx1151`, Ryzen AI Max+ "Strix Halo") — and to serve Qwen4-35B-A3B with a
runtime ParticleGAN particle slider applied in the execution plane.

## What is in this branch

### 1. gfx1151 platform patch (working, verified)

`tokenspeed-kernel/python/tokenspeed_kernel/platform.py`: one line added to
the ROCm arch map in `_detect_rocm_platform()`:

```python
"gfx1151": ArchVersion(11, 5),  # RDNA 3.5 (Strix Halo, HyperGAN fork)
```

Without it, startup aborts with:

```
RuntimeError: Detected unsupported AMD GPU architecture 'gfx1151';
current support list: gfx1201, gfx1250, gfx950
```

With it, the platform layer reports `vendor=amd, arch=11.5` and the empty
tensor-core feature set — the same portable path upstream sanctions for
gfx1201 (`_get_rocm_sm_features` advertises tensor-core features only for
gfx950/gfx1250). PLE host offloading remains unavailable on ROCm
(`ple_lookup.py` requires CUDA UVA); keep PLE resident.

### 2. FP8 block checkpoint converter (working, verified)

`tools/quantize_qwen4_fp8_block.py` converts a BF16 Qwen4-35B-A3B
safetensors checkpoint into the FP8 layout of the official
`Qwen/Qwen4-35B-A3B-FP8` release:

- Only MoE experts and the PLE table are FP8; everything else stays BF16
  (the official design — 809-entry `modules_to_not_convert`).
- Fused expert stacks are split per expert (`gate` = first half of the fused
  `gate_up_proj` rows, `up` = second half) and block-quantized 128x128 E4M3
  with float32 `weight_scale_inv = amax/448` (the dequant multiplier).
  Measured worst relative Frobenius error vs BF16: 2.66% (the E4M3 floor).
- The PLE table is FP8 with one checkpoint-wide scale stored as
  `...ngram_embedding.weight_scale`, the exact suffix the Qwen4 loader's
  `_load_ple_weight_scale` looks for.

Why: the BF16 checkpoint is 104.2 GiB; on a 192 GB unified-memory box it
cannot co-reside with any other tenant. The FP8 build is 55.2 GiB.

Serve it with ordinary FP8 execution:

```
ts serve --model <fp8-checkpoint> --quantization fp8 --dtype bfloat16 \
  --gpu-memory-utilization 0.60 --max-model-len 2048 --max-num-seqs 8
```

Do NOT use `--quantization w8a16_fp8_block` on this arch: no MoE kernel
advertises that scheme on the portable path, and startup fails with
`NoKernelFoundError: No kernel found for moe.apply
(weight_dtype='w8a16_fp8_block', ...)` — as `docs/`' w8a16 notes predict.

## Feasibility result on gfx1151 (2026-12-04)

Environment: Framework Desktop, 192 GB unified RAM, ROCm 7.2,
torch 2.14.0+rocm7.2, tokenspeed-kernel-amd 0.1.4, tokenspeed-triton
3.9.10, tokenspeed-engine 0.1.1, installed per `docker/Dockerfile.amd`
from the lightseek nightly indexes.

Verified working, repeatedly, on the Radeon 8065S:

- Full stack installs and `ts env` reports the GPU (compute capability 11.5).
- Platform detection after the patch (above).
- FP8 checkpoint load: `Load weight end.
  type=Qwen4MoeForConditionalGeneration, dtype=torch.bfloat16`
  (~52 GiB device footprint).
- KV cache allocation (sized adaptively from free memory).
- Kernel startup warmup (~27 s for 8192 prefill tokens).
- Decode batch capture and prefill bucket capture. HIP graph captures are
  no-ops on this path ("The CUDA Graph is empty" warnings); execution is
  eager.

NOT yet verified: end-to-end generation. On the shared test box, every
startup attempt died silently in the capture window from host/device
memory contention with co-tenant services (a ~50 GiB llama.cpp seat, a
~19 GiB GLiDE server, and a crash-respawning Strata service peaking at
~78 GiB every ~36 s — kernel OOM events on record), never from a
TokenSpeed/gfx1151 error: no arch rejection, no kernel-selection failure,
no load error on the FP8 path after the platform patch. To finish the
gate, serve on a quiet box (or with co-tenants stopped) using the command
above and POST to `/v1/completions`.

## ParticleGAN slider integration — design (not yet wired)

Target artifact: `particle.safetensors`, format `text-vibe-routed-v2`
(particlegan 0.16.0, preset unified_v17, 448 updates), for
Qwen4-35B-A3B layer 39 (the last indexed-attention layer),
targets `self_attn.q/k/v/o_proj`, default strength 1.25.

The forward math is the production core's
(`HyperGAN/particle-sliders`, `particle_sliders/routed_mixer.py` +
`reference.py::RoutedMLP`) — replicated exactly, per branch `b` with host
projection input `x` (NOT the projection output):

```
h     = down_b(x.float())                       # Linear(in, 8), no bias
q     = router_b(h)                             # MLP 8->16->16->16->4, LeakyReLU(0.2)
w     = softmax(q @ particles.T / sqrt(4))      # particles: shared [128, 4]
z     = w @ particles                           # [.., 4]
delta = up_b(net_b(cat(h, z)))                  # net: MLP 12->48->48->48->8; up: Linear(8, out)
out   = proj_out + strength * delta.to(proj_out.dtype)
```

`particles` is one bank shared by all four branches. Strength semantics
are the core's `Mixer` hook semantics: strength multiplies the branch
output; strength == 0 returns the base output untouched (bit-exact).

Wiring points in this codebase: layer 39 is an indexed-attention layer in
`python/tokenspeed/runtime/models/qwen4_exp.py` (built on the qwen3_5
attention). q/k/v deltas apply to the corresponding slices of the fused
`qkv_proj` output (branch inputs are the shared pre-projection hidden
state); the o delta applies to the `o_proj` output (branch input is the
pre-o attention output). Per-token strengths are gathered from the batch's
request mapping at that layer.

### Thinking-optional application (required design)

Qwen4 emits a thinking segment before its response. Slider application to
thinking is a separate choice from application to the response:

- Track per-sequence think state from the token stream: initial state from
  the prompt's last think marker (think-start / think-end token ids from
  the tokenizer/chat template); transitions on generated think-end (->
  response) and think-start (-> thinking).
- Two strengths: `strength` (response positions) and `thinking_strength`
  (thinking positions). Server defaults via
  `--particle-slider-strength` / `--particle-slider-thinking-strength`;
  per-request overrides via `particle_strength` /
  `particle_thinking_strength` request fields.
- `thinking_strength: 0` = thinking runs on the pure base model while the
  response still gets the slider. Global strength 0 = base-exact
  everywhere (skip the branch arithmetic entirely).

Verification matrix once serving works: (a) `thinking_strength` 0 vs 1.25
with response strength fixed -> thinking segment identical to base,
responses diverge; (b) both 1.25 -> both segments diverge from base;
(c) coherence in all modes; plus strength 0 vs 1.25 divergence and
uncensored-behavior spot checks against the base checkpoint.
