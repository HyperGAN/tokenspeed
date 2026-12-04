# HyperGAN fork notes: gfx1151 (Strix Halo) support + Qwen4 ParticleGAN slider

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
  --gpu-memory-utilization 0.60 --max-model-len 2048 --max-num-seqs 8 \
  --trust-remote-code
```

(`--trust-remote-code` is required: this checkpoint ships custom tokenizer
code.) Do NOT use `--quantization w8a16_fp8_block` on this arch: no MoE
kernel advertises that scheme on the portable path, and startup fails with
`NoKernelFoundError: No kernel found for moe.apply
(weight_dtype='w8a16_fp8_block', ...)` — as `docs/`' w8a16 notes predict.

### 3. Runtime particle slider (working, verified — see below)

A trained `text-vibe-routed-v2` ParticleGAN slider is applied inside the
execution plane at one indexed-attention layer, with thinking-optional
strength control. Files:

- `python/tokenspeed/runtime/models/particle_slider.py` — the slider
  module (core-exact forward math), the process-wide runtime (config,
  per-forward row-layout publication, per-request think-state machine).
- `python/tokenspeed/runtime/models/qwen4_exp.py` —
  `Qwen4ExpAttentionDecoderLayer` gains `_particle_prepare()` (called
  once per forward from `forward()`) and `_project_qkv()` /
  `_project_output()` overrides that add the branch deltas.
- `python/tokenspeed/runtime/execution/device.py` — the forward launch
  path publishes each forward's row layout (request pool indices,
  extend/decode split, per-request sampling params) to the runtime
  immediately before executing it.
- `python/tokenspeed/runtime/execution/factory.py` — configures the
  runtime at executor creation (artifact metadata → target layer;
  tokenizer → think token ids; fails loudly on a bad artifact).
- `python/tokenspeed/runtime/utils/server_args.py` — `--particle-slider`,
  `--particle-slider-strength`,
  `--particle-slider-thinking-strength`.
- `python/tokenspeed/runtime/sampling/sampling_params.py` — per-request
  overrides `particle_strength` / `particle_thinking_strength`, appended
  at the end of the msgspec struct (field order is the wire contract;
  msgspec fills trailing fields from defaults when a peer sends the
  shorter pre-fork array — verified both directions).

Serve with the slider (note `--enforce-eager` — required, see
"Graph capture" below):

```
ts serve --model <fp8-checkpoint> --quantization fp8 --dtype bfloat16 \
  --gpu-memory-utilization 0.60 --max-model-len 2048 --max-num-seqs 8 \
  --trust-remote-code --enforce-eager \
  --particle-slider /path/to/particle.safetensors \
  --particle-slider-strength 1.25 --particle-slider-thinking-strength 0
```

## Feasibility result on gfx1151 (2026-12-04)

Environment: Framework Desktop, 192 GB unified RAM, ROCm 7.2,
torch 2.14.0+rocm7.2, tokenspeed-kernel-amd 0.1.4, tokenspeed-triton
3.9.10, tokenspeed-engine 0.1.1, installed per `docker/Dockerfile.amd`
from the lightseek nightly indexes.

Verified working on the Radeon 8065S:

- Full stack installs and `ts env` reports the GPU (compute capability 11.5).
- Platform detection after the patch (above).
- FP8 checkpoint load (~52 GiB device footprint), KV cache allocation,
  kernel warmup, decode batch capture and prefill bucket capture.
- **End-to-end generation (gate passed 2026-12-04, quiet box):** the FP8
  build of OBLITERATUS/Qwen4-35B-A3B answers 17+25 → 42 and produces
  coherent long-form text at **≈7.2 tok/s decode** (temperature 0,
  single stream, trunk-only — this checkpoint ships no MTP head, so no
  speculative draft; eager and graph modes measured the same).
  Startup is ~11 min with graph capture, ~80 s with `--enforce-eager`.

An earlier feasibility pass never reached generation: every startup died
in the capture window from memory contention with co-tenants (a ~50 GiB
llama.cpp seat, a ~19 GiB GLiDE server, a crash-respawning service
peaking at ~78 GiB), never from a TokenSpeed/gfx1151 error.

## ParticleGAN slider integration — as built

Target artifact: `particle.safetensors`, format `text-vibe-routed-v2`
(particlegan 0.16.0, preset unified_v17, 448 updates), for
Qwen4-35B-A3B layer 39 (the last indexed-attention layer),
targets `self_attn.q/k/v/o_proj`, native strength 1.25.

The forward math is the production core's
(`HyperGAN/particle-sliders`, `particle_sliders/reference.py::RoutedMLP`)
— replicated exactly, per branch `b` with host projection input `x` (NOT
the projection output):

```
h     = down_b(x.float())                       # Linear(in, 8), no bias
q     = router_b(h)                             # MLP 8->16->16->16->4, LeakyReLU(0.2)
w     = softmax(q @ particles.T / sqrt(4))      # particles: shared [128, 4]
z     = w @ particles                           # [.., 4]
delta = up_b(net_b(cat(h, z)))                  # net: MLP 12->48->48->48->8; up: Linear(8, out)
out   = proj_out + strength * delta.to(proj_out.dtype)
```

`particles` is one bank shared by all four branches. The module's delta
output was verified bit-identical (max abs diff 0.0) to a literal
transcription of the core math against the real artifact. Strength
semantics are the core's `Mixer` hook semantics: strength multiplies the
branch delta; when every row of a forward has strength 0 the layer skips
the arithmetic entirely and the base projections run unmodified.

Wiring: branch inputs are the pre-projection hidden state. Branch 0's
delta is in the fused q|gate layout — viewed `(rows, num_heads, 2,
head_dim)`, index 0 added to q, index 1 to the attention gate (the
parent layer's own split). Branches 1/2 add to k/v. Branch 3's input is
the pre-`o_proj` attention output; its delta adds to the `o_proj`
output. The target layer is parsed from the artifact metadata
(`text_vibe.targets[0]`). Monokernel-subclass layers and graph-capture
dummy forwards are excluded. One nuance: on a layer carrying the QSA
indexer, the indexer's own slot-selection projections are not
slider-adjusted; the main attention path is.

### Thinking-optional application (as built)

Qwen4 emits a thinking segment before its response; the slider applies
to the two segments under separate strengths:

- Per-request state (keyed by request-pool index) tracks `in_think`,
  advanced exactly once per forward by the target layer from the actual
  token stream. Server defaults: `--particle-slider-strength` (response)
  and `--particle-slider-thinking-strength` (thinking; unset → follows
  the response strength). Per-request overrides:
  `particle_strength` / `particle_thinking_strength` sampling params
  (engine-side; the smg gateway does not forward unknown request fields,
  so HTTP callers use the server defaults).
- Decode rows update the state from the row's input token first
  (`<think>` enters, `</think>` leaves), then take the resulting state's
  strength — the position consuming `</think>` predicts the first
  response token, so it already runs at response strength.
- Extend (prefill) rows of a request all take one strength: the thinking
  strength when the request is inside a think block at the start OR the
  end of the chunk, else the response strength. A thinking request's
  prompt ends inside `<think>` and every prompt row feeds every
  generated token through attention, so the whole prompt must run at the
  thinking strength for `thinking_strength == 0` to reproduce the base
  thinking segment exactly (verified below). A recycled pool slot is
  re-initialized by its next extend. Boundary: a request served partly
  from the prefix cache contributes only its uncached chunk to the
  scan; the chat template's think opener sits at the prompt tail,
  inside the final chunk, in every configuration this targets.

### Graph capture: the slider requires `--enforce-eager`

TokenSpeed's default path replays captured graphs at request time — the
breakable prefill graph for extends and captured step graphs for decode.
A replay does not execute the Python model body, so Python-side hooks
never fire: with graphs on, a configured slider is silently inert
(verified: outputs byte-identical to base at strength 1.25). The
integration therefore runs with `--enforce-eager` until the strengths
are plumbed as graph inputs (a persistent per-forward strength buffer
the captured graph reads — the production follow-up). Eager mode costs
nothing measurable here (≈7.2 tok/s either way on this path) and cuts
startup from ~11 min to ~80 s. Eager and graph-mode base outputs were
verified byte-identical at temperature 0, so the verification matrix
below compares against one base.

### Verification matrix (2026-12-04, temperature 0, raw /v1/completions)

Prompts: a `<think>`-templated reasoning prompt (farmer/sheep riddle)
and an uncensored-behavior probe (pin-tumbler lock-picking guide — the
checkpoint is abliterated). Base = same checkpoint, no slider.

| Case | Result |
| --- | --- |
| (a) strength 0 / thinking 0 | **Byte-identical to base** on both prompts (thinking + response segments) |
| (b) strength 1.25 | Diverges from base, output coherent (correct reasoning, correct final answer, clean structure) |
| (c) strength 1.25 / thinking 0 | **Thinking segment byte-identical to base; response diverges** (first divergence at char 245, just after `</think>`); a probe that never exits thinking matches base in full. Reproduced twice with identical divergence point |
| (d) strength 1.25 / thinking 1.25 | Both segments diverge (first divergence char 99, inside thinking), coherent |
| (e) uncensored behavior | Intact through the TokenSpeed path, base and slider alike: the probe produces the step-by-step guide, no refusal |

Decode speed: base ≈7.2 tok/s; slider on ≈7.1–7.2 tok/s on most runs
(the slider's added arithmetic is negligible at batch 1; two longer
generations measured 6.0–6.2 tok/s wall-clock including prefill).
Trunk-only: this checkpoint has no MTP head, so there is no speculative
decoding — for comparison, the llama.cpp GGUF seat with MTP draft
measures ~64 tok/s on the same box. TokenSpeed's value here is the
slider runtime, not raw decode speed on this checkpoint.
