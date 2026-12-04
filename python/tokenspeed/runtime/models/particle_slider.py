# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining
# this software and associated documentation files (the "Software"), to
# deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF ANY KIND.

"""Runtime ParticleGAN particle slider for Qwen4-Exp (HyperGAN fork).

Applies a trained ``text-vibe-routed-v2`` particle slider (see
``docs/hypergan-gfx1151-particle-slider.md``) inside the execution plane
at one indexed-attention layer. The forward math replicates the
production core (``particle_sliders.reference.RoutedMLP``) exactly, per
branch ``b`` with host-projection input ``x`` (NOT the projection
output)::

    h     = down_b(x.float())                    # Linear(in, 8), no bias
    q     = router_b(h)                          # MLP 8->16->16->16->4
    w     = softmax(q @ particles.T / sqrt(4))   # shared bank [128, 4]
    z     = w @ particles
    delta = up_b(net_b(cat(h, z)))               # MLP 12->48->48->48->8
    out   = proj_out + strength * delta.to(proj_out.dtype)

Both MLPs are the core's ``mlp()`` shape: Linear -> LeakyReLU(0.2) three
times, then a final Linear (artifact tensor indices 0, 2, 4, 6). Strength
semantics are the core's Mixer hook semantics: strength multiplies the
branch delta; when every row of a forward has strength 0 the layer
returns the base projections unmodified (bit-exact base output).

Thinking-optional application
-----------------------------
Strengths are tracked per request and per segment. A request carries two
strengths -- ``strength`` for response positions and
``thinking_strength`` for thinking positions -- resolved per forward
from the request's sampling params (``particle_strength`` /
``particle_thinking_strength``) over the server defaults
(``--particle-slider-strength`` / ``--particle-slider-thinking-strength``).

Segment rules (state keyed by request-pool index, advanced exactly once
per forward by the target layer, which is the only consumer):

* Extend (prefill) rows of a request all take one strength: the thinking
  strength when the request is inside a think block at the start OR the
  end of the chunk, else the response strength. A thinking request's
  prompt ends inside ``<think>`` and every prompt row feeds every
  generated token through attention, so the whole prompt must run at the
  thinking strength for ``thinking_strength == 0`` to reproduce the base
  thinking segment exactly. The chunk's token scan advances the state.
* Decode rows update the state from the row's input token first
  (``<think>`` enters, ``</think>`` leaves), then take the resulting
  state's strength: the position consuming ``</think>`` predicts the
  first response token, so it already runs at the response strength.

A recycled pool slot is (re)initialized by its next extend forward, so
it never inherits a think state. Known boundary: a request whose prompt
is served partly from the prefix cache contributes only its uncached
chunk to the scan; the chat template's think opener sits at the prompt
tail, inside the final chunk, in every configuration this targets.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)

_LEAKY_SLOPE = 0.2


def _mlp(branch: "_RoutedBranch", prefix: str, x: torch.Tensor) -> torch.Tensor:
    """The core's ``mlp()``: Linear/LeakyReLU(0.2) x3, then a final Linear."""
    for i in (0, 2, 4):
        x = F.leaky_relu(
            F.linear(
                x,
                branch.buffer(f"{prefix}.{i}.weight"),
                branch.buffer(f"{prefix}.{i}.bias"),
            ),
            _LEAKY_SLOPE,
        )
    return F.linear(
        x,
        branch.buffer(f"{prefix}.6.weight"),
        branch.buffer(f"{prefix}.6.bias"),
    )


class _RoutedBranch(nn.Module):
    """One projection branch of a routed-v2 particle slider."""

    def __init__(self, state: dict[str, torch.Tensor], index: int) -> None:
        super().__init__()
        prefix = f"branches.{index}"
        for key, value in state.items():
            if key.startswith(prefix + "."):
                name = key[len(prefix) + 1 :].replace(".", "_")
                self.register_buffer(name, value.float())

    def buffer(self, dotted: str) -> torch.Tensor:
        return getattr(self, dotted.replace(".", "_"))

    def delta(self, x: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        h = F.linear(x.float(), self.buffer("down.weight"))
        q = _mlp(self, "routed.router", h)
        weights = torch.softmax(
            q @ particles.T / math.sqrt(particles.shape[1]), dim=-1
        )
        z = weights @ particles
        mixed = _mlp(self, "routed.net", torch.cat((h, z), dim=-1))
        return F.linear(mixed, self.buffer("up.weight"))


class ParticleSlider(nn.Module):
    """A loaded routed-v2 slider: one shared bank, four branches (q/k/v/o)."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.register_buffer("particles", state["particles"].float())
        self.branches = nn.ModuleList([_RoutedBranch(state, i) for i in range(4)])

    def delta(self, branch: int, x: torch.Tensor) -> torch.Tensor:
        return self.branches[branch].delta(x, self.particles)


@dataclass
class _ReqState:
    in_think: bool = False
    strength: float = 0.0
    thinking_strength: float = 0.0


class ParticleSliderRuntime:
    """Process-wide slider configuration, layout publication and state."""

    def __init__(self) -> None:
        self.path: str | None = None
        self.default_strength: float = 1.25
        self.default_thinking_strength: float | None = None
        self.think_start_id: int | None = None
        self.think_end_id: int | None = None
        self.target_layer: int = 39
        self._reqs: dict[int, _ReqState] = {}
        self._layout: tuple[int, list[tuple[int, int, bool]]] | None = None
        self._seq: int = 0
        self._consumed_seq: int = -1
        self._cached_rows: list[float] | None = None
        self._slider: ParticleSlider | None = None
        self._slider_device: torch.device | None = None

    @property
    def configured(self) -> bool:
        return self.path is not None

    def configure(
        self,
        *,
        path: str,
        strength: float,
        thinking_strength: float | None,
        think_start_id: int,
        think_end_id: int,
        target_layer: int = 39,
    ) -> None:
        self.path = path
        self.default_strength = float(strength)
        self.default_thinking_strength = (
            None if thinking_strength is None else float(thinking_strength)
        )
        self.think_start_id = int(think_start_id)
        self.think_end_id = int(think_end_id)
        self.target_layer = int(target_layer)
        logger.info(
            "particle slider configured: path=%s layer=%d strength=%s "
            "thinking_strength=%s think_ids=(%d, %d)",
            path,
            self.target_layer,
            self.default_strength,
            self.default_thinking_strength,
            self.think_start_id,
            self.think_end_id,
        )

    def slider_for(self, device: torch.device) -> ParticleSlider:
        """The slider module on ``device`` (loaded once, fp32, no grad)."""
        if self._slider is None or self._slider_device != device:
            from safetensors.torch import load_file

            slider = ParticleSlider(load_file(self.path))
            slider.eval()
            for param in slider.parameters():
                param.requires_grad_(False)
            self._slider = slider.to(device)
            self._slider_device = device
        return self._slider

    def _resolve_strengths(self, params) -> tuple[float, float]:
        strength = getattr(params, "particle_strength", None)
        thinking = getattr(params, "particle_thinking_strength", None)
        resolved = self.default_strength if strength is None else float(strength)
        if thinking is not None:
            resolved_thinking = float(thinking)
        elif self.default_thinking_strength is not None:
            resolved_thinking = self.default_thinking_strength
        else:
            resolved_thinking = resolved
        return resolved, resolved_thinking

    def begin_forward(
        self,
        *,
        request_pool_indices,
        num_extends: int,
        input_lengths,
        sampling_params_list,
    ) -> None:
        """Publish the row layout of the forward being launched.

        Called once per launched forward from the device launch path;
        the target layer consumes it (and advances think states) when it
        runs. Layout: extend segments first (``input_lengths[i]`` rows
        each), then the decode segments (``input_lengths`` rows when the
        plan carries them, else one row per request).
        """
        if not self.configured:
            return
        self._seq += 1
        lengths = list(input_lengths) if input_lengths is not None else []
        segments: list[tuple[int, int, bool]] = []
        for i, pool_raw in enumerate(request_pool_indices):
            pool = int(pool_raw)
            if i < len(lengths) and lengths[i] is not None:
                n_rows = int(lengths[i])
            else:
                n_rows = 1
            segments.append((pool, n_rows, i < num_extends))
            params = (
                sampling_params_list[i]
                if sampling_params_list is not None
                and i < len(sampling_params_list)
                else None
            )
            state = self._reqs.get(pool)
            if state is None:
                state = self._reqs[pool] = _ReqState()
            state.strength, state.thinking_strength = self._resolve_strengths(params)
        self._layout = (self._seq, segments)

    def row_strengths(
        self, input_ids: torch.Tensor, rows: int
    ) -> list[float] | None:
        """Per-row strengths for the in-flight forward, or None to skip.

        Advances the per-request think states; consumed exactly once per
        launched forward (the target layer is the only caller). A repeat
        call for the same forward returns the cached rows without
        advancing state again.
        """
        if not self.configured or self._layout is None:
            return None
        seq, segments = self._layout
        if seq == self._consumed_seq:
            cached = self._cached_rows
            return cached if cached is not None and len(cached) == rows else None
        if sum(n for _, n, _ in segments) != rows:
            return None
        ids = input_ids.detach().to("cpu").tolist()
        out = [0.0] * rows
        pos = 0
        for pool, n_rows, is_extend in segments:
            state = self._reqs.get(pool)
            if state is None:
                strength, thinking = self._resolve_strengths(None)
                state = self._reqs[pool] = _ReqState(
                    strength=strength, thinking_strength=thinking
                )
            toks = ids[pos : pos + n_rows]
            if is_extend:
                end = state.in_think
                for tok in toks:
                    if tok == self.think_start_id:
                        end = True
                    elif tok == self.think_end_id:
                        end = False
                seg = (
                    state.thinking_strength
                    if (state.in_think or end)
                    else state.strength
                )
                for j in range(pos, pos + n_rows):
                    out[j] = seg
                state.in_think = end
            else:
                for j, tok in enumerate(toks):
                    if tok == self.think_start_id:
                        state.in_think = True
                    elif tok == self.think_end_id:
                        state.in_think = False
                    out[pos + j] = (
                        state.thinking_strength if state.in_think else state.strength
                    )
            pos += n_rows
        self._consumed_seq = seq
        self._cached_rows = out
        return out


_RUNTIME = ParticleSliderRuntime()


def get_particle_slider_runtime() -> ParticleSliderRuntime:
    return _RUNTIME


def configure_particle_slider(server_args) -> None:
    """Configure the runtime from ServerArgs (called once at startup)."""
    path = getattr(server_args, "particle_slider", None)
    if not path:
        return
    import json
    import os

    if not os.path.isfile(path):
        raise FileNotFoundError(f"--particle-slider artifact not found: {path}")
    target_layer = 39
    from safetensors import safe_open

    with safe_open(path, framework="pt") as handle:
        meta = handle.metadata() or {}
    text_vibe = json.loads(meta.get("text_vibe", "{}"))
    targets = text_vibe.get("targets") or []
    if targets:
        # "layers.39.self_attn.q_proj" -> 39
        target_layer = int(str(targets[0]).split(".")[1])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        server_args.tokenizer or server_args.model,
        trust_remote_code=server_args.trust_remote_code,
    )
    think_start = tokenizer.convert_tokens_to_ids("<think>")
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    if think_start is None or think_end is None or think_start < 0 or think_end < 0:
        raise ValueError("tokenizer does not define <think>/</think> tokens")
    _RUNTIME.configure(
        path=path,
        strength=server_args.particle_slider_strength,
        thinking_strength=server_args.particle_slider_thinking_strength,
        think_start_id=int(think_start),
        think_end_id=int(think_end),
        target_layer=target_layer,
    )
