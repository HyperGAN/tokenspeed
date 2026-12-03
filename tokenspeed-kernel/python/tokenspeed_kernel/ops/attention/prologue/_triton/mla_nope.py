# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Complete an absorbed NoPE query whose projected prefix is already FP8."""

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.jit
def _complete_query(
    query,
    q_pe,
    latent,
    key,
    query_row_stride,
    query_head_stride,
    q_pe_row_stride,
    q_pe_head_stride,
    latent_row_stride,
    key_row_stride,
    HEADS: tl.constexpr,
    RANK: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head_tile = tl.program_id(1).to(tl.int64)
    q_columns = head_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    k_columns = tl.arange(0, BLOCK_K)
    if ROPE > 0:
        heads = (q_columns // ROPE).to(tl.int64)
        channels = q_columns % ROPE
        q_sources = q_pe + row * q_pe_row_stride + heads * q_pe_head_stride + channels
        q_destinations = (
            query + row * query_row_stride + heads * query_head_stride + RANK + channels
        )
        q_mask = q_columns < HEADS * ROPE
    k_sources = latent + row * latent_row_stride + k_columns
    k_destinations = key + row * key_row_stride + k_columns
    k_mask = (k_columns < RANK + ROPE) & (head_tile == 0)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    if ROPE > 0:
        values = tl.load(q_sources, q_mask, 0).to(tl.float32)
        tl.store(q_destinations, values.to(tl.float8e4nv), q_mask)
    values = tl.load(k_sources, k_mask, 0).to(tl.float32)
    tl.store(k_destinations, values.to(tl.float8e4nv), k_mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def complete_query(
    query: torch.Tensor,
    q_pe: torch.Tensor,
    latent: torch.Tensor,
    *,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill FP8 query tail and return converted single-head latent key rows."""
    tokens, heads, width = query.shape
    rope = q_pe.shape[-1]
    rank = width - rope
    key = torch.empty((tokens, 1, rank + rope), device=latent.device, dtype=query.dtype)
    if tokens:
        block_q = min(8192, triton.next_power_of_2(max(1, heads * rope)))
        block_k = triton.next_power_of_2(rank + rope)
        head_tiles = max(1, triton.cdiv(heads * rope, block_q))
        _complete_query[(tokens, head_tiles)](
            query,
            q_pe,
            latent,
            key,
            query.stride(0),
            query.stride(1),
            q_pe.stride(0),
            q_pe.stride(1),
            latent.stride(0),
            key.stride(0),
            HEADS=heads,
            RANK=rank,
            ROPE=rope,
            BLOCK_Q=block_q,
            BLOCK_K=block_k,
            ENABLE_PDL=enable_pdl,
            num_warps=8 if max(block_q, block_k) >= 4096 else 4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return query, key
