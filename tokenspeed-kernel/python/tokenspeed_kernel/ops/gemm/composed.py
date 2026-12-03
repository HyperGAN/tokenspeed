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

"""Dense projections composed with existing elementwise operations."""

import torch
from tokenspeed_kernel.ops.activation import add3
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@register_kernel(
    "gemm",
    "linear_add3",
    name="composed_linear_add3",
    solution="composed",
    signatures=format_signatures(
        ("hidden_states", "weight", "prefix", "shared_output"),
        "dense",
        {torch.bfloat16},
    ),
    priority=Priority.PORTABLE,
)
def composed_linear_add3(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    prefix: torch.Tensor,
    shared_output: torch.Tensor,
) -> torch.Tensor:
    """Project ``[M,K]`` by ``[N,K]`` and add two ``[M,N]`` BF16 residuals.

    Projection uses the existing dense dispatcher. The additions use FP32
    and return BF16, preserving the materialized BF16 projection.
    """
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection

    projected = kimi3_latent_projection(hidden_states, weight)
    return add3(prefix, projected, shared_output)
