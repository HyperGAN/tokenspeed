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

"""Headwise BF16 query absorption with an FP8 output epilogue."""

import torch
from quack.epilogue.frontend import gemm_epilogue
from tokenspeed_kernel.thirdparty.cute_dsl.linear_add3 import _bf16


@gemm_epilogue()
def _query_fp8(acc):
    return {"D": _bf16(acc)}


def project_query(
    query: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    """Write the projected NoPE prefix into a token-major FP8 query.

    ``query`` is BF16 ``[tokens, heads, input_dim]`` and ``weight`` is
    ``[heads, latent_dim, input_dim]``. The last dimension of ``out`` may
    include trailing RoPE channels, which this projection leaves untouched.
    """
    _query_fp8.gemm(
        query.transpose(0, 1),
        weight,
        out[..., : weight.shape[1]].transpose(0, 1),
        epi_args={},
        tile_M=128,
        tile_N=256,
        cluster_M=1,
        cluster_N=1,
        post_init_attrs=(("use_pdl", enable_pdl),),
    )
    return out
