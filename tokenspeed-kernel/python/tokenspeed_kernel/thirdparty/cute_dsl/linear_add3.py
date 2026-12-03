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

"""Quack's BF16 GEMM with a two-residual epilogue."""

import torch
from cutlass import BFloat16, Float32
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import TileLoad


def _bf16(value):
    if isinstance(value, F2):
        return F2(value.lo.to(BFloat16).to(Float32), value.hi.to(BFloat16).to(Float32))
    return value.to(BFloat16).to(Float32)


@gemm_epilogue(ops={"shared_output": TileLoad("shared_output")})
def _add3(acc, c, shared_output):
    # Preserve the BF16 projection boundary before the FP32 residual additions.
    return {"D": c + _bf16(acc) + shared_output}


def linear_add3(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    prefix: torch.Tensor,
    shared_output: torch.Tensor,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    out = hidden_states.new_empty((hidden_states.shape[0], weight.shape[0]))
    _add3.gemm(
        hidden_states,
        weight,
        out,
        prefix,
        epi_args={"shared_output": shared_output},
        tile_M=128,
        tile_N=256,
        cluster_M=2,
        cluster_N=1,
        post_init_attrs=(("use_pdl", enable_pdl),),
    )
    return out
