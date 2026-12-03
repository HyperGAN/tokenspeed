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

from __future__ import annotations

import pytest
import torch
from utils import assert_no_cute_compile, assert_no_triton_compile, is_nvidia

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("quack.epilogue.frontend")

from tokenspeed_kernel.ops.attention.mla import select_mla_query_fp8_kernel
from tokenspeed_kernel.ops.attention.prologue import LatentKVCache, mla_prologue
from tokenspeed_kernel.platform import ArchVersion, current_platform

pytestmark = pytest.mark.skipif(
    current_platform().arch_version != ArchVersion(10, 3), reason="requires SM103"
)


def _bits(tensor):
    return tensor.view(torch.uint8)


@pytest.mark.parametrize(
    ("rows", "heads", "rope", "masked"),
    [
        (4096, 12, 0, False),
        (4096, 12, 64, True),
        (5123, 12, 64, True),
        (4096, 96, 64, True),
        (4096, 96, 128, True),
    ],
)
def test_projected_query_and_masked_cache_match_unfused(rows, heads, rope, masked):
    torch.manual_seed(rows + heads)
    packed = torch.randn(
        rows, heads * (128 + rope), device="cuda", dtype=torch.bfloat16
    )
    weight = (
        torch.randn(heads, 512, 128, device="cuda", dtype=torch.bfloat16) / 128**0.5
    )
    latent = torch.randn(rows, 512 + rope, device="cuda", dtype=torch.bfloat16)
    query = packed.view(rows, heads, 128 + rope)
    q_nope, q_pe = query.split((128, rope), dim=-1)
    raw = torch.empty(rows, heads, 512 + rope, device="cuda", dtype=torch.bfloat16)
    writes = rows - 17 if masked else rows
    slots = torch.arange(writes, device="cuda", dtype=torch.int64) * 2
    owned = torch.arange(writes, device="cuda") % 3 != 1 if masked else None
    cache = torch.full(
        (rows * 2 + 32, 1, 512 + rope), 7, device="cuda", dtype=torch.float8_e4m3fn
    )
    reference_cache = cache.clone()
    reference_target = LatentKVCache(
        kv_cache=reference_cache, slots=slots, sanitize=False, write_mask=owned
    )
    target = LatentKVCache(
        kv_cache=cache, slots=slots, sanitize=False, write_mask=owned
    )

    def reference():
        torch.bmm(
            q_nope.transpose(0, 1),
            weight.transpose(1, 2),
            out=raw[..., :512].transpose(0, 1),
        )
        return mla_prologue(
            raw,
            q_pe,
            latent,
            expanded=None,
            rotary=None,
            cache=reference_target,
            solution=None,
            override=None,
        ).query

    kernel = select_mla_query_fp8_kernel(packed, weight, rope)
    assert kernel is not None

    def fused():
        projected, rope_input = kernel(packed, weight, rope)
        result = mla_prologue(
            projected,
            rope_input,
            latent,
            expanded=None,
            rotary=None,
            cache=target,
            solution=None,
            override=None,
        ).query
        assert result.data_ptr() == projected.data_ptr()
        return result

    expected = reference()
    actual = fused()
    assert torch.equal(_bits(actual), _bits(expected))
    assert torch.equal(_bits(cache), _bits(reference_cache))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused()
    for _ in range(3):
        packed.normal_()
        latent.normal_()
        expected = reference()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(captured), _bits(expected))
        assert torch.equal(_bits(cache), _bits(reference_cache))


@pytest.mark.parametrize("native", [False, True])
def test_prequantized_query_rejects_missing_or_native_cache(native):
    query = torch.empty(2, 12, 576, device="cuda", dtype=torch.float8_e4m3fn)
    rope = torch.zeros(2, 12, 64, device="cuda", dtype=torch.bfloat16)
    latent = torch.zeros(2, 576, device="cuda", dtype=torch.bfloat16)
    cache = (
        LatentKVCache(
            kv_cache=torch.zeros(4, 1, 576, device="cuda", dtype=torch.bfloat16),
            slots=torch.arange(2, device="cuda", dtype=torch.int64),
            sanitize=False,
            write_mask=None,
        )
        if native
        else None
    )
    with pytest.raises(ValueError, match="FP8 NoPE query prefix requires"):
        mla_prologue(
            query,
            rope,
            latent,
            expanded=None,
            rotary=None,
            cache=cache,
            solution=None,
            override=None,
        )


def test_query_projection_reuses_compilation_for_new_row_counts():
    weight = torch.randn(12, 512, 128, device="cuda", dtype=torch.bfloat16)

    def run(rows):
        packed = torch.randn(rows, 12 * 192, device="cuda", dtype=torch.bfloat16)
        latent = torch.randn(rows, 576, device="cuda", dtype=torch.bfloat16)
        kernel = select_mla_query_fp8_kernel(packed, weight, 64)
        query, rope = kernel(packed, weight, 64)
        target = LatentKVCache(
            kv_cache=torch.empty(
                rows, 1, 576, device="cuda", dtype=torch.float8_e4m3fn
            ),
            slots=torch.arange(rows, device="cuda", dtype=torch.int64),
            sanitize=False,
            write_mask=None,
        )
        result = mla_prologue(
            query,
            rope,
            latent,
            expanded=None,
            rotary=None,
            cache=target,
            solution=None,
            override=None,
        )
        assert result.query.dtype is torch.float8_e4m3fn

    run(4096)
    with assert_no_cute_compile(), assert_no_triton_compile():
        run(5123)
        run(6147)
