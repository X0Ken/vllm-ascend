# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired FP32 RoPE lookup for small decode batches."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit(debug=True)
def _rope_gather_kernel(positions, cos, sin, out_cos, out_sin, capacity: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.load(positions + row).to(tl.int64)
    valid = (pos >= 0) & (pos < capacity)
    tl.device_assert(valid, "RoPE position outside cache")
    cols = tl.arange(0, 64)
    src = tl.where(valid, pos, 0) * 64 + cols
    dst = row * 64 + cols
    tl.store(out_cos + dst, tl.where(valid, tl.load(cos + src), float("nan")))
    tl.store(out_sin + dst, tl.where(valid, tl.load(sin + src), float("nan")))


def try_rope_gather(positions, cos, sin, out_cos, out_sin) -> bool:
    """Write both caller-owned views on the current stream, or decline unsupported layouts."""
    rows = positions.size(0)
    if (
        not HAS_TRITON
        or positions.device.type != "npu"
        or positions.ndim != 1
        or not 0 < rows <= 48
        or positions.dtype not in (torch.int64, torch.int32)
        or not positions.is_contiguous()
        or cos.shape != (1048576, 1, 1, 64)
        or sin.shape != cos.shape
        or out_cos.shape != (rows, 1, 1, 64)
        or out_sin.shape != out_cos.shape
        or any(
            t.dtype != torch.float32 or not t.is_contiguous() or t.device != positions.device
            for t in (cos, sin, out_cos, out_sin)
        )
    ):
        return False
    _rope_gather_kernel[(rows,)](positions, cos, sin, out_cos, out_sin, cos.size(0))
    return True
