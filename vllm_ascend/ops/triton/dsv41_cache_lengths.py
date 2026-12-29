# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compute C2 cache lengths and residuals in one launch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["count"])
def _decode_cache_lengths_kernel(seq, lengths, residuals, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    values = tl.load(seq + offsets, mask=mask, other=0)
    # Arithmetic shift on signed int32 matches floor division even for negative lengths.
    tl.store(lengths + offsets, values >> 1, mask=mask)
    tl.store(residuals + offsets, values & 1, mask=mask)


def build_c2_cache_lengths(seq: torch.Tensor, lengths: torch.Tensor, residuals: torch.Tensor) -> None:
    """Write floor(seq / 2) and seq % 2 into matching contiguous int32 NPU vectors."""
    block = 64
    count = seq.numel()
    _decode_cache_lengths_kernel[(triton.cdiv(count, block),)](seq, lengths, residuals, count, BLOCK=block)
