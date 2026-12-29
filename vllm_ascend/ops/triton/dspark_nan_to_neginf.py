# SPDX-License-Identifier: Apache-2.0
"""NaN handling for greedy DSpark sampling on A3."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["numel"])
def _dspark_nan_to_neginf_kernel(input_ptr, output_ptr, numel, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < numel
    bits = tl.load(input_ptr + offsets, mask=valid, other=0)
    # BF16 NaNs have magnitude above infinity. Signed int16 -128 is 0xff80.
    cleaned = tl.where((bits & 0x7FFF) > 0x7F80, -128, bits)
    tl.store(output_ptr + offsets, cleaned, mask=valid)


def dspark_nan_to_neginf(logits: torch.Tensor) -> torch.Tensor:
    """Return a separate BF16 tensor, preserving all non-NaN bits including signed zero."""
    assert logits.dtype == torch.bfloat16 and logits.is_contiguous()
    output = torch.empty_like(logits)
    block_size = 4096
    grid = (triton.cdiv(logits.numel(), block_size),)
    _dspark_nan_to_neginf_kernel[grid](logits.view(torch.int16), output.view(torch.int16), logits.numel(), block_size)
    return output
