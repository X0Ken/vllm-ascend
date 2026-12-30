# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Combine four residual streams at the output of a decode stack."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _collapse_kernel(x, weights, out, HIDDEN: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = x + row * 4 * HIDDEN + columns
    coeff = weights + row * 4
    value = tl.load(src).to(tl.float32) * tl.load(coeff)
    # Preserve the left-to-right FP32 reduction before rounding the final result.
    for stream in tl.static_range(1, 4):
        value = value + tl.load(src + stream * HIDDEN).to(tl.float32) * tl.load(coeff + stream)
    tl.store(out + row * HIDDEN + columns, value.to(tl.bfloat16))


def collapse_decode_streams(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Collapse contiguous [T, 4, 5120] BF16 rows using FP32 coefficients."""
    out = x.new_empty((x.shape[0], 5120))
    _collapse_kernel[(x.shape[0], 5)](x, weights, out, 5120, 1024)
    return out
