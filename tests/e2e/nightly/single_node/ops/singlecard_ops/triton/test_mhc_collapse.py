# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.ops.triton.mhc_collapse import collapse_decode_streams


@pytest.mark.parametrize("rows", [5, 6])
def test_collapse_decode_streams(rows):
    x = torch.randn((rows, 4, 5120), device="npu", dtype=torch.bfloat16)
    mix = torch.rand((rows, 4), device="npu", dtype=torch.float32)
    ref = (x.float() * mix.unsqueeze(-1)).sum(-2).bfloat16()
    assert torch.equal(collapse_decode_streams(x, mix), ref)
