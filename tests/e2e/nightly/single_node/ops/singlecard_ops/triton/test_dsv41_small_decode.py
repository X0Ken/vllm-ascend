# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.dspark_nan_to_neginf import dspark_nan_to_neginf
from vllm_ascend.ops.triton.dsv41_cache_lengths import build_c2_cache_lengths
from vllm_ascend.ops.triton.dsv41_rope_gather import try_rope_gather
from vllm_ascend.ops.triton.packed_cache_slot_mapping import try_build_decode_cache_slots

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.DSV41_SMALL_DECODE),
    reason="Requires small decode support",
)


@pytest.mark.parametrize("ratio,skip", [(1, False), (2, False), (2, True)])
def test_decode_slots_mask_stale_tail_and_skipped_updates(ratio, skip):
    # The previous graph replay left valid-looking slots past the third request.
    positions = torch.arange(48)
    slots = positions.int() + 254
    slots[3] = -1
    positions[5] = 4
    starts = torch.tensor([0, 6, 12, 18], dtype=torch.int32, device="npu")
    coords = torch.empty(48, 2, dtype=torch.int32, device="npu")
    flat = torch.empty(48, dtype=torch.int64, device="npu")
    assert try_build_decode_cache_slots(slots.npu(), positions.npu(), starts, 3, 20, 128, ratio, coords, flat, skip)
    valid = (torch.arange(48) < 18) & (slots >= 0)
    if ratio == 2:
        valid &= (slots % 2 == 1) & (positions % 2 == 1) & (not skip)
    expected = torch.where(valid, slots.long() // ratio, -1)
    torch.testing.assert_close(flat.cpu(), expected)
    torch.testing.assert_close(coords[:, 0].cpu(), (expected // 128).int())
    torch.testing.assert_close(coords[:, 1].cpu(), torch.where(valid, expected % 128, -1).int())


def test_c2_lengths_tail():
    seq = torch.arange(65, dtype=torch.int32) + 131040
    lengths = torch.empty_like(seq, device="npu")
    residual = torch.empty_like(lengths)
    build_c2_cache_lengths(seq.npu(), lengths, residual)
    torch.testing.assert_close(lengths.cpu(), seq // 2)
    torch.testing.assert_close(residual.cpu(), seq % 2)


def test_dspark_cleanup_preserves_non_nan_bits():
    bits = torch.arange(-32768, 32768, dtype=torch.int32).short()
    logits = bits.view(torch.bfloat16)
    actual = dspark_nan_to_neginf(logits.npu())
    expected = logits.masked_fill(logits.isnan(), -torch.inf)
    assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))


def test_rope_lookup_writes_only_the_selected_view():
    positions = torch.tensor([1048575, 0, 123, 123], device="npu")
    cos, sin = torch.randn(2, 1048576, 1, 1, 64, device="npu")
    outputs = torch.zeros(2, 5, 1, 1, 64, device="npu")
    assert try_rope_gather(positions, cos, sin, outputs[0, 1:], outputs[1, 1:])
    for source, out in zip((cos, sin), outputs):
        assert torch.equal(out[1:], source[positions])
        assert not out[0].count_nonzero()
