# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.decode_metadata import DecodeLayout
from vllm_ascend.ops.triton.engram_lookback import prepare_batch_pages, prepare_decode_pages, prepare_decode_row


@pytest.mark.parametrize("base", [0, 2, 127, 2048])
@pytest.mark.parametrize("width", [2, 3])
def test_prepare_decode_row(base, width):
    def empty(n, dtype=torch.int32):
        return torch.empty(n, device="npu", dtype=dtype)

    states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=empty(1).fill_(base)),
        all_token_ids=SimpleNamespace(gpu=torch.arange(8192, dtype=torch.int32, device="npu").view(1, -1)),
        last_sampled_tokens=empty(1).fill_(20),
        draft_tokens=torch.arange(21, 26, dtype=torch.int32, device="npu").view(1, 5),
    )
    batch = SimpleNamespace(
        input_ids=empty(6),
        positions=empty(6, torch.int64),
        seq_lens=empty(1),
        is_padding=empty(6, torch.bool).fill_(True),
    )
    starts, history = empty(width), empty(3)
    prepare_decode_row(states, batch, starts, history)
    assert batch.input_ids.tolist() == list(range(20, 26))
    assert batch.positions.tolist() == list(range(base, base + 6))
    assert batch.seq_lens.tolist() == [base + 6]
    assert not batch.is_padding.any()
    assert starts.tolist() == [0] + [6] * (width - 1)
    assert history.tolist() == [max(-1, base - i) for i in (1, 2, 3)]


def test_prepare_decode_pages(monkeypatch):
    sizes = [128, 32, 32] + [128] * 22
    states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([254], dtype=torch.int32, device="npu")),
        all_token_ids=SimpleNamespace(gpu=torch.arange(8192, dtype=torch.int32, device="npu").view(1, -1)),
        last_sampled_tokens=torch.tensor([5], dtype=torch.int32, device="npu"),
        draft_tokens=torch.arange(6, 11, dtype=torch.int32, device="npu").view(1, 5),
    )
    batch = SimpleNamespace(
        input_ids=torch.empty(6, dtype=torch.int32, device="npu"),
        positions=torch.empty(6, dtype=torch.int64, device="npu"),
        seq_lens=torch.empty(1, dtype=torch.int32, device="npu"),
        is_padding=torch.ones(6, dtype=torch.bool, device="npu"),
    )
    pages = [torch.arange(1, 257, dtype=torch.int32, device="npu").view(1, -1) for _ in sizes]
    dst = [torch.full_like(x, -1) for x in pages]
    slots = torch.empty((25, 2048), dtype=torch.int32, device="npu")
    tables = SimpleNamespace(
        num_blocks=SimpleNamespace(gpu=torch.full((25, 1), 10, dtype=torch.int32, device="npu")),
        block_table_ptrs=torch.tensor([p.data_ptr() for p in pages], device="npu", dtype=torch.int64),
        input_block_tables=dst,
        input_block_table_ptrs=torch.tensor([p.data_ptr() for p in dst], device="npu", dtype=torch.int64),
        block_sizes_tensor=torch.tensor(sizes, dtype=torch.int32, device="npu"),
        sliding_window_reach=torch.full((25,), 128, dtype=torch.int32, device="npu"),
        slot_mapping_enabled=torch.tensor([True] * 24 + [False], dtype=torch.bool, device="npu"),
        slot_mappings=slots,
        _get_slot_mapping_view=lambda n: slots[:, :n],
    )
    starts = torch.empty(3, dtype=torch.int32, device="npu")
    published, live = prepare_decode_pages(states, batch, starts, torch.empty_like(starts), tables)
    assert published[1][0, :5].tolist() == [0, 0, 0, 4, 5]
    assert live[0].tolist() == list(range(382, 388))
    assert live[1].tolist() == list(range(286, 292))
    assert (slots[24] == -1).all() and (slots[:, 6:] == -1).all()

    # Bind the same replay outputs to the single launch. Supply a recognizable
    # plan row so a stale lookup is visible even across a rejected draft.
    layout = DecodeLayout()

    def empty(shape, dtype=torch.int32):
        return torch.empty(shape, device="npu", dtype=dtype)

    for i in range(24):
        ratio = 2 if i % 2 else 1
        layout.slot(live[i], empty((6, 2)), empty(6, torch.int64), 128 // ratio, ratio, False)
    table = torch.arange(8193, dtype=torch.int32, device="npu").view(-1, 1).expand(-1, 1024).contiguous()
    monkeypatch.setattr(layout, "_table", lambda *args: table)
    layout.plans = [(None, empty(1024), (), dict(max_seqlen_q=6, batch_size=1)) for _ in range(5)]

    def rotary():
        source = torch.arange(8192, device="npu", dtype=torch.float32).view(-1, 1).expand(-1, 64).contiguous()
        return source, -source, empty((6, 64), torch.float32), empty((6, 64), torch.float32)

    ropes = [rotary(), rotary()]
    meta = SimpleNamespace(
        seq_lens=empty(1),
        cache_seq_lens=empty(1),
        cmp_residual=empty(1),
        cos=SimpleNamespace(default_decode_tables=lambda: ropes),
    )
    for group in (1, 2):
        layout.rings.append((dst[group], empty(5), empty(6, torch.bool), empty(6, torch.int64), *rotary()))
    assert not layout.bind({"layer": meta}, published, live, warmed={})
    assert layout.bind({"layer": meta}, published, live)
    for base in (126, 127):
        states.num_computed_tokens.gpu.fill_(base)
        prepare_decode_pages(states, batch, starts, torch.empty_like(starts), tables, metadata=layout)
        assert meta.seq_lens.tolist() == [base + 6]
        assert meta.cache_seq_lens.tolist() == [(base + 6) // 2]
        assert meta.cmp_residual.tolist() == [base % 2]
        for i, (_, pairs, flat, page, ratio, _) in enumerate(layout.slots):
            expect = [x // ratio if (x + 1) % ratio == 0 else -1 for x in range(base + sizes[i], base + sizes[i] + 6)]
            assert flat.tolist() == expect
            assert pairs.tolist() == [list(divmod(x, page)) if x >= 0 else [-1, -1] for x in expect]
        for _, plan, _, _ in layout.plans:
            assert (plan == base + 6).all()
        for _, _, c, s in ropes:
            assert c[:, 0].tolist() == list(range(base, base + 6))
            assert torch.equal(c, -s)
        for _, ring, mask, src, _, _, c, s in layout.rings:
            assert ring.tolist() == [base, 6, 0, 0, 1]
            assert mask.tolist() == [bool(i % 2) for i in range(base, base + 6)]
            assert src.tolist() == [i - 1 if i % 2 else 0 for i in range(base, base + 6)]
            assert c[:, 0].tolist() == src.tolist()
            assert torch.equal(c, -s)


@pytest.mark.parametrize("size", [1, 8, 16])
@pytest.mark.parametrize("capacity", [16, 32])
@pytest.mark.parametrize("groups", [13, 25])
def test_prepare_batch_pages(size, capacity, groups):
    """Cross page boundaries with nonidentity request IDs and mixed window sizes."""

    def device(data, dtype=torch.int32):
        return torch.as_tensor(data, dtype=dtype, device="npu")

    order = torch.arange(capacity - 1, capacity - 1 - size, -1)
    lengths = 102398 - 128 * torch.arange(capacity)
    positions = lengths[order, None] + torch.arange(6)
    history = torch.arange(capacity * 102400).view(capacity, -1)
    ids = torch.arange(capacity * 6).view(capacity, 6)
    states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=device(lengths)),
        all_token_ids=SimpleNamespace(gpu=device(history)),
        last_sampled_tokens=device(ids[:, 0].contiguous()),
        draft_tokens=device(ids[:, 1:].contiguous()),
    )
    batch = SimpleNamespace(
        num_reqs=size,
        idx_mapping=device(order),
        input_ids=device(torch.zeros(size * 6)),
        positions=device(torch.zeros(size * 6), torch.int64),
        seq_lens=device(torch.zeros(size)),
        is_padding=device(torch.ones(size * 6), torch.bool),
    )
    sizes = [128, 32] + [128] * 11 if groups == 13 else [128, 32, 32] + [128] * 22
    strides = [(1048576 if groups == 13 else 106496) // span for span in sizes]
    pages = [
        torch.arange(capacity * stride).view(capacity, stride) + group * 60000 for group, stride in enumerate(strides)
    ]
    source = [device(page) for page in pages]
    dest = [torch.full_like(page, -1) for page in source]
    counts = [(lengths + 5) // span + 1 for span in sizes]
    slots = device(torch.zeros(groups, 8192), torch.int64)
    tables = SimpleNamespace(
        num_blocks=SimpleNamespace(gpu=device(torch.stack(counts))),
        block_table_ptrs=device([p.data_ptr() for p in source], torch.int64),
        input_block_tables=dest,
        input_block_table_ptrs=device([p.data_ptr() for p in dest], torch.int64),
        block_table_strides=device(strides, torch.int64),
        block_sizes_tensor=device(sizes),
        sliding_window_reach=device([128] + [0] * (groups - 1)),
        slot_mapping_enabled=device([True] * (groups - 1) + [False], torch.bool),
        slot_mappings=slots,
        _get_slot_mapping_view=lambda n: slots[:, :n],
    )
    starts, lookback = device(torch.zeros(capacity + 2)), device(torch.zeros(capacity, 3))
    published, live = prepare_batch_pages(states, batch, starts, lookback, tables)
    assert batch.input_ids.tolist() == ids[order].flatten().tolist()
    assert batch.positions.tolist() == positions.flatten().tolist()
    assert batch.seq_lens.tolist() == (lengths[order] + 6).tolist()
    assert not batch.is_padding.any()
    assert starts.tolist() == [min(i, size) * 6 for i in range(capacity + 2)]
    assert lookback[:size].tolist() == history[order[:, None], lengths[order, None] - 1 - torch.arange(3)].tolist()
    assert (lookback[size:].cpu() == -1).all()
    assert (slots[:, size * 6 :].cpu() == -1).all()
    for group, span in enumerate(sizes):
        expected = pages[group][order[:, None], positions // span] * span + positions % span
        if group == groups - 1:
            expected.fill_(-1)
        assert live[group].tolist() == expected.flatten().tolist()
        rows = pages[group][order]
        columns = torch.arange(strides[group])
        rows[columns >= counts[group][order, None]] = -1
        if group == 0:
            rows[columns < (lengths[order, None] - 128) // span] = 0
        assert torch.equal(published[group].cpu().long(), rows)
