# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm/models/deepseek_v41/nvidia/model_state.py
"""Engram lookback kernels; model code owns buffers and launch scheduling."""

from vllm.triton_utils import tl, triton


@triton.jit
def _gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    # One program per lookback row; rows past the batch are filled with -1.
    batch_idx = tl.program_id(0)
    in_batch = batch_idx < num_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0)
    num_computed = tl.load(
        num_computed_tokens_ptr + req_state_idx,
        mask=in_batch,
        other=0,
    )

    offs = tl.arange(0, BLOCK_DEPTH)
    pos = num_computed - 1 - offs
    valid = in_batch & (offs < DEPTH) & (pos >= 0)
    # Ascend must not form an out-of-bounds GM address even for masked lanes.
    # Fresh requests have num_computed == 0, so clamp their negative history
    # positions before pointer arithmetic; the mask still yields -1 padding.
    safe_pos = tl.maximum(pos, 0)
    ids = tl.load(
        all_token_ids_ptr + req_state_idx * all_token_ids_stride + safe_pos,
        mask=valid,
        other=-1,
    )
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


@triton.jit
def _prepare_decode_row(
    done, history, sampled, draft, ids, positions, lengths, padding, starts, lookback, WIDTH: tl.constexpr
):
    # The device counter accounts for the actual accepted draft length.
    base = tl.load(done)
    lane = tl.arange(0, 8)
    proposed = tl.load(draft + tl.maximum(lane - 1, 0), lane < 6, other=0)
    tl.store(ids + lane, tl.where(lane == 0, tl.load(sampled), proposed), lane < 6)
    tl.store(positions + lane, base + lane, lane < 6)
    tl.store(lengths, base + 6)
    tl.store(padding + lane, tl.full((8,), 0, tl.int1), lane < 6)
    tl.store(starts + lane, tl.where(lane == 0, 0, 6), lane < WIDTH)
    previous = base - 1 - lane
    tokens = tl.load(history + tl.maximum(previous, 0), (previous >= 0) & (lane < 3), other=-1)
    tl.store(lookback + lane, tokens, lane < 3)


def prepare_decode_row(states, batch, starts, lookback):
    """Update one resident request and its three preceding tokens on the same stream."""
    _prepare_decode_row[(1,)](
        states.num_computed_tokens.gpu,
        states.all_token_ids.gpu,
        states.last_sampled_tokens,
        states.draft_tokens,
        batch.input_ids,
        batch.positions,
        batch.seq_lens,
        batch.is_padding,
        starts,
        lookback,
        starts.numel(),
    )


@triton.jit
def _prepare_decode_pages(
    done,
    history,
    sampled,
    draft,
    ids,
    positions,
    lengths,
    padding,
    starts,
    lookback,
    counts,
    source_ptrs,
    target_ptrs,
    sizes,
    reach,
    enabled,
    slots,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    group = tl.program_id(0)
    if group == GROUPS:
        _prepare_decode_row(done, history, sampled, draft, ids, positions, lengths, padding, starts, lookback, WIDTH)
    else:
        # Read the counter directly in every program. No lane depends on another lane's stores.
        base = tl.load(done).to(tl.int32)
        count = tl.load(counts + group)
        span = tl.load(sizes + group)
        window = tl.load(reach + group)
        first = tl.where(window > 0, tl.maximum(base - window, 0) // span, 0)
        source = tl.cast(tl.load(source_ptrs + group), tl.pointer_type(tl.int32))
        target = tl.cast(tl.load(target_ptrs + group), tl.pointer_type(tl.int32))
        col = tl.arange(0, MAX_BLOCKS)
        pages = tl.load(source + col, mask=(col >= first) & (col < count), other=0)
        tl.store(target + col, pages, mask=col < count)
        tokens = tl.arange(0, 8)
        pos = base + tokens
        active = (tl.load(enabled + group) != 0) & (tokens < 6) & (pos // span < count)
        block = tl.load(source + pos // span, mask=active, other=0)
        result = slots + group * MAX_TOKENS
        tl.store(result + tokens, tl.where(active, block * span + pos % span, -1), tokens < 6)
        tail = tl.arange(0, MAX_TOKENS)
        tl.store(result + tail, -1, tail >= 6)


def prepare_decode_pages(states, batch, starts, lookback, tables, *, metadata=None, warmup=False):
    """Publish the live page tables and raw slots alongside one verification row."""
    # The UVA-backed count buffer rotates. Fetch its current view for each launch.
    args = (
        states.num_computed_tokens.gpu,
        states.all_token_ids.gpu,
        states.last_sampled_tokens,
        states.draft_tokens,
        batch.input_ids,
        batch.positions,
        batch.seq_lens,
        batch.is_padding,
        starts,
        lookback,
        tables.num_blocks.gpu,
        tables.block_table_ptrs,
        tables.input_block_table_ptrs,
        tables.block_sizes_tensor,
        tables.sliding_window_reach,
        tables.slot_mapping_enabled,
        tables.slot_mappings,
        starts.numel(),
        25,
        256,
        2048,
    )
    if metadata is None:
        _prepare_decode_pages[(26,)](*args)
    else:
        metadata.launch(args, warmup=warmup)
    return tuple(tables.input_block_tables), tables._get_slot_mapping_view(6)


@triton.jit
def _prepare_batch_pages(
    mapping,
    done,
    history,
    sampled,
    draft,
    ids,
    positions,
    lengths,
    padding,
    starts,
    lookback,
    counts,
    source_ptrs,
    target_ptrs,
    strides,
    sizes,
    reach,
    enabled,
    slots,
    history_stride,
    batch_size,
    capacity,
    slot_stride,
    start_count,
    NUM_GROUPS: tl.constexpr,
):
    # One program per (request, cache group). The last column publishes
    # request inputs. Each group has a separate program for the padding tail.
    task = tl.program_id(0)
    row = task // (NUM_GROUPS + 1)
    group = task % (NUM_GROUPS + 1)
    if row == batch_size:
        if group < NUM_GROUPS:
            for offset in tl.range(batch_size * 6, slot_stride, 512):
                tail = offset + tl.arange(0, 512)
                tl.store(slots + group * slot_stride + tail, -1, tail < slot_stride)
        else:
            index = tl.arange(0, 64)
            tl.store(starts + index, tl.minimum(index, batch_size) * 6, index < start_count)
            lane = tl.arange(0, 128)
            tl.store(lookback + lane, -1, (lane >= batch_size * 3) & (lane < capacity * 3))
    else:
        state = tl.load(mapping + row)
        base = tl.load(done + state).to(tl.int32)
        lane = tl.arange(0, 8)
        if group == NUM_GROUPS:
            proposed = tl.load(draft + state * 5 + tl.maximum(lane - 1, 0), lane < 6, other=0)
            token = row * 6 + lane
            tl.store(ids + token, tl.where(lane == 0, tl.load(sampled + state), proposed), lane < 6)
            tl.store(positions + token, base + lane, lane < 6)
            tl.store(lengths + row, base + 6)
            tl.store(padding + token, tl.full((8,), 0, tl.int1), lane < 6)
            previous = base - 1 - lane
            tokens = tl.load(
                history + state * history_stride + tl.maximum(previous, 0), (previous >= 0) & (lane < 3), other=-1
            )
            tl.store(lookback + row * 3 + lane, tokens, lane < 3)
        else:
            count = tl.load(counts + group * capacity + state)
            span = tl.load(sizes + group)
            stride = tl.load(strides + group)
            window = tl.load(reach + group)
            first = tl.where(window > 0, tl.maximum(base - window, 0) // span, 0)
            source = tl.cast(tl.load(source_ptrs + group), tl.pointer_type(tl.int32)) + state * stride
            target = tl.cast(tl.load(target_ptrs + group), tl.pointer_type(tl.int32)) + row * stride
            for offset in tl.range(0, count, 512):
                col = offset + tl.arange(0, 512)
                pages = tl.load(source + col, mask=(col >= first) & (col < count), other=0)
                tl.store(target + col, pages, mask=col < count)
            pos = base + lane
            active = (tl.load(enabled + group) != 0) & (lane < 6) & (pos // span < count)
            block = tl.load(source + tl.where(active, pos // span, 0), mask=active, other=0)
            tl.store(
                slots + group * slot_stride + row * 6 + lane, tl.where(active, block * span + pos % span, -1), lane < 6
            )


def prepare_batch_pages(states, batch, starts, lookback, tables):
    """Refresh verification inputs, history, page rows and slots for a fixed request mapping."""
    size = batch.num_reqs
    groups = tables.slot_mappings.shape[0]
    _prepare_batch_pages[((size + 1) * (groups + 1),)](
        batch.idx_mapping,
        states.num_computed_tokens.gpu,
        states.all_token_ids.gpu,
        states.last_sampled_tokens,
        states.draft_tokens,
        batch.input_ids,
        batch.positions,
        batch.seq_lens,
        batch.is_padding,
        starts,
        lookback,
        tables.num_blocks.gpu,
        tables.block_table_ptrs,
        tables.input_block_table_ptrs,
        tables.block_table_strides,
        tables.block_sizes_tensor,
        tables.sliding_window_reach,
        tables.slot_mapping_enabled,
        tables.slot_mappings,
        states.all_token_ids.gpu.stride(0),
        size,
        lookback.shape[0],
        tables.slot_mappings.shape[1],
        starts.numel(),
        groups,
    )
    return tuple(table[:size] for table in tables.input_block_tables), tables._get_slot_mapping_view(size * 6)
