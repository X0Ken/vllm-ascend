# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Small-batch W4A8 expert parallel decode with shifted mHC projections."""

import os

import torch
import torch.distributed as dist
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed.parallel_state import get_node_count, get_tp_group
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.runner.moe_runner import get_layer_from_name

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
from vllm_ascend.utils import oproj_tp_enable, shared_experts_calculation_stream


def _supports_ep8(runner, count, top_k):
    shared = getattr(runner, "ascend_shared_experts", None)
    if (
        shared is None
        or shared.multistream_overlap
        or shared.parallel_mode().name != "TENSOR_PARALLEL"
        or shared._select_mlp_path().name != "A8_INT_FUSED"
        or runner.routed_scaling_factor != 1
        or runner.routed_output_transform is not None
        or not runner._plain_tail_add
        or runner._megamoe_shared_expert_fused
    ):
        return False
    expert = runner.routed_experts
    cfg = expert.moe_config
    if (
        (cfg.tp_size, cfg.ep_size, cfg.pcp_size, cfg.dp_size) != (1, 8, 1, 1)
        or cfg.is_sequence_parallel
        or cfg.swiglu_limit != 10.0
        or cfg.experts_per_token != top_k
        or cfg.num_local_experts != count
        or cfg.num_experts != 8 * count
        or expert.global_redundant_expert_num
        or expert.apply_router_weight_on_input
        or expert.router.eplb_state is not None
        or expert.ascend_expert_map is None
    ):
        return False
    for name, dtype, shape in (
        ("w13_weight", torch.int32, (count, 5120, 576)),
        ("w2_weight", torch.int32, (count, 2304, 640)),
        ("w13_weight_scale", torch.int64, (count, 4608)),
        ("w2_weight_scale", torch.int64, (count, 1, 5120)),
        ("w13_scale_bias", torch.float32, (count, 4608)),
        ("w2_scale_bias", torch.float32, (count, 5120)),
    ):
        tensor = getattr(expert, name, None)
        if tensor is None or tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            return False
        if name.endswith("_weight") and torch_npu.get_npu_format(tensor) != 29:
            return False
    # Verify the static contiguous ownership once, outside graph capture.
    first = count * cfg.ep_rank
    expected = torch.full((8 * count,), -1, dtype=torch.int32, device="cpu")
    expected[first : first + count] = torch.arange(count, dtype=torch.int32, device="cpu")
    return torch.equal(expert.ascend_expert_map.cpu(), expected)


def _prepare_output_projection(attn, rows):
    """Preserve the ND accumulation order and leave TP reduction to the row-parallel layer."""
    if not hasattr(torch.ops._C_ascend, "bf16_decode_projection") or oproj_tp_enable():
        return
    a, b = attn.wo_a, attn.wo_b
    impl = attn.dsa_attn.dsa_attn.impl
    if (
        impl.n_local_groups != 1
        or impl.wo_a is not a
        or impl.wo_b is not b
        or a.weight.shape != (1, 4096, 1024)
        or b.weight.shape != (5120, 1024)
        or any(
            layer.weight.dtype != torch.bfloat16
            or layer.bias is not None
            or torch_npu.get_npu_format(layer.weight) not in (0, 2)
            for layer in (a, b)
        )
        or getattr(a, "weight_scale", None) is not None
        or type(b.quant_method).__name__ != "AscendUnquantizedLinearMethod"
    ):
        return
    # Adjacent Cube stripes walk K tiles in opposite directions.
    groups = torch.arange(16, device="cpu")
    direction = 1 - 2 * (groups % 2)
    order = (groups[:, None] - 2 * (groups[:, None] % 2) + direction[:, None] * groups) % 16
    indices = (16 * groups[:, None] + order).flatten().to(a.weight.device)
    packed_a = (
        a.weight.reshape(16, 16, 16, 16, 64).permute(3, 0, 1, 4, 2).reshape(256, -1).index_select(0, indices).flatten()
    )
    packed_b = b.weight.T.reshape(64, 16, 20, 256).permute(2, 0, 3, 1).contiguous().flatten()
    # CANN may change its ND reduction order. Validate the installed implementation
    # at load time without consuming the sampler's generator or issuing collectives.
    generator = torch.Generator(device=a.weight.device).manual_seed(15907)
    x = torch.randn((rows, 4096), device=a.weight.device, generator=generator).bfloat16()
    local = torch.ops._C_ascend.bf16_decode_projection
    first = local(x, packed_a, False)
    if not torch.equal(first, impl._wo_a_bmm(x.unsqueeze(1)).squeeze(1)):
        return
    if not torch.equal(local(first, packed_b, True), b.quant_method.apply(b, first, None)):
        return
    attn.register_buffer("decode_output_a", packed_a, persistent=False)
    b.register_buffer("decode_output_b", packed_b, persistent=False)


def prepare_decode_moe(layers):
    """Pack weights for the T6/T5 graphs even when the server also captures larger batches."""
    if not hasattr(torch.ops._C_ascend, "ep8_wave"):
        return
    config = get_current_vllm_config()
    spec = config.speculative_config
    if (
        spec is None
        or spec.method != "dspark"
        or spec.num_speculative_tokens != 5
        or config.lora_config is not None
        or config.parallel_config.tensor_parallel_size != 8
        or config.parallel_config.pipeline_parallel_size != 1
        or config.parallel_config.enable_eplb
    ):
        return
    props = torch.npu.get_device_properties(torch.npu.current_device())
    if (props.cube_core_num, props.vector_core_num) != (20, 40):
        return
    ready = 0
    output_projections = 0
    for index, layer in enumerate(layers):
        if not hasattr(layer, "self_attn") or not hasattr(layer.self_attn, "decode_qkv_weight"):
            continue
        gate = layer.mlp.gate
        count = gate.weight.shape[0] // 8
        if (
            count not in (16, 48)
            or gate.weight.shape != (count * 8, 5120)
            or gate.weight.dtype != torch.bfloat16
            or gate.bias is not None
            or gate.out_dtype != torch.float32
            or layer.hc_mult != 4
            or layer.hc_sinkhorn_iters != 20
            or layer.norm_eps != 1e-20
            or layer.hc_eps != 1e-6
            or layer.use_sequence_parallel
            or layer.use_pcp
            or not _supports_ep8(layer.mlp.experts, count, 6 if count == 48 else 3)
        ):
            continue
        weight = torch_npu.npu_format_cast(gate.weight, 2)
        packed = weight.contiguous().view(-1, 32, 320, 16).transpose(1, 2).contiguous()
        layer.register_buffer("decode_gate", packed, persistent=False)
        layer.decode_rows = 6 if count == 48 else 5
        _prepare_output_projection(layer.self_attn, layer.decode_rows)
        output_projections += int(hasattr(layer.self_attn, "decode_output_a"))
        if index and layer.engram is None:
            weight = torch_npu.npu_format_cast(layer.self_attn.decode_qkv_weight, 2)
            packed = torch.nn.functional.pad(weight, (0, 32)).view(160, 32, 19, 96).permute(2, 0, 3, 1).contiguous()
            layer.register_buffer("decode_mhc_qkv", packed, persistent=False)
        ready += 1
    if ready:
        shared_experts_calculation_stream()
        logger.info("Prepared %d W4A8 EP8 layers and %d BF16 output projections", ready, output_projections)


def _prepare_engram_shards(layers, group, rank):
    """Validate local stripes against the replicated BF16 projection before selecting TP."""
    for layer in layers:
        engram = layer.engram
        if engram is None:
            continue
        projection = engram.wkv
        weight = projection.weight
        eligible = (
            projection.bias is None
            and weight.dtype == torch.bfloat16
            and weight.shape == (25600, 6144)
            and type(projection.quant_method).__name__ == "AscendUnquantizedLinearMethod"
        )
        status = torch.tensor([int(eligible)], dtype=torch.int32, device="cpu")
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
        if not int(status[0]):
            continue
        # Each Cube owns 1280 original channels. Padding to 192 keeps its K traversal
        # identical to the replicated GEMM even after the eight-way split.
        dense_weight = torch_npu.npu_format_cast(weight, 2)
        stripe = dense_weight.view(20, 8, 160, 6144)[:, rank]
        shard = torch.nn.functional.pad(stripe, (0, 0, 0, 32)).view(3840, 6144)
        generator = torch.Generator(device=weight.device).manual_seed(8320)
        for rows, scale in ((6, 1.0), (6, 0.015625), (6, 8.0), (48, 1.0), (96, 1.0)):
            x = torch.randn((rows, 6144), device=weight.device, generator=generator).bfloat16() * scale
            if not torch.equal(engram._project_decode_rows(x, shard), projection(x)):
                status.zero_()
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
        if int(status[0]):
            engram.register_buffer("decode_wkv_shard", shard, persistent=False)
            logger.info("Prepared TP8 Engram projection for layer %d", layer.layer_idx)


def prepare_tp_window(layers):
    """Agree on a single HCCS path before capturing any collective on the TP group."""
    pc = get_current_vllm_config().parallel_config
    if (
        pc.tensor_parallel_size != 8
        or pc.pipeline_parallel_size != 1
        or pc.data_parallel_size != 1
        or not hasattr(torch.ops._C_ascend, "ep8_wave")
        or get_node_count() != 1
    ):
        return
    group = get_tp_group().cpu_group
    rank = dist.get_rank(group)
    window = torch.classes._C_ascend.TpWindow(rank)
    # The BF16 reduction order matches the deterministic AIV tree only.
    supported = (
        torch.npu.device_count() == 8
        and os.getenv("HCCL_DETERMINISTIC", "").lower() == "true"
        and os.getenv("HCCL_OP_EXPANSION_MODE") == "AIV"
        and all(getattr(layer, "decode_rows", None) == 6 for layer in layers)
    )
    # All ranks must either use the row-parallel collective or defer it to the gate.
    local_projection = supported and all(
        hasattr(layer.self_attn, "decode_output_a") and layer.self_attn.wo_b.reduce_results for layer in layers
    )
    local = torch.tensor(
        [
            window.local_pid() if supported else -1,
            int(local_projection),
            *(int(hasattr(layer, "decode_mhc_qkv")) for layer in layers),
        ],
        dtype=torch.int64,
        device="cpu",
    )
    peers = [torch.empty_like(local) for _ in range(8)]
    dist.all_gather(peers, local, group=group)
    pids = [int(peer[0]) for peer in peers]
    if min(pids) <= 0 or len(set(pids)) != 8 or any(not torch.equal(peer[2:], local[2:]) for peer in peers):
        return
    _prepare_engram_shards(layers, group, rank)
    pids.pop(rank)
    key = window.export_key(pids)
    keys = [torch.empty_like(key) for _ in range(8)]
    dist.all_gather(keys, key, group=group)
    window.connect(keys)
    dist.barrier(group=group)
    reduce_output = all(int(peer[1]) for peer in peers)
    for layer in layers:
        layer.decode_window = window
        layer.decode_reduce_output = reduce_output
    logger.info("Prepared TP8 HCCS reduction for %d adjacent decode layers", int(local[2:].sum()))


def release_tp_window(layers):
    """Drain replays and unmap peer windows before their owners free the storage."""
    window = getattr(layers[0], "decode_window", None) if len(layers) else None
    if window is None:
        return
    group = get_tp_group().cpu_group
    torch.npu.synchronize()
    dist.barrier(group=group)
    window.disconnect()
    dist.barrier(group=group)
    window.close()
    for layer in layers:
        del layer.decode_window
        del layer.decode_reduce_output


def can_run_decode_moe(layer, x, *, batched=False):
    width = getattr(layer, "decode_rows", None)
    if batched:
        # Above eight requests the standard grouped matmul amortizes
        # dispatch better than the small-row EP8 projection on A2.
        if not width or not width < x.shape[0] <= 8 * width or x.shape[0] % width:
            return False
    elif width != x.shape[0]:
        return False
    return (
        x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and torch.npu.is_current_stream_capturing()
        and type(_EXTRA_CTX.moe_comm_method) is AllGatherCommImpl
        and not layer.mlp.experts._fused_output_is_reduced
        and layer.mlp.experts._needs_final_output_reduction()
    )


def _aligned(tensor):
    if tensor.data_ptr() % 32:
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


def decode_experts(runner, x, logits, input_ids, *, boundary=None):
    """Overlap shared W8 with route selection and W4 projection, joining before the BF16 sum."""
    name = runner._encode_layer_name()
    if isinstance(name, str) and name == "from_forward_context" and get_layer_from_name(name) is not runner:
        raise RuntimeError("Unexpected MoE layer order during EP8 capture")
    expert = runner.routed_experts
    logger.info_once("Capturing W4A8 EP8 decode with shared expert overlap")
    parent = torch.npu.current_stream()
    stream = shared_experts_calculation_stream()
    stream.wait_stream(parent)
    with torch.npu.stream(stream):
        shared = runner.ascend_shared_experts.forward(PreparedSharedExpertInput(x), RoutedMoEMilestones())
    scores, ids = expert._select_experts(x, logits, False, input_ids=input_ids)
    scores = _aligned(scores.float())
    first = expert.moe_config.ep_rank * expert.moe_config.num_local_experts
    mid, scales, idx, tags = torch.ops._C_ascend.ep8_up(
        x, _aligned(ids.int()), expert.w13_weight, expert.w13_weight_scale, expert.w13_scale_bias, first
    )
    args = (mid, tags, expert.w2_weight, expert.w2_weight_scale)
    # The two-wave schedule waits for shared experts before starting W2.
    # Wider batches benefit from overlapping the full W2 with shared work.
    if expert.moe_config.num_local_experts == 48 and x.shape[0] <= 12:
        parent.wait_stream(stream)
        if boundary is not None:
            logger.info_once("Capturing W2, HCCS reduction and next-layer Q-A/KV for %d rows", x.shape[0])
            inputs, packed, weight_scale, window = boundary
            inputs.extend((*args, expert.w2_scale_bias, scales, idx, scores, shared))
            return torch.ops._C_ascend.mhc_project(inputs, packed, weight_scale, window)
        logger.info_once("Capturing overlapped EP8 W2 and combine for %d rows", x.shape[0])
        output = torch.ops._C_ascend.ep8_wave(*args, expert.w2_scale_bias, scales, idx, scores, shared)
    else:
        raw = torch.ops._C_ascend.ep8_down(*args)
        parent.wait_stream(stream)
        output = torch.ops._C_ascend.ep8_combine(raw, expert.w2_scale_bias, scales, idx, tags, scores, shared)
    return runner._maybe_reduce_final_output(output, x.shape[1])
