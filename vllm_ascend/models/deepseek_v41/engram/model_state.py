# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/nvidia/model_state.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from copy import copy
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.deepseek_v41.decode_metadata import DecodeLayout
from vllm_ascend.models.deepseek_v41.decoder_replay_state import DecoderReplayInputs, DecoderReplayState
from vllm_ascend.ops.triton.engram_lookback import prepare_batch_pages, prepare_decode_pages, prepare_decode_row
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.model_states.default import AscendModelState, ReplayAttnMetadata


@triton.jit
def _pad_v2_replayed_slots_kernel(
    slot_mappings_ptr,
    group_stride,
    cacheable_groups_ptr,
    query_start_loc_ptr,
    positions_ptr,
    replay_start_ptr,
    replay_window,
    pad_slot_id,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(replay_start_ptr + req)
    if start <= 0:
        return
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    for tok in range(begin, end, BLOCK):
        offsets = tok + tl.arange(0, BLOCK)
        pos = tl.load(positions_ptr + offsets, mask=offsets < end, other=0)
        replayed = (offsets < end) & (pos >= start) & (pos < start + replay_window)
        for i in tl.static_range(NUM_GROUPS):
            group = tl.load(cacheable_groups_ptr + i)
            tl.store(
                slot_mappings_ptr + group * group_stride + offsets,
                pad_slot_id,
                mask=replayed,
            )


class EngramModelState(AscendModelState):
    """AscendModelState plus the engram lookback window and overlapped lookups.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start. The runner keeps the full token history on
    device, so the window is gathered there every step. Lookup rows are then
    produced inside the forward context on the model's auxiliary stream:
    ``prepare_engram_inputs`` (with this step's ``cg_mode``) publishes
    persistent buffers plus ready events the model waits on (see
    ``DeepseekV41Model``).
    """

    _engram_graph_inputs: dict[str, torch.Tensor] | None = None
    _engram_inputs: dict[str, Any] | None = None

    def _initialize_decoder_replay(self) -> None:
        # Engram uses the model-specific replay state instead of preparing
        # a second replay batch in AscendModelState.
        self.decoder_replay = None

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._replay_start_np: npt.NDArray[np.int32] = np.zeros(self.max_num_reqs, dtype=np.int32)
        # PCP represents each prefill's front/back chunks as separate local
        # requests. Only the gathered replay metadata uses that local layout.
        max_num_local_reqs = self.max_num_reqs
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            max_num_local_reqs *= 2
        self._replay_start = CpuGpuBuffer(max_num_local_reqs, dtype=torch.int32, device=device, pin_memory=False)
        self._zero_replay_start = torch.zeros_like(self._replay_start.gpu)
        self._global_replay_start = CpuGpuBuffer(self.max_num_reqs, dtype=torch.int32, device=device, pin_memory=False)
        self._replay_groups: tuple[int, torch.Tensor] | None = None
        layers = getattr(model, "decoder_replay_layers", None)
        self.decoder_replay_state = DecoderReplayState(vllm_config, layers, device) if layers is not None else None
        self._decode_template = None
        self._prepared_row = None
        self._metadata_graphs: dict[int, tuple] = {}
        self._decode_layout = None
        self._plan_tables = None
        self._prepared_metadata = None
        transfer = vllm_config.kv_transfer_config
        self._store_decode = (
            transfer is not None
            and transfer.kv_connector == "AscendStoreConnector"
            and transfer.kv_role == "kv_both"
            and not transfer.get_from_extra_config("use_layerwise", False)
            and not transfer.get_from_extra_config("save_decode_cache", False)
        )
        self._store_idle = False
        self._uniform_decode = (
            HAS_TRITON
            and vllm_config.speculative_config is not None
            and vllm_config.speculative_config.method == "dspark"
            and vllm_config.speculative_config.num_speculative_tokens == 5
            and (transfer is None or self._store_decode)
            and vllm_config.parallel_config.data_parallel_size == 1
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            # Bounded replay only compacts prefills. Leave single-request
            # length-specialized plans disabled when replay is configured.
            and (self.max_num_reqs > 1 or not vllm_config.cache_config.swa_bounded_replay)
            and get_current_hardware_profile().supports(HardwareCapability.DSV41_SMALL_DECODE)
        )
        self._decode_supported = self.max_num_reqs == 1 and self._uniform_decode and transfer is None
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        self._cg_mode: CUDAGraphMode | None = None
        if depth > 0:
            model.register_forward_pre_hook(self._prepare_engram_before_forward, with_kwargs=True)
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full((self.max_num_reqs, depth), -1, dtype=torch.int32, device=device)
            if getattr(model, "supports_engram_graph_producer", False):
                self._engram_graph_inputs = {
                    # Separate from FIA's max_reqs+2 query buffer: its padding
                    # row must not become a real Engram request/history row.
                    "engram_query_start_loc": torch.zeros(self.max_num_reqs + 1, dtype=torch.int32, device=device),
                    "engram_valid_token_count": torch.zeros(1, dtype=torch.int32, device=device),
                }

    def add_request(self, req_index: int, new_req_data) -> None:
        self._decode_template = None
        super().add_request(req_index, new_req_data)
        self._replay_start_np[req_index] = int(getattr(new_req_data, "replay_start", 0))
        if self.decoder_replay_state is not None:
            params = new_req_data.sampling_params
            aux_output_config = getattr(getattr(self, "vllm_config", None), "aux_output_config", None)
            self.decoder_replay_state.keeps_rows[req_index] = (
                params is not None
                and (params.prompt_logprobs is not None or params.prompt_logprob_token_ids is not None)
            ) or bool(getattr(aux_output_config, "enable_return_routed_experts", False))
            self.decoder_replay_state.has_mm_req[req_index] = bool(getattr(new_req_data, "mm_features", None))

    def finish_execution(self, *, failed: bool) -> None:
        # Engram owns its lookup buffers and events. Keep their retirement
        # beside the input preparation instead of exposing them to the runner.
        try:
            if self.decoder_replay_state is not None:
                self.decoder_replay_state.wait_for_metadata()
            self._store_idle = False
            self._engram_inputs = None
            self.model.retire_engram_lookups(reset_events=failed)
        finally:
            super().finish_execution(failed=failed)

    def decode_capture_bounds(self, desc):
        """Capture only graphs whose compressed prefix fits in the 512-key budget."""
        if not self._decode_supported or desc.num_tokens != 6 or self.decoder_replay_state is not None:
            return ()
        layers = [module for module in self.model.modules() if getattr(module, "decode_rows", None) == 6]
        if not layers or not all(hasattr(layer, "decode_window") for layer in layers):
            return ()
        self._decode_attentions = [
            layer.self_attn for layer in layers if layer.self_attn.v41_impl.role.has_long_context
        ]
        if not self._decode_attentions or any(
            attn.v41_impl.topology.index_topk != 512 for attn in self._decode_attentions
        ):
            return ()
        # floor(length / 2) still fits 512 at 1025.
        return (512, 1025)

    def set_decode_capture_bound(self, limit):
        for attn in self._decode_attentions:
            ratio = attn.v41_impl.role.compress_ratio
            attn.decode_full_prefix = bool(limit and ratio in (1, 2) and limit // ratio <= 512)

    @torch.inference_mode()
    def warmup_decode_metadata(self, runner):
        """Build length-indexed CANN plans before the first streaming request."""
        if (
            not self._decode_supported
            or not getattr(self, "_decode_attentions", None)
            or self.max_model_len != 8192
            or self.device_metadata is not None
            or self.decoder_replay_state is not None
            or self.decoder_replay is not None
            or self.pcp_manager is not None
            or self.lookback_token_ids is None
            or runner.dcp_size != 1
            or runner.input_buffers.use_upstream_inputs
            or getattr(self, "_offload_req_ids", None) is not None
            or self._plan_tables is not None
        ):
            return
        tables = runner.block_tables
        if (
            list(tables.block_sizes) != [128, 32, 32] + [128] * 22
            or tables.slot_mappings.shape != (25, 2048)
            or tables.cp_size != 1
            or not hasattr(tables, "sliding_window_reach")
        ):
            return
        batch = AscendInputBatch.make_dummy(
            1, 6, runner.input_buffers, max_query_len=6, is_padding=False, uniform_token_count=6
        )
        blocks = tables.get_dummy_block_tables(1)
        slots = tables.get_dummy_slot_mappings(6)
        layout = DecodeLayout()
        output = super().prepare_attn(
            batch,
            CUDAGraphMode.FULL,
            blocks,
            slots,
            runner.attn_groups,
            runner.kv_cache_config,
            model_specific_attn_metadata=layout,
        )
        if layout.bind(output, blocks, slots):
            prepare_decode_pages(
                runner.req_states,
                batch,
                runner.input_buffers.query_start_loc,
                self.lookback_token_ids,
                tables,
                metadata=layout,
                warmup=True,
            )
            self._plan_tables = layout.tables
            logger.info("Warmed single-launch verification metadata with %d native plans", len(self._plan_tables))

    @staticmethod
    def _store_is_idle(metadata) -> bool:
        # Import lazily to avoid initializing the KV pool for local inference.
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata

        return isinstance(metadata, AscendConnectorMetadata) and not (
            metadata.requests
            or metadata.loading_req_ids
            or metadata.preempted_req_ids
            or metadata.cancelled_load_req_ids
            or metadata.scheduler_gva_read_lease is not None
            or metadata.snapshot_batch_id is not None
        )

    def _supports_batch_pages(self, tables, states, req):
        groups = tables.num_kv_cache_groups
        return (
            hasattr(tables, "sliding_window_reach")
            and groups in (13, 25)
            and tables.slot_mappings.shape[0] == groups
            and tables.slot_mappings.is_contiguous()
            and tables.num_blocks.gpu.shape == (groups, self.max_num_reqs)
            and tables.num_blocks.gpu.is_contiguous()
            and tables.cp_size == 1
            # Page copies iterate over assigned blocks, independent of table capacity.
            and (
                self.max_model_len <= 131072 or np.all(states.num_computed_tokens_np[req.idx_mapping_np] + 6 <= 131072)
            )
        )

    def prepare_decode_inputs(self, runner, scheduler, req, desc, num_loras):
        """Reuse immutable mappings only for stable, unpadded verification batches."""
        self._prepared_row = None
        self._store_idle = self._store_decode and self._store_is_idle(scheduler.kv_connector_metadata)
        states = runner.req_states
        size = len(req.req_ids)
        capacity = self.max_num_reqs
        tables = runner.block_tables
        if (
            not self._uniform_decode
            or (self._store_decode and (not self._store_idle or capacity == 1))
            or req.has_prefill
            or not 1 <= size <= 16
            or not size <= capacity <= 32
            or req.num_tokens != 6 * size
            or desc.cg_mode != CUDAGraphMode.FULL
            or desc.num_tokens != 6 * size
            or desc.num_reqs not in (None, size)
            or req.num_draft_tokens_np is None
            or not np.all(req.num_draft_tokens_np == 5)
            or (capacity == 1 and req.idx_mapping_np[0] != 0)
            or not np.all(req.num_scheduled_tokens == 6)
            or num_loras
            or scheduler.has_structured_output_requests
            or self.kvpp_is_dummy_run
            or np.any(req.num_computed_prefill_tokens_np < req.prefill_len_np)
            or self.pcp_manager is not None
            or runner.dcp_size != 1
            or runner.adaptive_verification is not None
            or not runner._can_skip_spec_cpu_length_sync()
            or runner.model_config.rswa_window is not None
            or self.num_new_sampled_tokens_per_step != 1
            or self.lookback_token_ids is None
            or self.lookback_token_ids.shape != (capacity, 3)
            or states.draft_tokens.shape != (capacity, 5)
            or not states.draft_tokens.is_contiguous()
            or states.last_sampled_tokens.numel() != capacity
            or not states.last_sampled_tokens.is_contiguous()
            or states.all_token_ids.gpu.stride(-1) != 1
            or runner.input_buffers.query_start_loc.numel() not in (capacity + 1, capacity + 2)
            or (capacity > 1 and not self._supports_batch_pages(tables, states, req))
        ):
            self._decode_template = None
            return None
        template = self._decode_template
        if (
            template is None
            or template.req_ids != req.req_ids
            or not np.array_equal(template.idx_mapping_np, req.idx_mapping_np)
        ):
            batch = runner._prepare_inputs_impl(scheduler, req, desc)
            if (
                batch.num_reqs_after_padding == size
                and batch.num_tokens_after_padding == 6 * size
                and batch.is_padding is not None
            ):
                self._decode_template = copy(batch)
                self._decode_template.idx_mapping_np = req.idx_mapping_np.copy()
                self._decode_template.req_ids = copy(req.req_ids)
            return batch
        runner._check_finegrained_tp_graph_step(desc.cg_mode)
        runner._update_seq_lens_cpu(scheduler, req)
        runner.eplb.set_batch_phase(False)
        batch = copy(template)
        batch.req_ids = req.req_ids
        batch.idx_mapping_np = req.idx_mapping_np
        batch.num_scheduled_tokens = req.num_scheduled_tokens
        batch.num_draft_tokens_per_req = req.num_draft_tokens_np
        batch.num_computed_tokens_np = states.num_computed_tokens_np[req.idx_mapping_np]
        batch.prefill_len_np = req.prefill_len_np
        batch.num_computed_prefill_tokens_np = req.num_computed_prefill_tokens_np
        batch.max_seq_len_np = req.max_seq_len_np
        batch.is_prefilling_np = req.is_prefilling_np
        batch.prefill_runs_as_decode_np = req.prefill_runs_as_decode_np
        batch.decode_graph_eligible = req.decode_graph_eligible
        batch.seq_lens_cpu_upper_bound = torch.from_numpy(batch.num_computed_tokens_np + req.num_scheduled_tokens)
        self._prepared_metadata = None
        if capacity > 1:
            batch.prepared_cache_inputs = prepare_batch_pages(
                states, batch, runner.input_buffers.query_start_loc, self.lookback_token_ids, tables
            )
            logger.info_once(
                "Fused verification inputs and %d cache groups for %d requests", tables.num_kv_cache_groups, size
            )
        elif (
            hasattr(tables, "sliding_window_reach")
            and tables.num_kv_cache_groups == 25
            and tables.slot_mappings.shape == (25, 2048)
            and tables.slot_mappings.is_contiguous()
            and tables.num_blocks.gpu.shape == (25, 1)
            and tables.num_blocks.gpu.is_contiguous()
            and tables.cp_size == 1
            and self.max_model_len <= 8192
            and min(tables.block_sizes) >= 32
            and all(t.shape[0] == 1 and t.shape[1] <= 256 for t in tables.input_block_tables)
        ):
            layout = self._decode_layout
            if layout is not None and list(tables.block_sizes) == [128, 32, 32] + [128] * 22:
                self._prepared_metadata = batch
            else:
                layout = None
            batch.prepared_cache_inputs = prepare_decode_pages(
                states, batch, runner.input_buffers.query_start_loc, self.lookback_token_ids, tables, metadata=layout
            )
        else:
            prepare_decode_row(states, batch, runner.input_buffers.query_start_loc, self.lookback_token_ids)
        self._prepared_row = batch
        return batch

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata=None,
    ) -> dict[str, Any]:
        # prepare_inputs runs before any forward context, so the graph mode of
        # this step is only known here; engram overlap dispatch keys off it.
        self._cg_mode = cudagraph_mode
        self.decode_length_bound = 0
        if (
            getattr(self, "_prepared_row", None) is input_batch
            and self.max_num_reqs == 1
            and not for_capture
            and not input_batch.has_prefill
            and input_batch.seq_lens_cpu_upper_bound is not None
            and input_batch.seq_lens_cpu_upper_bound.device.type == "cpu"
        ):
            self.decode_length_bound = int(input_batch.seq_lens_cpu_upper_bound[0])
        if self._replay_groups is None:
            groups = kv_cache_config.kv_cache_groups
            self._replay_groups = (
                max((group.prefix_replay_tokens for group in groups), default=0),
                torch.tensor(
                    [i for i, group in enumerate(groups) if group.prefix_cacheable],
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
        replay_window, cacheable_groups = self._replay_groups
        num_reqs = input_batch.num_reqs
        # Attention metadata uses the padded request shape for FULL graphs. Keep
        # replay_start the same length as query_start_loc/seq_lens so padded rows
        # are explicit zero boundaries instead of indexing past the actual batch.
        metadata_num_reqs = input_batch.num_reqs_after_padding if cudagraph_mode == CUDAGraphMode.FULL else num_reqs
        replay_np = np.where(
            input_batch.is_prefilling_np[:num_reqs],
            self._replay_start_np[input_batch.idx_mapping_np[:num_reqs]],
            0,
        )
        has_replay_start = bool(replay_np.any())
        if has_replay_start:
            self._replay_start.np[:num_reqs] = replay_np
            self._replay_start.np[num_reqs:metadata_num_reqs].fill(0)
            replay_start = self._replay_start.copy_to_gpu(metadata_num_reqs)
        else:
            # The decoder compactor still needs encoder floors even on a
            # cold prefill. Keep the zeros separate from the live hit buffer.
            replay_start = self._zero_replay_start[:metadata_num_reqs]
        pcp_context = None
        if self.pcp_manager is not None and not input_batch.is_dummy:
            pcp_context = self.pcp_manager.build_attention_context(input_batch, block_tables, slot_mappings)
        if pcp_context is not None:
            assert self.pcp_manager is not None
            if replay_window > 0 and cacheable_groups.numel() > 0:
                global_batch = pcp_context.global_batch
                global_reqs = global_batch.num_reqs
                global_replay_np = np.where(
                    global_batch.is_prefilling_np[:global_reqs],
                    self._replay_start_np[global_batch.idx_mapping_np[:global_reqs]],
                    0,
                )
                if global_replay_np.any():
                    self._global_replay_start.np[:global_reqs] = global_replay_np
                    global_start = self._global_replay_start.copy_to_gpu(global_reqs)
                    _pad_v2_replayed_slots_kernel[(global_reqs,)](
                        pcp_context.global_slot_mappings,
                        pcp_context.global_slot_mappings.stride(0),
                        cacheable_groups,
                        global_batch.query_start_loc,
                        global_batch.positions,
                        global_start,
                        replay_window,
                        PAD_SLOT_ID,
                        NUM_GROUPS=cacheable_groups.numel(),
                        BLOCK=1024,
                    )
                    self.pcp_manager.refresh_gathered_slot_mappings(slot_mappings)
        elif replay_window > 0 and has_replay_start and cacheable_groups.numel() > 0:
            _pad_v2_replayed_slots_kernel[(num_reqs,)](
                slot_mappings,
                slot_mappings.stride(0),
                cacheable_groups,
                input_batch.query_start_loc,
                input_batch.positions,
                replay_start,
                replay_window,
                PAD_SLOT_ID,
                NUM_GROUPS=cacheable_groups.numel(),
                BLOCK=1024,
            )
        # No prefix-cache replay is active for the ordinary request path. Do
        # not opt every FULL graph step into the bounded-replay band metadata:
        # the optional ori_topk_length input changes the graph attention path
        # even when every boundary is zero. Real replay steps still carry the
        # padded, graph-shaped buffer above.
        if model_specific_attn_metadata is None and has_replay_start:
            model_specific_attn_metadata = ReplayAttnMetadata(replay_start)
        attn_metadata = None
        if (
            not for_capture
            and ubatch_idx == 0
            and getattr(self, "_uniform_decode", False)
            and (not self._store_decode or self._store_idle)
            and not input_batch.is_dummy
            and not input_batch.has_prefill
            and self.pcp_manager is None
            and 1 <= num_reqs <= 16
            and num_reqs == metadata_num_reqs
            and input_batch.num_tokens == input_batch.num_tokens_after_padding == 6 * num_reqs
            and input_batch.num_draft_tokens_per_req is not None
            and np.all(input_batch.num_draft_tokens_per_req == 5)
            and cudagraph_mode == CUDAGraphMode.FULL
            and model_specific_attn_metadata is None
            and self.device_metadata is None
            and self.decoder_replay is None
            and getattr(self, "_offload_req_ids", None) is None
            and getattr(self.kvpp_runtime, "scheduler", None) is None
            and len(block_tables) in (13, 25)
            and isinstance(slot_mappings, torch.Tensor)
            and not torch.npu.is_current_stream_capturing()
        ):
            tensors = (
                input_batch.positions,
                input_batch.seq_lens,
                input_batch.query_start_loc,
                slot_mappings,
                *block_tables,
            )
            binding = (
                id(kv_cache_config),
                id(attn_groups),
                input_batch.attn_state,
                tuple((t.data_ptr(), t.shape, t.stride(), t.dtype) for t in tensors),
            )
            # Bind each unpadded bucket independently. The device reads live
            # sequence lengths and page rows on every replay.
            if num_reqs not in self._metadata_graphs:
                # All dynamic lengths and page IDs are device inputs. Keep the allocation
                # owners and metadata views alive through every replay of this graph.
                graph = torch.npu.NPUGraph()
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                layout = (
                    DecodeLayout()
                    if input_batch.prepared_cache_inputs is not None and self._plan_tables is not None
                    else None
                )
                with torch.npu.graph(graph, stream=stream):
                    output = super().prepare_attn(
                        input_batch,
                        cudagraph_mode,
                        block_tables,
                        slot_mappings,
                        attn_groups,
                        kv_cache_config,
                        model_specific_attn_metadata=layout,
                    )
                if layout is not None and layout.bind(output, block_tables, slot_mappings, warmed=self._plan_tables):
                    self._decode_layout = layout
                self._metadata_graphs[num_reqs] = (binding, graph, output, tensors, stream)
                logger.info_once("Captured metadata for %d requests and %d cache groups", num_reqs, len(block_tables))
            saved, graph, output, _, _ = self._metadata_graphs[num_reqs]
            if saved == binding:
                if self._prepared_metadata is input_batch:
                    logger.info_once("Single-launch decode metadata active for 25 groups, 24 slot views and 5 plans")
                else:
                    graph.replay()
                self.block_tables, self.slot_mappings = block_tables, slot_mappings
                self.kv_cache_config = kv_cache_config
                self.attn_metadata = output
                attn_metadata = output
        if attn_metadata is None:
            attn_metadata = super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        # FULL decode also clears the previous prefill's compacted rows.
        if self.decoder_replay_state is not None:
            self.decoder_replay_state.prepare(
                DecoderReplayInputs(
                    input_batch,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    replay_start,
                    self.pcp_context,
                    metadata_producer_stream=(
                        self.device_metadata.executor.stream if self.device_metadata is not None else None
                    ),
                ),
                cudagraph_mode,
                for_capture=for_capture,
            )
        return attn_metadata

    def prepare_engram_inputs(self, input_batch: AscendInputBatch, req_states) -> dict[str, Any]:
        model_inputs: dict[str, Any] = {}
        window = self.lookback_token_ids
        if window is None:
            return model_inputs
        dummy = input_batch.is_dummy or self.kvpp_is_dummy_run
        batch = input_batch
        token_indices = None
        if self.pcp_context is not None and not dummy:
            # Hash contiguous requests; select local rows only after hashing.
            batch = self.pcp_context.global_batch
            token_indices = self.pcp_context.local_token_indices
        if dummy:
            # Idle ranks still participate in lookup, but have no history.
            window.fill_(-1)
        elif getattr(self, "_prepared_row", None) is not batch:
            all_token_ids = req_states.all_token_ids.gpu
            depth = window.shape[1]
            from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel

            _gather_lookback_kernel[(window.shape[0],)](
                window,
                batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                all_token_ids,
                all_token_ids.stride(0),
                batch.num_reqs,
                DEPTH=depth,
                BLOCK_DEPTH=triton.next_power_of_2(depth),
            )
        model_inputs["lookback_token_ids"] = window
        if self._engram_graph_inputs is not None and self._cg_mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            graph_inputs = self._engram_graph_inputs
            query = graph_inputs["engram_query_start_loc"]
            valid_tokens = 0 if dummy else batch.num_tokens
            query.fill_(valid_tokens)
            if not dummy:
                query[: batch.num_reqs + 1].copy_(batch.query_start_loc[: batch.num_reqs + 1])
            graph_inputs["engram_valid_token_count"].fill_(valid_tokens)
            model_inputs.update(graph_inputs)
            # Replay reads these buffers directly, bypassing the model pre-hook.
            return model_inputs
        # DP lookup needs the forward context, which is not established yet.
        self._engram_inputs = {
            "input_ids": batch.input_ids[: batch.num_tokens],
            "positions": batch.positions[: batch.num_tokens],
            "padded_tokens": input_batch.num_tokens_after_padding,
            "lookback_token_ids": window,
            "query_start_loc": None if dummy else batch.query_start_loc[: batch.num_reqs + 1],
            "cg_mode": self._cg_mode,
            "force_dummy": dummy,
            "token_indices": token_indices,
        }
        model_inputs.update(self.model.prepare_engram_graph_inputs(input_batch.num_tokens_after_padding))
        return model_inputs

    def prepare_engram_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        self._engram_inputs = None
        model_inputs: dict[str, Any] = {}
        window = self.lookback_token_ids
        if window is not None:
            # The captured graph reads this buffer; replays refill it in place.
            window.fill_(-1)
            model_inputs["lookback_token_ids"] = window
            if self._engram_graph_inputs is not None:
                for buffer in self._engram_graph_inputs.values():
                    buffer.zero_()
                model_inputs.update(self._engram_graph_inputs)
                return model_inputs
            prime_engram = getattr(self.model, "prime_engram_v2_graph_inputs", None)
            if prime_engram is not None:
                model_inputs.update(prime_engram(num_tokens))
        return model_inputs

    def _prepare_engram_before_forward(self, model, args, kwargs) -> None:
        if self.has_pending_engram:
            kwargs.update(self.prepare_engram())

    @property
    def has_pending_engram(self) -> bool:
        return self._engram_inputs is not None

    def prepare_engram(self) -> dict[str, Any]:
        """Refresh buffers once inside eager forward or before FULL replay."""
        assert self._engram_inputs is not None
        model_inputs = self.model.prepare_engram_inputs(**self._engram_inputs)
        self._engram_inputs = None
        return model_inputs
