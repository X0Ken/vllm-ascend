# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Role] Project Engram rows and inject gated values into residual streams.
[Invariants] Rotated checkpoints compute the gate in the original hidden basis.
[Timeouts & Locks] Current-stream tensor work; no host waits or locks.
[Side-Effect Policy] Gate results are returned in a separate output tensor.
"""

import torch
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.engram_gate import fused_engram_gate
from vllm_ascend.ops.triton.engram_gate_a3 import fused_engram_gate_a3

from .common import engram_gate


@torch.library.custom_op("vllm_ascend::dsv41_hbm_engram_gate", mutates_args=())
def hbm_engram_gate(
    hidden: torch.Tensor, kv: torch.Tensor, weight: torch.Tensor, blocked: torch.Tensor, eps: float
) -> torch.Tensor:
    from tile_kernels.engram import engram_gate_fwd  # type: ignore[import-not-found]

    heads, dim = hidden.shape[1:]
    return engram_gate_fwd(
        hidden,
        kv.unflatten(-1, (heads + 1, dim)),
        weight,
        None,
        eps,
        1e-6,
        save_for_backward=False,
        image_token_mask=blocked,
        inplace=False,
    )[0]


@hbm_engram_gate.register_fake
def _fake_hbm_engram_gate(hidden, kv, weight, blocked, eps):
    return torch.empty_like(hidden)


class AscendEngram(nn.Module):
    """Consume rows prepared by the v1 runner in the checkpoint residual basis."""

    def __init__(self, config, quant_config, prefix: str, *, use_wkv_tp: bool = False) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        output_size = (self.hc_mult + 1) * self.dim
        tp_size = get_tensor_model_parallel_world_size() if use_wkv_tp else 1
        shard_wkv = tp_size > 1 and output_size % tp_size == 0
        projection = ColumnParallelLinear if shard_wkv else ReplicatedLinear
        self.wkv = projection(
            (config.engram_max_ngram_size - 1) * config.engram_n_heads * config.engram_head_dim,
            output_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wkv",
            return_bias=False,
            **({"gather_output": True} if shard_wkv else {}),
        )
        self.q_weight = nn.Parameter(torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16))
        self.k_weight = nn.Parameter(torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16))

    @staticmethod
    def _project_decode_rows(rows, shard):
        local = torch.nn.functional.linear(rows, shard)
        gathered = get_tp_group().all_gather(local, dim=0)
        # Drop each stripe's 32 padding channels and undo rank-major ordering.
        n = rows.shape[0]
        return gathered.view(8, n, 20, 192)[..., :160].permute(1, 2, 0, 3).contiguous().view(n, 25600)

    def supports_packed_lookup(self) -> bool:
        from vllm_ascend.quantization.methods import AscendW8A8MXFP8DynamicLinearMethod

        method = self.wkv.quant_method
        if not isinstance(method, AscendW8A8MXFP8DynamicLinearMethod):
            method = getattr(method, "quant_method", None)
        return isinstance(method, AscendW8A8MXFP8DynamicLinearMethod) and method.group_size == 32

    def forward(
        self,
        hidden_states: torch.Tensor,
        rows: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        token_mask: torch.Tensor,
        rotation: torch.Tensor | None,
    ) -> torch.Tensor:
        if isinstance(rows, tuple):
            kv = self.wkv.quant_method.apply(self.wkv, rows, bias=None)
            if hasattr(self, "hbm_gate_weight"):
                return hbm_engram_gate(hidden_states, kv, self.hbm_gate_weight, token_mask, self.eps)
        elif (
            hasattr(self, "decode_wkv_shard")
            and rows.ndim == 2
            and rows.shape[1] == 6144
            and 6 <= rows.shape[0] <= 96
            and rows.shape[0] % 6 == 0
            and rows.dtype == torch.bfloat16
            and rows.is_contiguous()
            and torch.npu.is_current_stream_capturing()
        ):
            kv = self._project_decode_rows(rows, self.decode_wkv_shard)
        else:
            kv = self.wkv(rows)
        if rotation is not None:
            if rotation.device != hidden_states.device or kv.device != hidden_states.device:
                raise ValueError("Rotated Engram requires hidden states, projected KV, and rotation on the same device")
            if hidden_states.ndim != 3 or hidden_states.shape[1:] != (self.hc_mult, self.dim):
                raise ValueError("Rotated Engram hidden states must have shape [tokens, hc_mult, hidden_size]")
            if kv.shape != (hidden_states.shape[0], (self.hc_mult + 1) * self.dim):
                raise ValueError("Rotated Engram projected KV must have shape [tokens, (hc_mult + 1) * hidden_size]")
            if rotation.ndim == 2:
                block_size, columns = rotation.shape
                if not block_size or block_size != columns or self.dim % block_size:
                    raise ValueError("Engram rotation must be a non-empty square block whose width divides hidden_size")
        if hidden_states.device.type == "npu":
            profile = get_current_hardware_profile()
            if rotation is None and profile.supports(HardwareCapability.ENGRAM_UNROTATED_GATE):
                return fused_engram_gate(
                    hidden_states,
                    kv,
                    self.q_weight,
                    self.k_weight,
                    token_mask,
                    self.eps,
                )
            if (
                rotation is not None
                and rotation.ndim == 2
                and hidden_states.stride(-1) == 1
                and kv.stride(-1) == 1
                and profile.supports(HardwareCapability.ENGRAM_ROTATED_GATE)
            ):
                return fused_engram_gate_a3(
                    hidden_states, kv, self.q_weight, self.k_weight, rotation, token_mask, self.eps
                )
        key, value = kv.split([self.hc_mult * self.dim, self.dim], -1)
        return engram_gate(
            hidden_states,
            key.view(hidden_states.shape[0], self.hc_mult, self.dim),
            value,
            self.q_weight.float() * self.k_weight.float(),
            rotation,
            token_mask,
            self.eps,
        )
