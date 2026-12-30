# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bind the model's persistent metadata views once for single-request decode."""

import torch
from vllm.logger import logger
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata

from vllm_ascend.ops.triton.decode_metadata import _prepare_metadata


class DecodeLayout(ModelSpecificAttnMetadata):
    """Own every indirect tensor for the lifetime of a single worker's metadata graph."""

    def __init__(self):
        self.slots = []
        self.plans = []
        self.rings = []
        self.owners = []
        self.tables = {}

    def get_extra_attn_kwargs(self, attn_metadata_builder, num_reqs):
        return {"decode_layout": self}

    def slot(self, raw, pairs, flat, page_size, ratio, skip):
        self.slots.append((raw, pairs, flat, page_size, ratio, skip))

    def plan(self, op, destination):
        def record(*args, **kwargs):
            self.plans.append((op, destination, args, kwargs))
            return op(*args, **kwargs)

        return record

    def _table(self, op, args, kwargs, lengths, starts):
        # Keep CANN's own tiling decisions. A device-side lookup avoids a host
        # read of the accepted draft count and a new planner launch per step.
        ratio = kwargs["cmp_ratio"]
        options = dict(kwargs, cu_seqlens_q=starts)
        compressed = lengths // 2 if ratio == 2 else lengths
        residual = lengths % 2 if ratio == 2 else None
        table = lengths.new_empty((8193, 1024))
        for start in range(0, len(lengths), 128):
            rows = []
            for i in range(start, min(start + 128, len(lengths))):
                if "seqused_ori_kv" in options:
                    options["seqused_ori_kv"] = lengths[i : i + 1]
                    if ratio:
                        options["seqused_cmp_kv"] = compressed[i : i + 1]
                    if residual is not None:
                        options["cmp_residual_kv"] = residual[i : i + 1]
                else:
                    options["seqused_k"] = compressed[i : i + 1]
                    if residual is not None:
                        options["cmp_residual_k"] = residual[i : i + 1]
                rows.append(op(*args, **options))
            torch.stack(rows, out=table[start : start + len(rows)])
        return table

    def bind(self, output, tables, mappings, *, warmed=None):
        """Decline any layout that the fixed-width device program cannot represent."""
        counts = len(self.slots), len(self.plans), len(self.rings)
        if counts != (24, 5, 2):
            logger.info_once("Using graph metadata for slot, plan and ring counts %s", counts)
            return False
        meta = next((m for m in output.values() if getattr(m, "cmp_residual", None) is not None), None)
        proxy = next((m.cos for m in output.values() if getattr(m, "cos", None) is not None), None)
        if meta is None or not hasattr(proxy, "default_decode_tables"):
            return False
        lens = (meta.seq_lens, meta.cache_seq_lens, meta.cmp_residual)
        if any(x.numel() != 1 or x.dtype != torch.int32 for x in lens):
            return False
        ptr = []
        for raw, pairs, flat, page, ratio, skip in self.slots:
            offset = raw.data_ptr() - mappings.data_ptr()
            if (
                skip
                or ratio not in (1, 2)
                or page != 128 // ratio
                or offset % 8192
                or not 0 <= offset < 25 * 8192
                or raw.dtype != torch.int32
                or not raw.is_contiguous()
                or raw.numel() != 6
                or pairs.dtype != torch.int32
                or pairs.shape != (6, 2)
                or not pairs.is_contiguous()
                or flat.dtype != torch.int64
                or flat.shape != (6,)
                or not flat.is_contiguous()
            ):
                return False
            ptr.extend((offset // 4, pairs.data_ptr(), flat.data_ptr(), ratio - 1))
        rotary = tuple(proxy.default_decode_tables())
        if len(rotary) != 2:
            return False
        ring_args = []
        groups = {t.data_ptr(): i for i, t in enumerate(tables)}
        for block, ring, mask, src, ct, st, c, s in self.rings:
            group = groups.get(block.data_ptr())
            if (
                group not in (1, 2)
                or ring.numel() != 5
                or mask.numel() != 6
                or src.numel() != 6
                or any(not x.is_contiguous() for x in (ring, mask, src))
            ):
                return False
            ring_args.extend((ring, mask, src, ct, st, c, s, ct.stride(0), st.stride(0), ct.shape[0], group))
        for a, b, y, z in (*rotary, *(r[4:] for r in self.rings)):
            if (
                min(a.size(0), b.size(0)) < 8192
                or y.numel() != 384
                or z.numel() != 384
                or not y.is_contiguous()
                or not z.is_contiguous()
                or any(x.dtype != torch.float32 or x.shape[-1] != 64 or x.stride(-1) != 1 for x in (a, b, y, z))
            ):
                return False
        for _, dst, _, kw in self.plans:
            if (
                dst.shape != (1024,)
                or dst.dtype != torch.int32
                or not dst.is_contiguous()
                or kw.get("ori_topk_length") is not None
                or kw["max_seqlen_q"] != 6
                or kw["batch_size"] != 1
            ):
                return False
        if warmed is None:
            lengths = torch.arange(8193, device=mappings.device, dtype=torch.int32).clamp_min_(6)
            starts = lengths.new_tensor([0, 6])
        for op, dst, args, kw in self.plans:
            # Length values are supplied by the lookup index. All other
            # operator parameters must agree with the warmed configuration.
            key = (
                op,
                args,
                tuple((k, v if not isinstance(v, torch.Tensor) else (v.dtype, v.shape)) for k, v in kw.items()),
            )
            if warmed is None:
                table = self._table(op, args, kw, lengths, starts)
            else:
                if key not in warmed:
                    return False
                table = warmed[key]
            self.tables[key] = table
            ptr.extend((table.data_ptr(), dst.data_ptr()))
        self.owners.extend(rotary)
        for a, b, y, z in rotary:
            ptr.extend((a.data_ptr(), b.data_ptr(), y.data_ptr(), z.data_ptr(), a.stride(0), b.stride(0)))
        self.args = (torch.tensor(ptr, dtype=torch.int64, device=mappings.device), *lens, *ring_args)
        return True

    def launch(self, args, *, warmup=False):
        if warmup:
            _prepare_metadata.warmup(*args, *self.args, grid=(54,))
        else:
            _prepare_metadata[(54,)](*args, *self.args)
