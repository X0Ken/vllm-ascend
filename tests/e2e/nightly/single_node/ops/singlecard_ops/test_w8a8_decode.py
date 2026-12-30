# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.deepseek_v41.input_projections import prepare_decode_qkv, project_w8a8_decode_qkv
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
from vllm_ascend.utils import enable_custom_op


@pytest.fixture(autouse=True)
def require_decode_kernels():
    if not get_current_hardware_profile().supports(HardwareCapability.W8A8_SHARED_EXPERT_DECODE):
        pytest.skip("Requires the A2 W8A8 decode kernels")
    assert enable_custom_op()
    torch.manual_seed(41)


def _linear(k, n):
    layer = torch.nn.Module()
    weight = torch.randint(-64, 64, (k, n), dtype=torch.int8, device="npu")
    layer.register_buffer("weight", weight)
    layer.register_buffer("weight_scale", torch.full((n,), 1 / 256, device="npu", dtype=torch.bfloat16))
    return layer


@pytest.mark.parametrize("rows", [5, 6, 12, 48, 80, 96])
@torch.inference_mode()
def test_shared_expert_projections(rows):
    for k, n, width in ((5120, 576, 32), (288, 5120, 256)):
        layer = _linear(k, n)
        layer.quant_method = SimpleNamespace(process_weights_after_loading=lambda layer: None)
        AscendSharedExperts._prepare_decode_weight(layer, (k, n), width)
        layer.quant_method.process_weights_after_loading(layer)
        x = torch.randint(-127, 128, (rows, k), dtype=torch.int8, device="npu")
        expected = x.cpu().int() @ layer.weight.cpu().int()
        if k == 5120:
            actual = torch.ops._C_ascend.shared_expert_up(x, layer.shared_decode_weight)
        else:
            scale = torch.rand(rows, device="npu")
            actual = torch.ops._C_ascend.shared_expert_down(x, layer.shared_decode_weight, layer.weight_scale, scale)
            expected = (expected.float() * (scale.cpu()[:, None] / 256)).bfloat16()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        assert "shared_decode_weight" not in layer.state_dict()


@pytest.mark.parametrize("rows,slot_dtype", [(5, torch.int32), (6, torch.int64), (48, torch.int32), (96, torch.int64)])
@torch.inference_mode()
def test_decode_qkv(rows, slot_dtype):
    attn = torch.nn.Module()
    attn.head_dim, attn.nope_head_dim = 512, 448
    attn.v41_impl = SimpleNamespace(multistream_dsv4_dsa_overlap=True)
    attn.wq_a, attn.wkv, attn.wq_b = _linear(5120, 1280), _linear(5120, 512), _linear(1280, 4096)
    for name, size in (("q_norm", 1280), ("kv_norm", 512)):
        weight = torch.ones(size, device="npu", dtype=torch.bfloat16)
        setattr(attn, name, SimpleNamespace(weight=weight, variance_epsilon=1e-20))
    cache = torch.zeros(2, 128, 1, 512, dtype=torch.bfloat16, device="npu")[:, :rows]
    attn.dsa_attn = SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=cache))
    prepare_decode_qkv([SimpleNamespace(self_attn=attn)])
    slots = torch.tensor([[1, i] for i in range(rows - 1)] + [[-1, -1]], dtype=slot_dtype, device="npu")
    hidden = torch.randn(rows, 5120, device="npu", dtype=torch.bfloat16)
    cos = torch.zeros(rows, 1, 1, 64, device="npu")
    sin = torch.ones_like(cos)
    q, qr, (qi, qs) = project_w8a8_decode_qkv(attn, hidden, cos, sin, SimpleNamespace(slot_mapping=slots))

    def matmul(x, scale, proj):
        return torch_npu.npu_quant_matmul(
            x, proj.weight, proj.weight_scale, pertoken_scale=scale, output_dtype=torch.bfloat16
        )

    def rotate(x):
        result = x.cpu().clone()
        result[..., 448::2] = -x.cpu()[..., 449::2]
        result[..., 449::2] = x.cpu()[..., 448::2]
        return result

    x, scale = torch_npu.npu_dynamic_quant(hidden)
    expected_qr = torch_npu.npu_rms_norm(matmul(x, scale, attn.wq_a), attn.q_norm.weight, epsilon=1e-20)[0]
    expected_kv = torch_npu.npu_rms_norm(matmul(x, scale, attn.wkv), attn.kv_norm.weight, epsilon=1e-20)[0]
    expected_cache = torch.zeros_like(cache.cpu())
    expected_cache[1, : rows - 1, 0] = rotate(expected_kv)[:-1]
    torch.testing.assert_close(cache.cpu(), expected_cache, atol=0, rtol=0)
    torch.testing.assert_close(qr.cpu(), expected_qr.cpu(), atol=0, rtol=0)
    expected_qi, expected_qs = torch_npu.npu_dynamic_quant(expected_qr)
    torch.testing.assert_close(qi.cpu(), expected_qi.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(qs.cpu(), expected_qs.cpu())
    torch.testing.assert_close(q.cpu(), rotate(matmul(qi, qs, attn.wq_b).view(rows, 8, 512)), atol=0, rtol=0)


@pytest.mark.parametrize("rows", [5, 6])
@torch.inference_mode()
def test_paged_window_inverse_rope(rows):
    # With zero logits every live key and the zero sink have equal weight.
    q = torch.zeros((rows, 8, 512), device="npu", dtype=torch.bfloat16)
    kv = torch.ones((2, 128, 1, 512), device="npu", dtype=q.dtype)
    pages = torch.tensor([[1, 0]], device="npu", dtype=torch.int32)
    length = torch.tensor([134], device="npu", dtype=torch.int32)
    cos = torch.zeros((rows, 64), device="npu")
    idx = torch.arange(64, dtype=torch.int32)
    table = torch.cat([4 * (idx ^ 1), (1 - 2 * (idx % 2)).float().view(torch.int32)]).npu()
    out, keys = torch.ops._C_ascend.paged_decode_attention(
        q, kv, torch.zeros(8, device="npu"), length, pages, None, None, 0, None, None, cos, torch.ones_like(cos), table
    )
    expected = torch.full_like(q, 128 / 129)
    expected[..., 449::2].neg_()
    assert keys is None
    torch.testing.assert_close(out, expected, rtol=0, atol=0.004)


@pytest.mark.parametrize("ratio", [1, 2])
@torch.inference_mode()
def test_decode_prefix_matches_visible_sparse_keys(ratio):
    q = torch.randn((6, 8, 512), device="npu", dtype=torch.bfloat16)
    kv = torch.randn((2, 128, 1, 512), device="npu", dtype=q.dtype)
    compressed = torch.randn((2, 128 // ratio, 1, 512), device="npu", dtype=q.dtype)
    pages = torch.tensor([[0, 1]], device="npu", dtype=torch.int32)
    length = torch.tensor([132], device="npu", dtype=torch.int32)
    cos = torch.ones((6, 64), device="npu")
    idx = torch.arange(64, dtype=torch.int32)
    table = torch.cat([4 * (idx ^ 1), (1 - 2 * (idx % 2)).float().view(torch.int32)]).npu()
    common = (q, kv, torch.zeros(8, device="npu"), length, pages, compressed, pages, ratio)
    trig = (cos, torch.zeros_like(cos), table)
    op = torch.ops._C_ascend.paged_decode_attention
    dense, _ = op(*common, None, None, *trig)
    lengths = torch.arange(127, 133, dtype=torch.int32, device="npu") // ratio
    indices = torch.arange(512, dtype=torch.int32, device="npu").expand(6, -1).contiguous()
    sparse, keys = op(*common, indices, lengths, *trig)
    reused, created = op(*common, indices, lengths, *trig, keys)
    assert keys is not None and created is None
    assert torch.equal(sparse, reused)
    assert torch.equal(dense, sparse)


@pytest.mark.parametrize("batch,width,ratio", [(2, 5, 0), (8, 6, 0), (8, 6, 1), (16, 6, 2)])
@torch.inference_mode()
def test_paged_decode_request_isolation(batch, width, ratio):
    """Compare a 100K batch with independent launches using different physical pages."""
    tokens = batch * width
    op = torch.ops._C_ascend.paged_decode_attention
    q = torch.randn((tokens, 8, 512), device="npu", dtype=torch.bfloat16)
    kv = torch.randn((32, 128, 1, 512), device="npu", dtype=q.dtype)
    compressed = torch.randn((32, 128 // ratio, 1, 512), device="npu", dtype=q.dtype) if ratio else None
    pages = torch.randint(0, 32, (batch, 832), device="npu", dtype=torch.int32)
    seq = torch.arange(102400, 102400 + batch, device="npu", dtype=torch.int32)
    cos = torch.randn((tokens, 64), device="npu")
    sin = torch.randn_like(cos)
    idx = torch.arange(64, dtype=torch.int32)
    table = torch.cat([4 * (idx ^ 1), (1 - 2 * (idx % 2)).float().view(torch.int32)]).npu()
    sink = torch.zeros(8, device="npu")
    ids = torch.randint(0, 102390 // max(1, ratio), (tokens, 512), device="npu", dtype=torch.int32)
    lengths = torch.randint(480, 513, (tokens,), device="npu", dtype=torch.int32)

    def run(first, stop):
        rows = slice(first * width, stop * width)
        blocks = pages[first:stop]
        return op(
            q[rows],
            kv,
            sink,
            seq[first:stop],
            blocks,
            compressed,
            blocks if ratio else None,
            ratio,
            ids[rows] if ratio else None,
            lengths[rows] if ratio else None,
            cos[rows],
            sin[rows],
            table,
        )[0]

    expected = torch.cat([run(i, i + 1) for i in range(batch)])
    torch.testing.assert_close(run(0, batch), expected, atol=0, rtol=0)


@pytest.fixture
def enable_ep8_nz():
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    torch.npu.config.allow_internal_format = True
    try:
        yield
    finally:
        torch.npu.config.allow_internal_format = previous


@pytest.mark.parametrize("rows,experts,topk", [(5, 16, 3), (6, 48, 6), (48, 48, 6), (80, 16, 3), (96, 48, 6)])
@torch.inference_mode()
def test_ep8_stable_routes(rows, experts, topk, enable_ep8_nz):
    """Check expert-major ranks, remote sentinels and large, skewed groups."""
    first = 3 * experts
    x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="npu")
    weight = torch_npu.npu_format_cast(torch.zeros(experts, 5120, 576, dtype=torch.int32, device="npu"), 29)
    scales = torch.zeros(experts, 4608, dtype=torch.int64, device="npu")
    bias = torch.ones(experts, 4608, dtype=torch.float32, device="npu")
    ids = torch.randint(0, 8 * experts, (rows, topk), dtype=torch.int32)
    ids[:, 0] = first + 1
    ids[:, 1] = first - 1
    for routes in (ids, ids % experts, ids % experts + first):
        _, _, index, tags = torch.ops._C_ascend.ep8_up(x, routes.npu(), weight, scales, bias, first)
        local = routes.flatten() - first
        selected = ((local >= 0) & (local < experts)).nonzero().flatten()
        order = selected[local[selected].argsort(stable=True)]
        expected = torch.full_like(local, -1)
        expected[order] = torch.arange(len(order), dtype=torch.int32)
        assert torch.equal(index.cpu(), expected)
        counts = torch.bincount(local[order], minlength=experts)
        expected_tags = torch.full_like(local, -1)
        expected_tags[: len(order)] = (local[order] << 8) | counts[local[order]].int()
        assert torch.equal(tags.cpu(), expected_tags)


@pytest.mark.parametrize("rows", [6, 12, 48, 96])
@torch.inference_mode()
def test_ep8_wave_matches_separate_projection(rows, enable_ep8_nz):
    """Cover both W2 waves, including partial and repeated eight-row expert tiles."""
    routes = rows * 6
    mid = torch.randint(-128, 128, (routes, 2304), device="npu", dtype=torch.int8)
    weight = torch_npu.npu_format_cast(torch.randint(-256, 256, (48, 2304, 640), device="npu", dtype=torch.int32), 29)
    scale = torch.full((48, 1, 5120), 1 / 256, dtype=torch.float32).view(torch.int32).long().npu()
    bias = torch.randn(48, 5120, device="npu")
    tags = torch.full((routes,), -1, dtype=torch.int32)
    idx = torch.full_like(tags, -1)
    for j in range(3):
        tags[j * rows : (j + 1) * rows] = (j << 8) | rows
        idx[j::6] = torch.arange(rows) + j * rows
    idx, tags = idx.npu(), tags.npu()
    scores = torch.rand(rows, 6, device="npu")
    sm = torch.rand(routes, device="npu")
    shared = torch.randn(rows, 5120, dtype=torch.bfloat16, device="npu")
    ops = torch.ops._C_ascend
    raw = ops.ep8_down(mid, tags, weight, scale)
    ref = ops.ep8_combine(raw, bias, sm, idx, tags, scores, shared)
    actual = ops.ep8_wave(mid, tags, weight, scale, bias, sm, idx, scores, shared)
    assert torch.isfinite(ref).all()
    assert torch.equal(actual, ref)
