import torch
from torch.library import Library

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# This file provides a template and registration utilities for writing "meta" implementations
# of custom operators in Python for the vllm_ascend project.
#
# We offer two ways to implement meta implementations for custom ops:
#   1. Python meta implementation (as shown in this file): Write a Python function that
#      takes the same arguments as your operator and returns empty tensors with the correct
#      shapes and dtypes. This is useful for rapid prototyping and for ops that are only
#      used in Python.
#   2. C++ meta implementation: You can also implement the meta function in C++ for better
#      performance or to match the C++ op logic more closely. See `torch_binding_meta.cpp`
#      for examples of C++ meta implementations and how to register them.
#
# Both approaches enable tracing, export, and shape inference in PyTorch and vLLM, which
# is essential for supporting `torch.compile` and aclgraph.

# How to add a new meta implementation in Python:
# -------------------------------------
# 1. Write a Python function that takes the same arguments as your operator, and returns
#    empty tensors (using torch.empty_like, torch.empty, etc.) with the correct shapes and dtypes.
#    Do NOT perform any real computation or allocate device memory.
#
# 2. Register your meta function using `register_meta_if_necessary`, providing:
#    - The namespace (usually "_C_ascend" for custom ops)
#    - The operator name (as registered in C++)
#    - The Python meta function
#    - (Optional) The overload name, if your op has overloads
#
# 3. The registration utility will check if a meta implementation already exists for your op,
#    and only register if necessary. This avoids duplicate registrations.
#
# 4. When developing new custom ops, always provide a meta implementation to enable tracing,
#    export, and shape inference in PyTorch and vLLM to enable the capture of `torch.compile`
#    and aclgraph.
#
# For more details, see: https://pytorch.org/docs/stable/notes/extending.html#meta-tensors

lib = Library("_C_ascend", "IMPL")


def register_meta_if_necessary(ns: str, op_name: str, fn, overload: str = ""):
    if overload != "":
        op_name = op_name + "." + overload
    schema_to_find = ns + "::" + op_name
    meta_impl_list = torch._C._dispatch_get_registrations_for_dispatch_key("Meta")
    if schema_to_find in meta_impl_list:
        return
    # The op may not be compiled into the extension for the current SoC
    # (e.g. direct kernels are excluded on ascend950); skip in that case.
    if not hasattr(getattr(torch.ops, ns), op_name.split(".")[0]):
        return
    lib.impl(op_name, fn, "Meta")


def bgmv_expand_meta(
    x: torch.Tensor, weight: torch.Tensor, indices: torch.Tensor, y: torch.Tensor, slice_offset: int, slice_size: int
):
    y_out = torch.empty_like(y)
    return y_out


def sgmv_expand_meta(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_indices: torch.Tensor,
    seq_len: torch.Tensor,
    y: torch.Tensor,
    slice_offset: int,
    slice_size: int,
):
    y_out = torch.empty_like(y)
    return y_out


if get_current_hardware_profile().supports(HardwareCapability.BGMV_SGMV_META_REGISTRATION):
    register_meta_if_necessary("_C_ascend", "bgmv_expand", bgmv_expand_meta)
    register_meta_if_necessary("_C_ascend", "sgmv_expand", sgmv_expand_meta)


def shared_expert_up_meta(input, packed):
    return input.new_empty((input.shape[0], 576), dtype=torch.int32)


def shared_expert_down_meta(act, packed, ws, xs):
    return act.new_empty((act.shape[0], 5120), dtype=torch.bfloat16)


def dsv41_qkv_norm_meta(ab, q_gamma, k_gamma, c, s, lut, cache, xy):
    rows = ab.shape[0]
    return (
        ab.new_empty((rows, 1280)),
        ab.new_empty((rows, 1280), dtype=torch.int8),
        ab.new_empty((rows,), dtype=torch.float32),
    )


def dsv41_query_rope_meta(qi, qs, weights, scales, c, s, lut):
    return qi.new_empty((qi.shape[0], 8, 512), dtype=torch.bfloat16)


register_meta_if_necessary("_C_ascend", "shared_expert_up", shared_expert_up_meta)
register_meta_if_necessary("_C_ascend", "shared_expert_down", shared_expert_down_meta)
register_meta_if_necessary("_C_ascend", "dsv41_qkv_norm", dsv41_qkv_norm_meta)
register_meta_if_necessary("_C_ascend", "dsv41_query_rope", dsv41_query_rope_meta)


def ep8_up_meta(x, ids, w, sc, bias, first):
    routes = ids.numel()
    return (
        x.new_empty((routes, 2304), dtype=torch.int8),
        x.new_empty((routes,), dtype=torch.float32),
        ids.new_empty((routes,)),
        ids.new_empty((routes,)),
    )


def ep8_down_meta(mid, tags, w, sc):
    return mid.new_empty((2 * mid.shape[0], 5120), dtype=torch.float16)


def ep8_combine_meta(raw, bias, scales, idx, tags, weights, shared):
    return torch.empty_like(shared)


def bf16_decode_projection_meta(input, packed, down):
    return input.new_empty((input.shape[0], 5120 if down else 1024))


register_meta_if_necessary("_C_ascend", "bf16_decode_projection", bf16_decode_projection_meta)


def paged_decode_attention_meta(
    q, kv, sink, seq, pages, cmp, cmp_pages, ratio, indices, lengths, cos=None, sin=None, lut=None, previous=None
):
    keys = q.new_empty((q.shape[0], 512, 512)) if indices is not None and previous is None else None
    return torch.empty_like(q), keys


register_meta_if_necessary("_C_ascend", "paged_decode_attention", paged_decode_attention_meta)


def ep8_wave_meta(mid, tags, w, sc, bias, sm, idx, scores, shared):
    return torch.empty_like(shared)


def mhc_project_meta(input, packed, weight_scale, window=None):
    outputs = [torch.empty_like(input[i]) for i in (1, 0, 3, 4, 2)]
    x = input[0]
    if weight_scale is None:
        if window is not None:
            outputs[1] = x.new_empty((x.shape[0], 5120))
        outputs.append(x.new_empty((x.shape[0], packed.shape[0] * 32), dtype=torch.float32))
    else:
        outputs.extend(
            (
                torch.empty_like(x, dtype=torch.int8),
                x.new_empty((x.shape[0],), dtype=torch.float32),
                x.new_empty((x.shape[0], 1792)),
            )
        )
    return outputs


register_meta_if_necessary("_C_ascend", "ep8_up", ep8_up_meta)
register_meta_if_necessary("_C_ascend", "ep8_down", ep8_down_meta)
register_meta_if_necessary("_C_ascend", "ep8_combine", ep8_combine_meta)
register_meta_if_necessary("_C_ascend", "ep8_wave", ep8_wave_meta)
register_meta_if_necessary("_C_ascend", "mhc_project", mhc_project_meta)
