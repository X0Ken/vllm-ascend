# SPDX-License-Identifier: Apache-2.0
"""Read only the requested SWA rows, respecting padding between KV pages."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["n"])
def _read_rows(cache, blocks, offsets, out, n, PAGE: tl.constexpr, ROW: tl.constexpr, WIDTH: tl.constexpr):
    cols = tl.arange(0, WIDTH)
    for i in range(tl.program_id(0), n, tl.num_programs(0)):
        page = tl.load(blocks + i).to(tl.int64)
        row = tl.load(offsets + i).to(tl.int64)
        data = tl.load(cache + page * PAGE + row * ROW + cols)
        tl.store(out + i * WIDTH + cols, data)


def read_swa_rows(cache, blocks, offsets):
    if cache.device.type != "npu" or cache.shape[-1] != 512 or cache.stride(-1) != 1:
        return cache[blocks, offsets]
    assert blocks.shape == offsets.shape and cache.ndim == 4 and cache.shape[2] == 1
    n = blocks.numel()
    out = cache.new_empty((*blocks.shape, 1, 512))
    if n:
        _read_rows[(min(n, 48),)](
            cache, blocks.contiguous(), offsets.contiguous(), out, n, cache.stride(0), cache.stride(1), 512
        )
    return out
