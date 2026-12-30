// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// The provider header supplies the EP8 Cube projection and BF16 epilogue.
#include "ep_wave.h"

extern "C" __global__ __aicore__ void wave20(GM_ADDR mid, GM_ADDR tags, GM_ADDR weight, GM_ADDR sc, GM_ADDR raw,
                                             GM_ADDR bias, GM_ADDR sm, GM_ADDR idx, GM_ADDR scores, GM_ADDR shared,
                                             GM_ADDR result, int rows) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  if ASCEND_IS_AIC {
    epdot::project_ep(mid, tags, weight, sc, raw, 8, rows * 6);
  } else {
    int lane = GetBlockIdx();
    if (rows > 6) {
      // All AIVs consume the first two stripes while the Cubes finish W2.
      // Each rendezvous must be reached even by lanes without an output.
      SyncAll<false>();
      for (int i = lane; i < rows * 2; i += 40) {
        epmerge::ep_sum<6, 6, 5, true>(raw, bias, sm, idx, tags, scores, result, shared, i / 2 * 5 + i % 2, true,
                                       rows * 6);
        PipeBarrier<PIPE_ALL>();
      }
      SyncAll<false>();
      for (int i = lane; i < rows * 3; i += 40) {
        epmerge::ep_sum<6, 6, 5, true>(raw, bias, sm, idx, tags, scores, result, shared, i / 3 * 5 + i % 3 + 2, true,
                                       rows * 6);
        PipeBarrier<PIPE_ALL>();
      }
      return;
    }
    // Eight 256-column tiles feed two of five 1024-column vector lanes per token.
    // All 40 vector cores participate in both rendezvous, including the ten idle lanes.
    bool early = lane % 5 < 2;
    SyncAll<false>();
    if (!early) {
      SyncAll<false>();
    }
    if (lane < 30) {
      epmerge::ep_sum<6, 6, 5, true>(raw, bias, sm, idx, tags, scores, result, shared, lane, true);
    }
    if (early) {
      PipeBarrier<PIPE_ALL>();
      SyncAll<false>();
    }
  }
}

extern "C" void launch_wave(void* stream, uint8_t** a, int rows) {
  wave20<<<20, nullptr, stream>>>(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], rows);
}
