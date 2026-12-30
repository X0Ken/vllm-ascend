// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "kernel_operator.h"

// Keep the activation and scratch offsets identical on the Cube and its two
// Vector peers. Balance the tail so both peers have at least one row.
struct DecodeTile {
  int stripe;
  int start;
  int rows;

  template <int Stripes, bool Mixed = true>
  __aicore__ static inline DecodeTile get(int count) {
    const int tiles = (count + 15) / 16;
    const int span = (count + tiles - 1) / tiles;
    int stripes = Stripes;
    if constexpr (Mixed) {
      if ASCEND_IS_AIV
        stripes *= 2;
    }
    int id = AscendC::GetBlockIdx();
    int start = id / stripes * span;
    return {id % stripes, start, count - start < span ? count - start : span};
  }
};
