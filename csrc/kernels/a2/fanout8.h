// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// One lane owns one 1024-element tile on all eight ranks. A rank cannot
// advance two generations until every peer has consumed the previous one.
namespace {
__aicore__ inline void exchange8(GM_ADDR table, int lane) {
  constexpr int D = 1024;
  auto addresses = gm<uint64_t>(table);
  int rank = addresses.GetValue(8);
  GM_ADDR local = reinterpret_cast<GM_ADDR>(addresses.GetValue(rank));
  auto count = gm<int>(local + 2 * 655360 + lane * 128);
  invalidate(count);
  int gen = count.GetValue(0) + 1;
  count.SetValue(0, gen);
  invalidate(count);
  int offset = (gen & 1) * 655360 + lane * 2048;
  auto tile = ub<B>(2048, D);
  auto signal = ub<int>(32768, 8);
  Duplicate(signal, gen, 8);
  fence<HardEvent::V_MTE3>();
  for (int i = 1; i <= 8; ++i) {
    GM_ADDR peer = reinterpret_cast<GM_ADDR>(addresses.GetValue((rank + i) & 7));
    GM_ADDR dst = peer + offset + rank * 65536;
    DataCopy(gm<B>(dst), tile, D);
    PipeBarrier<PIPE_MTE3>();
    DataCopy(gm<int>(dst + 61440 - lane * 1920), signal, 8);
  }
  PipeBarrier<PIPE_ALL>();
  auto received = ub<B>(40960, 8 * D);
  for (int i = 0; i < 8; ++i) {
    GM_ADDR src = local + offset + i * 65536;
    auto ready = gm<int>(src + 61440 - lane * 1920);
    if (!wait_for(ready, gen)) {
      trap();
    }
    DataCopy(received[((i & 1) * 4 + ((i & 2)) + (i >> 2)) * D], gm<B>(src), D);
  }
  fence<HardEvent::MTE2_V>();
  auto sums = ub<float>(65536, 8 * D);
  Cast(sums, received, RoundMode::CAST_NONE, 8 * D);
  vbar();
  // Match the deterministic HCCL BF16 tree. Input order is
  // [0,4,2,6,1,5,3,7] so each level operates on two contiguous halves.
  Add(sums, sums, sums[4 * D], 4 * D);
  vbar();
  Cast(received, sums, RoundMode::CAST_RINT, 4 * D);
  vbar();
  Cast(sums, received, RoundMode::CAST_NONE, 4 * D);
  vbar();
  Add(sums, sums, sums[2 * D], 2 * D);
  vbar();
  Cast(received, sums, RoundMode::CAST_RINT, 2 * D);
  vbar();
  Cast(sums, received, RoundMode::CAST_NONE, 2 * D);
  vbar();
  Add(sums, sums, sums[D], D);
  vbar();
  Cast(tile, sums, RoundMode::CAST_RINT, D);
  PipeBarrier<PIPE_ALL>();
}
}  // namespace
