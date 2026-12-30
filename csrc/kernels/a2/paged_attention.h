/*
MIT + No Capture License (MITNC-1.1)
SPDX-License-Identifier: LicenseRef-MITNC-1.1
Source-Available License (Not OSI Open Source)

Copyright (c) 2026 chiro2001

Subject to the exclusions and conditions below (including Section 2(e)),
permission is hereby granted, free of charge, to any person or entity
other than an Excluded Party obtaining a copy of this software, source
code, research, prose, documentation, benchmarks, datasets, weights,
configurations, and associated files (the "Work"), to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell the Work.

1. NOTICE, CMI, AND FLOW-DOWN. Every copy or substantial portion of the
Work must keep the above copyright notice, this entire license (including
Sections 1 and 2), the SPDX identifier, and any attribution or
rights-management identifier the author links to this license. Where
protected as copyright management information (17 U.S.C. § 1202(c)) or
electronic rights-management information, none of it may be removed or
altered in copying, scraping, ingestion, or distribution. "Covered
Artifact" means the Work, any substantial portion or direct modification
of it, and any dataset, synthetic training corpus, benchmark, or
fine-tuned weights incorporating or derived from it (not independent
third-party material or unrelated end-user apps in ordinary commerce).
Redistributed or sublicensed Covered Artifacts remain subject to this
license. Grants under this license to Excluded Parties are void.

2. NO CAPTURE EXCLUSION AND RESERVATION OF RIGHTS. This Section limits the
grant. All text and data mining rights are expressly reserved (including
EU Directive 2019/790 Art. 4(3) and equivalent laws worldwide) and
licensed only to non-Excluded parties, except as non-waivable law
requires. No copyright, patent, database, or other right is granted to an
Excluded Party, absent written terms with the copyright holder.
(a) Excluded Party. Any public or private entity whose Controlled Group
trains, post-trains, or commissions a general-purpose or foundation AI
model on publicly available third-party works (directly or via base models
or synthetic data) and, for that model, its family, or successors:
(i) Asymmetric Research Restriction: offers a public model that blocks or
materially degrades lawful scientific, software, defensive security, or
AI/ML research (including pretraining, architecture, tokenizer, optimizer,
or scaling) by policy, classifier, or capability cap, while keeping an
internal or privileged model free of that restriction or cap; or
(ii) Asymmetric VIP Gating: externally offers or deploys a general-purpose
frontier model or capability tier to an invitation-only, discretionarily
vetted, government-selected, or exclusive partner group, but withholds
substantially equivalent capabilities from the public on practically
obtainable, non-discriminatory published terms ("Public Terms").
"Controlled Group" means the entity, its predecessors, assignors,
successors and assigns, any entity controlling, controlled by, or under
common control with it (by majority voting ownership or power to direct
management or policies), and any coordinating joint venture or funded
proxy. Excluded Parties also include (A) officers, directors, employees,
contractors, and agents, solely while acting for such a Controlled Group;
and (B) any third-party cloud distributor, marketplace, or hosting
intermediary, solely while and to the extent it hosts, fine-tunes,
evaluates, operates, or commercially distributes a model or service whose
restriction or gating triggers Section 2(a)(i) or 2(a)(ii) for an Excluded
Party, or supplies it training or evaluation data (never its unrelated
products, open-source teams, or non-Excluded customer workloads).
(b) Safe Harbors. Conduct as to a model does not trigger Section 2(a) if
the Controlled Group (i) publicly releases unrestricted weights of the
uncapped or gated model (or a substantially equivalent one) for public use
and research. Nor is an entity excluded solely for: (ii) narrow safeguards
strictly against unlawful acts, CSAM, non-consensual intimate imagery,
CBRN weapons, or unauthorized active cyberattacks or malware, never as a
pretext for Section 2(a) conduct; (iii) mandatory sanctions, export
controls, or binding law; (iv) one non-commercial pre-release testing,
red-teaming, or rollout window of up to 90 consecutive days from earliest
external access across a model family, not reset by renaming or
relaunching, after which the model goes generally available, open-weight,
or is permanently withdrawn; (v) for Section 2(a)(ii) only, strictly
internal models, non-commercial academic peer-review checkpoints up to 180
days before publication, bespoke single-client vertical models trained
predominantly on that client's proprietary data, or narrow single-domain
defensive cyber or bio vetting programs, while the Controlled Group's
general-purpose frontier models stay available on Public Terms; or (vi)
Public Terms pricing, usage quotas, or objective capacity waitlists.
(c) Excluded Uses. All reservable rights are reserved against any Excluded
Party, and any crawler, pipeline, harness, model, or service run by or for
one, to access, copy, scrape, ingest, train, post-train, reinforce,
distill, evaluate, benchmark, generate synthetic data from, modify,
distribute, or use any Covered Artifact for any purpose ("Excluded Uses").
(d) No Pass-Through; Independent Users; Good Faith. No licensee or data
intermediary may sublicense, transfer, sell, curate, or knowingly supply a
Covered Artifact for use by an Excluded Party; mere public hosting is not
a breach. Notwithstanding any other provision of this license, an
independent non-Excluded licensee may send any Covered Artifact to any
third-party AI service for its own non-Excluded purposes, and that service
may only perform ephemeral session-scoped inference, transient prompt
caching, and legally required security and abuse logging strictly for that
licensee (transient tokenized caches need not retain notices). No right is
granted to that service, including via its terms of service, to retain it
beyond that scope or for any other Excluded Use. Non-Excluded licensees
are not in breach for good-faith dealings with a party not publicly
announced as an Excluded Party, absent actual knowledge or written notice.
(e) Status Flip, Exit Ramp, Termination, Severability. On becoming an
Excluded Party, an entity's rights end immediately and prospectively: no
rights in later versions and no new or continuing Excluded Use on any
copy, though its earlier compliant artifacts do not retroactively
infringe. It and every member of its Controlled Group, including
later-formed ones, stay excluded (within any Section 2(a)(A)-(B) limit)
until 30 consecutive days of publicly verifiable cure of all triggering
conduct (e.g., satisfying Section 2(b)(i)); a Section 2(a)(B) intermediary
is cured 30 consecutive days after ceasing the covered activity, or when
its principal completes its cure; prospective rights then resume
automatically, without excusing prior infringement or overriding an
uncured breach termination. Any breach of Section 1 or 2 ends the
breaching party's rights; a non-Excluded licensee curing an unintentional
breach within 30 days of written notice is reinstated. Compliant
downstream recipients are unaffected. If any term is unenforceable, the
rest survives and no right passes to any Excluded Party, as far as lawful.

3. DISCLAIMER. THE WORK IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE WORK OR THE USE
OR OTHER DEALINGS IN THE WORK.

Adapted from https://github.com/chiro2001/dsv41-910-latency
Revision c5d9d80a5d160e7ec4d0c06124ad5917c34aa3b1
*/
#pragma once
// Dense prefix of the local sliding window and optional compressed cache. BS1, T5/T6,
// eight heads per TP rank. All vector/Cube handoffs stay in a single pair.
#include "kernel_operator.h"
#include "lib/activation/softmax.h"
using namespace AscendC;
namespace {
using B = bfloat16_t;
constexpr int H = 512, M = 16, Heads = 8;
constexpr int MaxRows = AttentionRows;
constexpr IsResetLoad3dConfig config{true, true};
constexpr SoftmaxConfig cfg{false, 0, 0, SoftmaxMode::SOFTMAX_OUTPUT_WITHOUT_BRC};
template <class T>
__aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
  GlobalTensor<T> g;
  g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
  return g;
}
template <class T>
__aicore__ inline LocalTensor<T> ub(int off, int n) {
  return LocalTensor<T>(TPosition::VECCALC, off, n);
}
template <HardEvent E>
__aicore__ inline void fence(int i = 0) {
  SetFlag<E>(i);
  WaitFlag<E>(i);
}
__aicore__ inline void vb() { PipeBarrier<PIPE_V>(); }
__aicore__ inline int len(int end, int r, int part) {
  if (r < 0) return end < 133 ? end : 133;
  return part ? end / r : (end < 128 ? end : 128);
}
__aicore__ inline int width(int n) { return (n + 31) & ~31; }
__aicore__ inline void read(const LocalTensor<B>& to, const GlobalTensor<B>& from, int rows, int chans, int stride) {
  Nd2NzParams cp{1, (uint16_t)rows, (uint16_t)chans, 0, (uint16_t)chans, (uint16_t)stride, 1, 0};
  DataCopy(to, from, cp);
}
__aicore__ inline void tx(const LocalTensor<B>& to, const LocalTensor<B>& from, int rows, int cols) {
  LoadData3DParamsV2<B> a{};
  a.l1H = rows / 16;
  a.l1W = 16;
  a.mExtension = rows;
  a.kExtension = cols;
  a.strideW = 1;
  a.strideH = 1;
  a.filterW = 1;
  a.filterH = 1;
  a.dilationFilterW = 1;
  a.dilationFilterH = 1;
  a.channelSize = cols;
  a.enTranspose = 1;
  LoadData<B, config>(to, from, a);
}
__aicore__ inline void ld(const LocalTensor<B>& to, const LocalTensor<B>& from, int count) {
  LoadData2DParams a{};
  a.repeatTimes = count / 256;
  a.srcStride = 1;
  LoadData(to, from, a);
}
__aicore__ inline void mm(const LocalTensor<float>& c, const LocalTensor<B>& a, const LocalTensor<B>& b, int n, int k,
                          bool init) {
  MmadParams m{};
  m.m = M;
  m.n = n;
  m.k = k;
  m.cmatrixInitVal = init;
  Mmad(c, a, b, m);
}
__aicore__ inline void store(const GlobalTensor<float>& y, const LocalTensor<float>& c, int n) {
  FixpipeParamsV220 f{};
  f.nSize = n;
  f.mSize = Heads;
  f.srcStride = M;
  f.dstStride = n;
  f.quantPre = QuantMode_t::NoQuant;
  Fixpipe<float, float, CFG_ROW_MAJOR>(y, c, f);
}
// Consecutive logical KV rows need not occupy consecutive physical pages.
// Convert each fragment into its final row offset in the common NZ tile.
template <int Page, bool Draft = false>
__aicore__ inline void read_pages(const LocalTensor<B>& dst, GM_ADDR cache, GM_ADDR table, int first, int n,
                                  int physicalPages, int pageStride) {
  int copied = 0;
  while (copied < n) {
    int row = first + copied, offset = row % Page;
    int page = gm<int32_t>(table).GetValue(row / Page);
    int count = Page - offset;
    if (count > n - copied) count = n - copied;
    // A null/padded row may appear during graph warmup. Never read
    // outside the physical allocation, including for invalid padding.
    if (page < 0 || page >= physicalPages) page = 0;
    int64_t src = int64_t(page) * pageStride + offset * H;
    if constexpr (Draft) {
      // CANN reads the draft's explicit sparse indices in pairs.
      // Only a pair split across an odd boundary can be reversed
      // in physical memory. Match the order before both QK and PV.
      int boundary = copied + count;
      if ((boundary & 1) && boundary + 1 < n) {
        int next = gm<int32_t>(table).GetValue(row / Page + 1);
        if (next < 0 || next >= physicalPages) next = 0;
        int64_t a = src + (count - 1) * H, b = int64_t(next) * pageStride;
        constexpr int64_t MaxDelta = H + (2147483647LL - 1) / sizeof(B);
        if (a > b && a - b <= MaxDelta) {
          if (count > 1) read(dst[copied * 16], gm<B>(cache)[src], count - 1, H, width(n));
          read(dst[(boundary - 1) * 16], gm<B>(cache)[b], 1, H, width(n));
          read(dst[boundary * 16], gm<B>(cache)[a], 1, H, width(n));
          copied = boundary + 1;
          continue;
        }
      }
    }
    read(dst[copied * 16], gm<B>(cache)[src], count, H, width(n));
    copied += count;
  }
}
template <int Parts, int Page = 0>
__aicore__ inline void cube(GM_ADDR query, GM_ADDR swa, GM_ADDR cmp, GM_ADDR score, GM_ADDR prob, GM_ADDR pv, int end,
                            int r, int t, GM_ADDR table = nullptr, int pages = 0, int stride = 0) {
  constexpr int D = 64;
  auto q = LocalTensor<B>(TPosition::A1, 0, M * H);
  auto p = LocalTensor<B>(TPosition::A1, 16384, M * MaxRows * 2);
  auto kv = LocalTensor<B>(TPosition::B1, 32768, 2 * MaxRows * H);
  auto a = LocalTensor<B>(TPosition::A2, 0, M * (H + 2 * MaxRows));
  auto b = LocalTensor<B>(TPosition::B2, 0, 2 * D * MaxRows);
  auto c = LocalTensor<float>(TPosition::CO1, 0, 2 * M * (MaxRows + H));
  read(q, gm<B>(query)[t * Heads * H], Heads, H, M);
  SetFlag<HardEvent::MTE2_MTE1>(2);
  int rows = len(end, r, 0);
  if constexpr (Page > 0) {
    if (r == -1)
      read_pages<Page, true>(kv, swa, table, end - rows, rows, pages, stride);
    else
      read_pages<Page>(kv, swa, table, end - rows, rows, pages, stride);
  } else
    read(kv, gm<B>(swa)[(end - rows) * H], rows, H, width(rows));
  SetFlag<HardEvent::MTE2_MTE1>(0);
  if constexpr (Parts == 2) {
    read(kv[MaxRows * H], gm<B>(cmp), end / r, H, width(end / r));
    SetFlag<HardEvent::MTE2_MTE1>(1);
  }
  WaitFlag<HardEvent::MTE2_MTE1>(2);
  ld(a, q, M * H);
#pragma unroll
  for (int i = 0; i < Parts; i++) {
    int n = width(len(end, r, i));
    auto v = kv[i * MaxRows * H];
    WaitFlag<HardEvent::MTE2_MTE1>(i);
#pragma unroll
    for (int k = 0; k < H; k += D) {
      int j = (k / D) % 2;
      if (i || k >= D * 2) WaitFlag<HardEvent::M_MTE1>(j);
      ld(b[j * D * MaxRows], v[n * k], n * D);
      fence<HardEvent::MTE1_M>(j);
      mm(c[i * MaxRows * M], a[k * M], b[j * D * MaxRows], n, D, k == 0);
      PipeBarrier<PIPE_M>();
      SetFlag<HardEvent::M_MTE1>(j);
    }
    fence<HardEvent::M_FIX>(i);
    store(gm<float>(score)[(t * 2 + i) * MaxRows * Heads], c[i * MaxRows * M], n);
    CrossCoreSetFlag<2, PIPE_FIX>(1 + i);
  }
#pragma unroll
  for (int i = 0; i < Parts; i++) {
    int n = width(len(end, r, i));
    auto v = kv[i * MaxRows * H];
    auto dest = c[2 * M * MaxRows + i * M * H];
    CrossCoreWaitFlag(3 + i);
    read(p[i * M * MaxRows], gm<B>(prob)[(t * 2 + i) * MaxRows * Heads], Heads, n, M);
    fence<HardEvent::MTE2_MTE1>();
    auto pa = a[M * (H + i * MaxRows)];
    ld(pa, p[i * M * MaxRows], M * n);
#pragma unroll
    for (int k = 0; k < H; k += D) {
      int j = (k / D) % 2;
      WaitFlag<HardEvent::M_MTE1>(j);
      tx(b[j * D * MaxRows], v[n * k], n, D);
      fence<HardEvent::MTE1_M>(j);
      mm(dest[k * M], pa, b[j * D * MaxRows], D, len(end, r, i), true);
      if (i + 1 < Parts || k + 2 * D < H) SetFlag<HardEvent::M_MTE1>(j);
    }
    fence<HardEvent::M_FIX>(i);
    store(gm<float>(pv)[(t * 2 + i) * H * Heads], dest, H);
    CrossCoreSetFlag<2, PIPE_FIX>(5 + i);
  }
}
template <int Rotate, int Parts>
__aicore__ inline void vector(GM_ADDR sink, GM_ADDR score, GM_ADDR prob, GM_ADDR pv, GM_ADDR out, int end, int r, int t,
                              int lane, GM_ADDR c, GM_ADDR neg, GM_ADDR lut, int selected = -1, int cs = 64,
                              int ss = 64) {
  constexpr int R = Heads / 2;
  TPipe pipe;
  auto sums = ub<float>(0, 64);
  auto high = ub<float>(256, 64);
  auto corr = ub<float>(512, 64);
  auto s = ub<float>(768, 8);
  auto weights = ub<float>(1024, 128);
  auto x = ub<float>(2048, MaxRows * R * 2);
  auto bp = ub<B>(18432, MaxRows * R * 2);
  auto ab = ub<float>(26624, 2 * H * R);
  auto f = ub<B>(43008, H * R);
  auto tmp = ub<uint8_t>(49152, 65536);
  auto co = ub<float>(122880, 64);
  auto sn = ub<float>(123136, 64);
  auto pr = ub<uint32_t>(123392, 64);
  auto sign = ub<float>(123648, 64);
  auto front = ub<float>(123904, 64 * R), back = ub<float>(124928, 64 * R);
  if constexpr (Rotate) {
    DataCopy(co, gm<float>(c)[cs * t], 64);
    DataCopy(sn, gm<float>(neg)[ss * t], 64);
    DataCopy(pr, gm<uint32_t>(lut), 64);
    DataCopy(sign, gm<float>(lut)[64], 64);
  }
  if constexpr (Rotate == 2) {
    DataCopyPad(high, gm<float>(sink)[lane * R], DataCopyExtParams{1, R * 4, 0, 0, 0},
                DataCopyPadExtParams<float>{true, 0, 4, 0});
  } else {
    DataCopy(s, gm<float>(sink), 8);
    Duplicate(high, 0.f, 16);
  }
  Duplicate(sums, 1.f, 16);
  fence<HardEvent::MTE2_V>();
  vb();
  if constexpr (Rotate != 2) {
    if (lane == 0)
      DataCopy(high, s, 8);
    else {
      fence<HardEvent::V_S>();
      for (int k = 0; k < R; k++) high.SetValue(k, s.GetValue(k + R));
      fence<HardEvent::S_V>();
    }
  }
  if constexpr (Rotate) Mul(sn, sn, sign, 64);
  vb();
#pragma unroll
  for (int i = 0; i < Parts; i++) {
    int actual = i && selected >= 0 ? selected : len(end, r, i);
    int n = width(actual);
    int base = (t * 2 + i) * MaxRows * Heads + lane * R * n;
    auto z = x[i * R * MaxRows];
    CrossCoreWaitFlag(1 + i);
    DataCopy(z, gm<float>(score)[base], R * n);
    fence<HardEvent::MTE2_V>();
    Muls(z, z, 0.04419417382415922f, R * n);
    vb();
    // Main SWA uses the union of the six windows for both QK and PV.
    // Retain the masked leading columns to preserve FP32 reduction order.
    if constexpr (Parts == 1) {
      if (r == -2) {
        const int right = actual - 5 + t % 6;
        const int left = right > 128 ? right - 128 : 0;
        fence<HardEvent::V_S>();
        for (int j = 0; j < R; j++) {
          for (int k = 0; k < left; k++) z.SetValue(j * n + k, -3.4e38f);
          for (int k = right; k < actual; k++) z.SetValue(j * n + k, -3.4e38f);
        }
        fence<HardEvent::S_V>();
      }
    }
    SoftMaxShapeInfo sh{R, (uint32_t)n, R, (uint32_t)actual};
    auto tile = SoftMaxFlashV2TilingFunc(sh, 4, 4, tmp.GetSize(), true, false);
    SoftmaxFlashV2<float, true, true, false, false, cfg>(z, sums[(i + 1) * 16], high[(i + 1) * 16], z, corr[i * 16],
                                                         sums[i * 16], high[i * 16], tmp, tile, sh);
    vb();
    auto dst = bp[i * R * MaxRows];
    Cast(dst, z, RoundMode::CAST_ROUND, R * n);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(prob)[base], dst, R * n);
    CrossCoreSetFlag<2, PIPE_MTE3>(3 + i);
  }
  if constexpr (Parts == 2) Brcb(weights, corr[16], 1, {1, 8});
  Brcb(weights[64], sums[16 * Parts], 1, {1, 8});
  CrossCoreWaitFlag(5);
  DataCopy(ab, gm<float>(pv)[(t * 2 * Heads + lane * R) * H], R * H);
  fence<HardEvent::MTE2_V>();
  const BinaryRepeatParams bc{1, 1, 0, 8, 8, 0};
  if constexpr (Parts == 2) {
#pragma unroll
    for (int j = 0; j < R; j++) Mul(ab[j * H], ab[j * H], weights[8 * j], 64, H / 64, bc);
    CrossCoreWaitFlag(6);
    DataCopy(ab[R * H], gm<float>(pv)[((t * 2 + 1) * Heads + lane * R) * H], R * H);
    fence<HardEvent::MTE2_V>();
    vb();
    Add(ab, ab, ab[R * H], R * H);
    vb();
  }
#pragma unroll
  for (int j = 0; j < R; j++) Div(ab[j * H], ab[j * H], weights[64 + 8 * j], 64, H / 64, bc);
  vb();
  Cast(f, ab, RoundMode::CAST_RINT, R * H);
  if constexpr (Rotate) {
    // The BF16 boundary before inverse RoPE is observable by Wo_A.
    vb();
    Cast(front, f[448], RoundMode::CAST_NONE, 64, R, UnaryRepeatParams{1, 1, 8, 32});
    vb();
#pragma unroll
    for (int j = 0; j < R; j++) Gather(back[j * 64], front[j * 64], pr, static_cast<uint32_t>(0), 64);
    vb();
    const BinaryRepeatParams br{1, 1, 1, 8, 8, 0};
    Mul(front, front, co, 64, R, br);
    Mul(back, back, sn, 64, R, br);
    vb();
    Add(front, front, back, 64 * R);
    vb();
    Cast(f[448], front, RoundMode::CAST_RINT, 64, R, UnaryRepeatParams{1, 1, 32, 8});
  }
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<B>(out)[(t * Heads + lane * R) * H], f, R * H);
}
}  // namespace
