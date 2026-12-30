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
// TP8 DSv4.1 Q_B (1280 -> 8 x 512) followed by BF16 interleaved RoPE.
// Each Cube publishes a single stripe to its two vector peers.
#include "decode_tile.h"
#include "kernel_operator.h"
using namespace AscendC;
namespace {
using B = bfloat16_t;
constexpr int K = 1280, N = 4096, P = 8, D = 128;
template <typename T>
__aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
  GlobalTensor<T> z;
  z.SetGlobalBuffer((__gm__ T*)p);
  return z;
}
template <typename T>
__aicore__ inline LocalTensor<T> ub(int addr, int count) {
  return LocalTensor<T>(TPosition::VECCALC, addr, count);
}
template <HardEvent E>
__aicore__ inline void sync1() {
  SetFlag<E>(EVENT_ID0);
  WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vb() { PipeBarrier<PIPE_V>(); }

template <int W, int Chunk>
__aicore__ inline void cube(GM_ADDR x, GM_ADDR w, GM_ADDR raw, int col, int t) {
  static_assert(K % Chunk == 0 && Chunk % D == 0 && 2 * W * D <= 65536 && K * (W + 16) <= 524288);
  auto l1a = LocalTensor<int8_t>(TPosition::A1, 0, 16 * K);
  auto l1b = LocalTensor<int8_t>(TPosition::B1, 32768, K * W);
  auto a = LocalTensor<int8_t>(TPosition::A2, 0, 2 * 16 * D);
  auto b = LocalTensor<int8_t>(TPosition::B2, 0, 2 * W * D);
  auto c = LocalTensor<int32_t>(TPosition::CO1, 0, 16 * W);
  Nd2NzParams cp{1, static_cast<uint16_t>(t), K, 0, K, 16, 1, 0};
  DataCopy(l1a, gm<int8_t>(x), cp);
  auto wt = gm<int8_t>(w)[col * K];
  wt.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  constexpr int parts = K / Chunk;
  for (int j = 0; j < parts; j++) {
    DataCopy(l1b[j * W * Chunk], wt[j * W * Chunk], W * Chunk);
    SetFlag<HardEvent::MTE2_MTE1>(j);
  }
  LoadData2DParams la{}, lb{};
  la.repeatTimes = D / 32;
  la.srcStride = 1;
  lb.repeatTimes = D * W / 512;
  lb.srcStride = 1;
  for (int k = 0; k < K; k += D) {
    int slot = (k / D) & 1;
    if (k % Chunk == 0) WaitFlag<HardEvent::MTE2_MTE1>(k / Chunk);
    if (k >= 2 * D) WaitFlag<HardEvent::M_MTE1>(slot);
    LoadData(a[slot * 16 * D], l1a[k * 16], la);
    LoadData(b[slot * W * D], l1b[k * W], lb);
    SetFlag<HardEvent::MTE1_M>(slot);
    WaitFlag<HardEvent::MTE1_M>(slot);
    MmadParams mm{};
    mm.m = t;
    mm.n = W;
    mm.k = D;
    mm.cmatrixInitVal = k == 0;
    Mmad(c, a[slot * 16 * D], b[slot * W * D], mm);
    if constexpr (W < 160) PipeBarrier<PIPE_M>();
    if (k + 2 * D < K) SetFlag<HardEvent::M_MTE1>(slot);
  }
  sync1<HardEvent::M_FIX>();
  FixpipeParamsV220 fp{};
  fp.nSize = W;
  fp.mSize = t;
  fp.srcStride = 16;
  fp.dstStride = N;
  fp.quantPre = QuantMode_t::NoQuant;
  Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(gm<int32_t>(raw)[col], c, fp);
  CrossCoreSetFlag<2, PIPE_FIX>(8);
}

template <int W, bool Tail>
__aicore__ inline void vector(GM_ADDR raw, GM_ADDR ws, GM_ADDR xs, GM_ADDR cos, GM_ADDR sin, GM_ADDR lut, GM_ADDR dst,
                              int col, int t, int sub, int cs, int ss) {
  constexpr int L = P * W;
  const int halfRows = (t + 1) / 2;
  const int r0 = sub * halfRows;
  const uint16_t rows = static_cast<uint16_t>(sub ? t - halfRows : halfRows);
  auto wb = ub<B>(0, W);
  auto xr = ub<int32_t>(4096, L);
  auto yf = ub<float>(12288, L);
  auto sc = ub<float>(20480, L);
  auto sf = ub<float>(28672, 256);
  auto yb = ub<B>(32768, L);
  auto c = ub<float>(40960, P * 64), s = ub<float>(43008, P * 64);
  auto pair = ub<uint32_t>(45056, 64);
  auto sign = ub<float>(46080, 64);
  auto x = ub<float>(49152, P * 64), other = ub<float>(51200, P * 64);
  DataCopy(wb, gm<B>(ws)[col], W);
  DataCopyPad(sf, gm<float>(xs)[r0], DataCopyExtParams{1, static_cast<uint32_t>(4 * rows), 0, 0, 0},
              DataCopyPadExtParams<float>{true, 0, static_cast<uint8_t>(8 - rows), 0.f});
  if constexpr (Tail) {
    DataCopy(pair, gm<uint32_t>(lut), 64);
    DataCopy(sign, gm<float>(lut)[64], 64);
    for (int j = 0; j < rows; j++) {
      DataCopy(c[j * 64], gm<float>(cos)[cs * (j + r0)], 64);
      DataCopy(s[j * 64], gm<float>(sin)[ss * (j + r0)], 64);
    }
  }
  sync1<HardEvent::MTE2_V>();
  Brcb(sf[64], sf, 1, {1, 8});
  for (int j = 0; j < rows; j++) {
    Cast(sc[j * W], wb, RoundMode::CAST_NONE, W);
    if constexpr (Tail) Mul(s[j * 64], s[j * 64], sign, 64);
  }
  vb();
  CrossCoreWaitFlag(8);
  DataCopy(xr, gm<int32_t>(raw)[r0 * N + col], DataCopyParams{rows, W / 8, (N - W) / 8, 0});
  for (int j = 0; j < rows; j++)
    Mul(sc[j * W], sc[j * W], sf[64 + 8 * j], 64, W / 64, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
  sync1<HardEvent::MTE2_V>();
  Cast(yf, xr, RoundMode::CAST_NONE, rows * W);
  vb();
  Mul(yf, yf, sc, rows * W);
  vb();
  Cast(yb, yf, RoundMode::CAST_RINT, rows * W);
  vb();
  if constexpr (Tail) {
    for (int j = 0; j < rows; j++) Cast(x[j * 64], yb[j * W + W - 64], RoundMode::CAST_NONE, 64);
    vb();
    for (int j = 0; j < rows; j++) Gather(other[j * 64], x[j * 64], pair, static_cast<uint32_t>(0), 64);
    vb();
    Mul(other, other, s, rows * 64);
    Mul(x, x, c, rows * 64);
    vb();
    Add(x, x, other, rows * 64);
    vb();
    for (int j = 0; j < rows; j++) Cast(yb[j * W + W - 64], x[j * 64], RoundMode::CAST_RINT, 64);
  }
  sync1<HardEvent::V_MTE3>();
  DataCopy(gm<B>(dst)[r0 * N + col], yb, DataCopyParams{rows, W / 16, 0, (N - W) / 16});
}
}  // namespace
extern "C" __global__ __aicore__ void dsv41_query_rope(GM_ADDR x, GM_ADDR w, GM_ADDR ws, GM_ADDR xs, GM_ADDR c,
                                                       GM_ADDR s, GM_ADDR lut, GM_ADDR raw, GM_ADDR y, int t, int cs,
                                                       int ss) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  const auto tile = DecodeTile::get<16>(t);
  const int id = tile.stripe, start = tile.start;
  t = tile.rows;
  x += start * K;
  xs += start * sizeof(float);
  c += start * cs * sizeof(float);
  s += start * ss * sizeof(float);
  raw += start * N * sizeof(int32_t);
  y += start * N * sizeof(B);
  if ASCEND_IS_AIC {
    cube<256, 640>(x, w, raw, id * 256, t);
  } else {
    // Each pair of stripes spans one head. Only the second contains RoPE lanes.
    int core = id / 2, sub = id % 2;
    if (core % 2 == 1)
      vector<256, true>(raw, ws, xs, c, s, lut, y, core * 256, t, sub, cs, ss);
    else
      vector<256, false>(raw, ws, xs, c, s, lut, y, core * 256, t, sub, cs, ss);
  }
}

extern "C" void launch_dsv41_query_rope(void* stream, int t, int cs, int ss, uint8_t** a) {
  dsv41_query_rope<<<16 * ((t + 15) / 16), nullptr, stream>>>(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], t,
                                                              cs, ss);
}
