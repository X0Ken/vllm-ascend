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
#include "kernel_operator.h"
using namespace AscendC;
namespace {
using B = bfloat16_t;
template <class T>
__aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
  GlobalTensor<T> x;
  x.SetGlobalBuffer((__gm__ T*)p);
  return x;
}
template <class T>
__aicore__ inline LocalTensor<T> ub(int addr, int count) {
  return LocalTensor<T>(TPosition::VECCALC, addr, count);
}
template <HardEvent E>
__aicore__ inline void fence() {
  SetFlag<E>(EVENT_ID0);
  WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vbar() { PipeBarrier<PIPE_V>(); }

template <int K>
__aicore__ inline void norm(GM_ADDR ab, GM_ADDR gain, int row) {
  constexpr int n64 = K / 64;
  auto h = ub<B>(0, K), g = ub<B>(4096, K);
  auto x = ub<float>(8192, K), gamma = ub<float>(16384, K);
  auto sq = ub<float>(24576, K), s = ub<float>(32768, 256);
  DataCopy(h, gm<B>(ab)[row * 1792 + (K == 512 ? 1280 : 0)], K);
  DataCopy(g, gm<B>(gain), K);
  fence<HardEvent::MTE2_V>();
  Cast(x, h, RoundMode::CAST_NONE, K);
  Cast(gamma, g, RoundMode::CAST_NONE, K);
  Duplicate(s[0], 1.0f, 8);
  vbar();
  Mul(sq, x, x, K);
  vbar();
// CANN's alternate short-row reduction, Add successive 64-value tiles.
#pragma unroll
  for (int off = 64; off < K; off += 64) {
    Add(sq, sq, sq[off], 64);
    vbar();
  }
  WholeReduceSum(s[8], sq, 64, 1, 0, 1, 0);
  vbar();
  Brcb(s[64], s[8], 1, {1, 8});
  vbar();
  Muls(s[64], s[64], 1.f / K, 8);
  vbar();
  Adds(s[64], s[64], 1.e-20f, 8);
  vbar();
  Sqrt(s[64], s[64], 8);
  vbar();
  Div(s[64], s[0], s[64], 8);
  vbar();
  Mul(x, x, s[64], 64, n64, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
  vbar();
  Mul(x, x, gamma, K);
  vbar();
  Cast(h, x, RoundMode::CAST_RINT, K);
  vbar();
}

__aicore__ inline void quantize(GM_ADDR outB, GM_ADDR outI, GM_ADDR scales, int row) {
  constexpr int K = 1280;
  auto qr = ub<B>(0, K);
  auto x = ub<float>(8192, K), tmp = ub<float>(16384, K), s = ub<float>(32768, 256);
  auto rnd = ub<int16_t>(40960, K);
  auto fp = ub<half>(49152, K);
  auto out = ub<int8_t>(53248, K);
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<B>(outB)[row * K], qr, K);
  Cast(x, qr, RoundMode::CAST_NONE, K);
  Duplicate(s[8], 127.f, 8);
  vbar();
  Abs(tmp, x, K);
  vbar();
  WholeReduceMax(s[128], tmp, 64, 20, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
  vbar();
  WholeReduceMax(s[0], s[128], 20, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
  vbar();
  Brcb(s[64], s, 1, {1, 8});
  vbar();
  Div(s[16], s[8], s[64], 8);
  Muls(s[24], s[64], 1.f / 127.f, 8);
  vbar();
  Mul(x, x, s[16], 64, 20, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
  vbar();
  Cast(rnd, x, RoundMode::CAST_RINT, K);
  vbar();
  Cast(fp, rnd, RoundMode::CAST_ROUND, K);
  vbar();
  Cast(out, fp, RoundMode::CAST_TRUNC, K);
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<int8_t>(outI)[row * K], out, K);
  DataCopyPad(gm<float>(scales)[row], s[24], DataCopyExtParams{1, 4, 0, 0, 0});
}

template <class I>
__aicore__ inline void store_kv(GM_ADDR cache, GM_ADDR indices, int row, int64_t ns, int64_t block, int64_t ps,
                                int64_t rs) {
  auto xy = ub<I>(36864, 32);
  auto page = xy.GetValue(0), within = xy.GetValue(1);
  if (page >= 0 && page < ns && within >= 0 && within < block) {
    DataCopy(gm<B>(cache)[page * ps + within * rs], ub<B>(0, 512), 512);
  }
}
template <class I>
__aicore__ inline void load_xy(GM_ADDR indices, int row, int stride) {
  DataCopyPad(ub<I>(36864, 32), gm<I>(indices)[row * stride], DataCopyExtParams{1, 2 * sizeof(I), 0, 0, 0},
              DataCopyPadExtParams<I>{false, 0, 0, 0});
}
template <class I>
__aicore__ inline void rotate(GM_ADDR ab, GM_ADDR kg, GM_ADDR cos, GM_ADDR sin, GM_ADDR table, GM_ADDR cache,
                              GM_ADDR indices, int row, int cs, int ss, int st, int np, int block, int64_t ps,
                              int64_t rs) {
  auto c = ub<float>(34816, 64), s = ub<float>(35072, 64);
  auto pair = ub<uint32_t>(35328, 64);
  auto sign = ub<float>(35584, 64);
  DataCopy(c, gm<float>(cos)[cs * row], 64);
  DataCopy(s, gm<float>(sin)[ss * row], 64);
  DataCopy(pair, gm<uint32_t>(table), 64);
  DataCopy(sign, gm<float>(table)[64], 64);
  load_xy<I>(indices, row, st);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
  norm<512>(ab, kg, row);
  auto xr = ub<B>(0, 512);
  auto x = ub<float>(8192, 64), other = ub<float>(8448, 64);
  Cast(x, xr[448], RoundMode::CAST_NONE, 64);
  Mul(s, s, sign, 64);
  vbar();
  Gather(other, x, pair, static_cast<uint32_t>(0), 64);
  vbar();
  Mul(other, other, s, 64);
  Mul(x, x, c, 64);
  vbar();
  Add(x, x, other, 64);
  vbar();
  Cast(xr[448], x, RoundMode::CAST_RINT, 64);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
  fence<HardEvent::V_MTE3>();
  store_kv<I>(cache, indices, row, np, block, ps, rs);
}
}  // namespace

extern "C" __global__ __aicore__ void dsv41_qkv_norm(GM_ADDR ab, GM_ADDR qg, GM_ADDR kg, GM_ADDR cos, GM_ADDR sin,
                                                     GM_ADDR table, GM_ADDR cache, GM_ADDR xy, GM_ADDR outB,
                                                     GM_ADDR outI, GM_ADDR scales, int n, int cs, int ss, int st,
                                                     int np, int block, int64_t ps, int64_t rs, int width) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  int row = GetBlockIdx();
  if (row < n) {
    norm<1280>(ab, qg, row);
    quantize(outB, outI, scales, row);
  } else if (width == 4) {
    rotate<int32_t>(ab, kg, cos, sin, table, cache, xy, row - n, cs, ss, st, np, block, ps, rs);
  } else {
    rotate<int64_t>(ab, kg, cos, sin, table, cache, xy, row - n, cs, ss, st, np, block, ps, rs);
  }
}

using U = uint8_t*;
extern "C" void launch_dsv41_qkv(void* stream, U ab, U qg, U kg, U c, U s, U table, U cache, U xy, U outB, U outI,
                                 U scales, int n, int cs, int ss, int st, int np, int block, int64_t ps, int64_t rs,
                                 int width) {
  dsv41_qkv_norm<<<2 * n, nullptr, stream>>>(ab, qg, kg, c, s, table, cache, xy, outB, outI, scales, n, cs, ss, st, np,
                                             block, ps, rs, width);
}
