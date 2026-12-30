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
// Fixed-shape DSv4.1 A2 kernels for a 6x6 target or a 5x3 draft.
#include "kernel_operator.h"
#include "int4_split.h"
using namespace AscendC;

namespace {
constexpr int H = 5120;
// For up to eight verification requests, independent scans avoid the
// serialized histogram updates and leave every selected route parallel.
constexpr uint32_t DIRECT_ROUTES = 8 * 6 * 6;

template <HardEvent E>
__aicore__ inline void barrier() {
  SetFlag<E>(EVENT_ID0);
  WaitFlag<E>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void read_prefix(const LocalTensor<T>& local, const GlobalTensor<T>& gm, uint32_t n) {
  DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  DataCopyPad(local, gm, p, pad);
}

template <typename T>
__aicore__ inline void write_prefix(const GlobalTensor<T>& gm, const LocalTensor<T>& local, uint32_t n) {
  DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPad(gm, local, p);
}

// Each worker owns a contiguous range of routes. Compute the rank within
// each expert in input order and add its exclusive prefix. Replicating the
// small histogram across at most 40 AIVs avoids a device-wide barrier.
template <int K>
__aicore__ inline void dispatch_impl(GM_ADDR x_addr, GM_ADDR ids_addr, GM_ADDR q_addr, GM_ADDR idx_addr,
                                     GM_ADDR groups_addr, GM_ADDR scale_addr, uint32_t first, uint32_t count,
                                     uint32_t T) {
  TPipe pipe;
  const uint32_t N = T * K;
  const uint32_t block = GetBlockIdx();
  const uint32_t workers = GetBlockNum();
  const uint32_t begin = N * block / workers;
  const uint32_t end = N * (block + 1) / workers;
  GlobalTensor<int32_t> ids;
  ids.SetGlobalBuffer((__gm__ int32_t*)ids_addr, N);
  LocalTensor<int32_t> labels(TPosition::VECCALC, 71680, 576);
  LocalTensor<uint32_t> hist(TPosition::VECCALC, 74240, 64);
  LocalTensor<uint32_t> prefix(TPosition::VECCALC, 74496, 64);
  LocalTensor<uint32_t> ordinal(TPosition::VECCALC, 74752, 16);
  read_prefix(labels, ids, N);
  barrier<HardEvent::MTE2_S>();
  if (N > DIRECT_ROUTES) {
    Duplicate(hist.ReinterpretCast<int32_t>(), 0, 64);
    barrier<HardEvent::V_S>();
    for (uint32_t i = 0; i < N; ++i) {
      uint32_t e = static_cast<uint32_t>(labels.GetValue(i)) - first;
      if (e >= count) continue;
      uint32_t seen = hist.GetValue(e);
      if (i >= begin && i < end) ordinal.SetValue(i - begin, seen);
      hist.SetValue(e, seen + 1);
    }
    uint32_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
      prefix.SetValue(i, total);
      total += hist.GetValue(i);
    }
    // Publish the unused suffix in one DMA, disjoint from all owned ranks.
    if (block == 0 && total < N) {
      LocalTensor<int32_t> tail(TPosition::VECCALC, 75776, 576);
      Duplicate(tail, -1, 576);
      GlobalTensor<int32_t> tags;
      tags.SetGlobalBuffer((__gm__ int32_t*)groups_addr, N);
      barrier<HardEvent::V_MTE3>();
      write_prefix(tags[total], tail, N - total);
    }
  }
  GlobalTensor<bfloat16_t> x;
  GlobalTensor<int8_t> q;
  GlobalTensor<int32_t> idx;
  GlobalTensor<float> scales;
  x.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, T * H);
  q.SetGlobalBuffer((__gm__ int8_t*)q_addr, N * H);
  idx.SetGlobalBuffer((__gm__ int32_t*)idx_addr, N);
  scales.SetGlobalBuffer((__gm__ float*)scale_addr, N);
  LocalTensor<int32_t> row(TPosition::VECCALC, 256, 8);
  LocalTensor<float> sigma(TPosition::VECCALC, 288, 8);
  LocalTensor<float> peak(TPosition::VECCALC, 320, 8);
  LocalTensor<bfloat16_t> in(TPosition::VECCALC, 512, H);
  LocalTensor<float> xf(TPosition::VECCALC, 512 + 2 * H, H);
  LocalTensor<float> tmp(TPosition::VECCALC, 512 + 6 * H, H);
  LocalTensor<half> trunc(TPosition::VECCALC, 512 + 10 * H, H);
  LocalTensor<int8_t> out(TPosition::VECCALC, 512 + 12 * H, H);
  GlobalTensor<uint32_t> info;
  info.SetGlobalBuffer((__gm__ uint32_t*)groups_addr, N);
  for (uint32_t r = begin; r < end; ++r) {
    // All output transfers must finish before reusing the same UB region.
    if (r != begin) PipeBarrier<PIPE_ALL>();
    uint32_t me = static_cast<uint32_t>(labels.GetValue(r)) - first;
    if (me >= count) {
      row.SetValue(0, -1);
      barrier<HardEvent::S_MTE3>();
      write_prefix(idx[r], row, 1);
      if (N <= DIRECT_ROUTES) {
        uint32_t before = 0;
        for (uint32_t i = 0; i < r; ++i)
          before += static_cast<uint32_t>(static_cast<uint32_t>(labels.GetValue(i)) - first >= count);
        write_prefix(info[N - before - 1], row.ReinterpretCast<uint32_t>(), 1);
      }
      continue;
    }
    DataCopy(in, x[(r / K) * H], H);
    barrier<HardEvent::MTE2_V>();
    Cast(xf, in, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();
    Abs(tmp, xf, H);
    PipeBarrier<PIPE_V>();
    ReduceMax(peak, tmp, tmp, H);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    uint32_t rank = 0, hits = 0;
    if (N <= DIRECT_ROUTES) {
      // One AIV per route can hide a short rank scan behind quantization.
      for (uint32_t i = 0; i < N; ++i) {
        uint32_t e = static_cast<uint32_t>(labels.GetValue(i)) - first;
        rank += static_cast<uint32_t>((e * 1024u + i) < (me * 1024u + r));
        hits += static_cast<uint32_t>(e == me);
      }
    } else {
      rank = prefix.GetValue(me) + ordinal.GetValue(r - begin);
      hits = hist.GetValue(me);
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float scale = peak.GetValue(0) / 127.0f;
    // Preserve A3 dynamic routing arithmetic. The Python v2 entry point on
    // this CANN build performs the V3 FP32 -> INT32 ties-to-even conversion.
    barrier<HardEvent::S_V>();
    Duplicate(tmp, scale, H);
    PipeBarrier<PIPE_V>();
    Div(tmp, xf, tmp, H);
    PipeBarrier<PIPE_V>();
    auto rounded = tmp.ReinterpretCast<int32_t>();
    Cast(rounded, tmp, RoundMode::CAST_RINT, H);
    PipeBarrier<PIPE_V>();
    SetDeqScale(static_cast<half>(1.0f));
    Cast(trunc, rounded, RoundMode::CAST_ROUND, H);
    PipeBarrier<PIPE_V>();
    Cast(out, trunc, RoundMode::CAST_TRUNC, H);
    peak.ReinterpretCast<uint32_t>().SetValue(0, (me << 8) | hits);
    row.SetValue(0, rank);
    sigma.SetValue(0, scale);
    barrier<HardEvent::S_MTE3>();
    write_prefix(idx[r], row, 1);
    write_prefix(scales[rank], sigma, 1);
    write_prefix(info[rank], peak.ReinterpretCast<uint32_t>(), 1);
    PipeBarrier<PIPE_V>();
    int4_split::split_row(out, q[rank * H], H);
  }
}

}  // namespace
extern "C" __global__ __aicore__ void ep8_dispatch(GM_ADDR x, GM_ADDR ids, GM_ADDR q, GM_ADDR idx, GM_ADDR info,
                                                   GM_ADDR scales, uint32_t first, uint32_t e, uint32_t rows) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (e == 48)
    dispatch_impl<6>(x, ids, q, idx, info, scales, first, e, rows);
  else
    dispatch_impl<3>(x, ids, q, idx, info, scales, first, e, rows);
}
extern "C" void launch_ep8_dispatch(void* s, uint8_t* x, uint8_t* ids, uint8_t* q, uint8_t* idx, uint8_t* info,
                                    uint8_t* sx, uint32_t first, uint32_t e, uint32_t rows) {
  const uint32_t routes = rows * (e == 48 ? 6 : 3);
  const uint32_t workers = routes <= DIRECT_ROUTES ? routes : 40;
  ep8_dispatch<<<workers, nullptr, s>>>(x, ids, q, idx, info, sx, first, e, rows);
}
