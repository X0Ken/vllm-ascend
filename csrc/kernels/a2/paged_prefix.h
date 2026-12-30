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
constexpr int AttentionRows = 512;
#include "paged_attention.h"

namespace {
template <int Ratio, bool Sparse>
__aicore__ inline void read_cmp(const LocalTensor<B>& dst, GM_ADDR cache, GM_ADDR table, int rows, int k, int channels,
                                int stride, int pages) {
  if constexpr (Sparse) {
    Nd2NzParams cp{1, (uint16_t)rows, (uint16_t)channels, 0, H, (uint16_t)width(rows), 1, 0};
    DataCopy(dst, gm<B>(cache)[k], cp);
    return;
  }
  constexpr int Page = 128 / Ratio;
  for (int i = 0; i < rows; i += Page) {
    int page = gm<int32_t>(table).GetValue(i / Page);
    if (page < 0 || page >= pages) page = 0;
    int count = rows - i;
    if (count > Page) count = Page;
    Nd2NzParams cp{1, (uint16_t)count, (uint16_t)channels, 0, H, (uint16_t)width(rows), 1, 0};
    DataCopy(dst[i * 16], gm<B>(cache)[int64_t(page) * stride + k], cp);
  }
}
template <bool PV, int D>
__aicore__ inline void gemm_tile(const LocalTensor<B>& a, const LocalTensor<B>& b, const LocalTensor<float>& c,
                                 const LocalTensor<B>& tile, int first, int span, int rows) {
  int n = width(rows);
  for (int k = 0; k < span; k += D) {
    int j = (k / D) % 2;
    if (k >= 2 * D) WaitFlag<HardEvent::M_MTE1>(j);
    auto part = b[16384 * j];
    if constexpr (PV)
      tx(part, tile[k * n], n, D);
    else
      ld(part, tile[k * n], n * D);
    fence<HardEvent::MTE1_M>(j);
    if constexpr (PV)
      mm(c[(first + k) * M], a, part, D, rows, true);
    else
      mm(c, a[(first + k) * M], part, n, D, (first + k) == 0);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(j);
  }
  WaitFlag<HardEvent::M_MTE1>(0);
  WaitFlag<HardEvent::M_MTE1>(1);
}
template <int Ratio, bool Sparse>
__aicore__ inline void prefix_cube(GM_ADDR query, GM_ADDR swa, GM_ADDR cmp, GM_ADDR score, GM_ADDR prob, GM_ADDR pv,
                                   int end, int t, GM_ADDR windowTable, GM_ADDR ct, int pages, int windowStride,
                                   int cpages, int stride, int count) {
  // 64 KiB reserved for Q and P, 128 KiB for SWA, 320 KiB for the prefix.
  auto q = LocalTensor<B>(TPosition::A1, 0, M * H);
  auto p = LocalTensor<B>(TPosition::A1, 16384, M * MaxRows * 2);
  auto win = LocalTensor<B>(TPosition::B1, 65536, 128 * H);
  auto cm = LocalTensor<B>(TPosition::B1, 196608, 320 * H);
  auto a = LocalTensor<B>(TPosition::A2, 0, M * (H + 2 * MaxRows));
  auto b = LocalTensor<B>(TPosition::B2, 0, 32768);
  auto c = LocalTensor<float>(TPosition::CO1, 0, 2 * M * (MaxRows + H));
  int rows = len(end, Ratio, 0);
  int span = count > 320 ? 256 : H;
  read(q, gm<B>(query)[t * Heads * H], Heads, H, M);
  SetFlag<HardEvent::MTE2_MTE1>(2);
  read_pages<128>(win, swa, windowTable, end - rows, rows, pages, windowStride);
  SetFlag<HardEvent::MTE2_MTE1>(0);
  if (count) {
    read_cmp<Ratio, Sparse>(cm, cmp, ct, count, 0, span, stride, cpages);
    SetFlag<HardEvent::MTE2_MTE1>(1);
  }
  WaitFlag<HardEvent::MTE2_MTE1>(2);
  ld(a, q, M * H);
  WaitFlag<HardEvent::MTE2_MTE1>(0);
  gemm_tile<false, 64>(a, b, c, win, 0, H, rows);
  fence<HardEvent::M_FIX>(0);
  store(gm<float>(score)[t * 2 * MaxRows * Heads], c, width(rows));
  CrossCoreSetFlag<2, PIPE_FIX>(1);
  if (count) {
    auto right = c[M * MaxRows];
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    if (count <= 256)
      gemm_tile<false, 64>(a, b, right, cm, 0, span, count);
    else
      gemm_tile<false, 32>(a, b, right, cm, 0, span, count);
    if (span < H) {
      fence<HardEvent::MTE1_MTE2>();
      read_cmp<Ratio, Sparse>(cm, cmp, ct, count, span, span, stride, cpages);
      fence<HardEvent::MTE2_MTE1>();
      gemm_tile<false, 32>(a, b, right, cm, span, span, count);
    }
    fence<HardEvent::M_FIX>(1);
    store(gm<float>(score)[(t * 2 + 1) * MaxRows * Heads], right, width(count));
    CrossCoreSetFlag<2, PIPE_FIX>(2);
  }
  for (int i = 0; i < (count ? 2 : 1); i++) {
    int actual = i ? count : rows, n = width(actual);
    auto pa = a[M * (H + i * MaxRows)];
    auto dest = c[2 * M * MaxRows + i * M * H];
    CrossCoreWaitFlag(3 + i);
    read(p[i * M * MaxRows], gm<B>(prob)[(t * 2 + i) * MaxRows * Heads], Heads, n, M);
    fence<HardEvent::MTE2_MTE1>();
    ld(pa, p[i * M * MaxRows], M * n);
    if (!i)
      gemm_tile<true, 64>(pa, b, dest, win, 0, H, actual);
    else if (count <= 256)
      gemm_tile<true, 64>(pa, b, dest, cm, 0, H, count);
    else {
      // For a wide prefix keep the latter 256 channels from QK.
      gemm_tile<true, 32>(pa, b, dest, cm, H - span, span, count);
      if (span < H) {
        fence<HardEvent::MTE1_MTE2>();
        read_cmp<Ratio, Sparse>(cm, cmp, ct, count, 0, span, stride, cpages);
        fence<HardEvent::MTE2_MTE1>();
        gemm_tile<true, 32>(pa, b, dest, cm, 0, span, count);
      }
    }
    fence<HardEvent::M_FIX>(i);
    store(gm<float>(pv)[(t * 2 + i) * H * Heads], dest, H);
    CrossCoreSetFlag<2, PIPE_FIX>(5 + i);
  }
}
}  // namespace
template <int Ratio, bool Sparse, int Rotate>
__aicore__ inline void attentionBody(GM_ADDR q, GM_ADDR swa, GM_ADDR sink, GM_ADDR seq, GM_ADDR score, GM_ADDR prob,
                                     GM_ADDR pv, GM_ADDR out, GM_ADDR table, GM_ADDR cmp, GM_ADDR ct, int capacity,
                                     int pages, int windowStride, int cpages, int stride, GM_ADDR lengths, GM_ADDR co,
                                     GM_ADDR sn, GM_ADDR lut, int cs, int ss) {
  int i = GetBlockIdx();
  int t = i;
  if ASCEND_IS_AIV
    t = i / 2;
  // Scratch and rotary rows are global, but each request owns its page table.
  int request = t / 6;
  table += request * (capacity / 128) * sizeof(int32_t);
  int total = gm<int32_t>(seq).GetValue(request);
  if (total < 6 || total > capacity || (!Sparse && total / Ratio > 512)) total = 6;
  int end = total - 5 + t % 6;
  int count = end / Ratio;
  if constexpr (Sparse) {
    int k = gm<int32_t>(lengths).GetValue(t);
    count = (k >= 0 && k <= 512 && k <= count) ? k : 0;
    cmp += t * 512 * H * sizeof(B);
  }
  if ASCEND_IS_AIC
    prefix_cube<Ratio, Sparse>(q, swa, cmp, score, prob, pv, end, t, table, ct, pages, windowStride, cpages, stride,
                               count);
  if ASCEND_IS_AIV {
    if (count > 0)
      vector<Rotate, 2>(sink, score, prob, pv, out, end, Ratio, t, i % 2, co, sn, lut, count, cs, ss);
    else
      vector<Rotate, 1>(sink, score, prob, pv, out, end, Ratio, t, i % 2, co, sn, lut, count, cs, ss);
  }
}
