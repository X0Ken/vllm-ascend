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
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template <bool Down>
struct OutputProjection {
  static constexpr uint32_t K = Down ? 1024 : 4096, G = 1, N = Down ? 5120 : 1024, M = 16;
  static constexpr uint32_t CHUNK = Down ? 256 : 512, STAGES = Down ? 3 : 4, STEP = Down ? 64 : 256;
  static constexpr uint32_t BATCHES = K / CHUNK;
  static_assert(K % CHUNK == 0 && CHUNK % (2 * STEP) == 0);
  static_assert(STAGES <= 8 && STAGES >= 2 && BATCHES >= STAGES);
  static_assert((M * K + STAGES * CHUNK * (Down ? 256 : 64)) * 2 <= 512 * 1024);
  static_assert(2 * STEP * (Down ? 256 : 64) * 2 <= 64 * 1024);
  using BF = bfloat16_t;

  __aicore__ inline void loadX(LocalTensor<BF> dst, GlobalTensor<BF> src, uint32_t rows) {
    Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = rows;
    copy.dValue = K;
    copy.srcNdMatrixStride = 1;
    copy.srcDValue = G * K;
    copy.dstNzC0Stride = M;
    copy.dstNzNStride = 1;
    copy.dstNzMatrixStride = 1;
    DataCopy(dst, src, copy);
  }

  template <uint32_t W>
  __aicore__ inline void loadW(LocalTensor<BF> dst, GlobalTensor<BF> src, uint32_t i, uint32_t s) {
    // All packed stripes are ordered [K/16, W, 16]. One MTE2 descriptor
    // stages CHUNK * W contiguous elements without a runtime transpose.

    DataCopy(dst[s * CHUNK * W], src[i * CHUNK * W], CHUNK * W);

    SetFlag<HardEvent::MTE2_MTE1>(s);
  }

  template <uint32_t W>
  __aicore__ inline void stripe(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t rows, uint32_t group, uint32_t column) {
    TPipe pipe;
    TBuf<TPosition::A1> a1buf;
    TBuf<TPosition::B1> b1buf;
    TBuf<TPosition::A2> a2buf;
    TBuf<TPosition::B2> b2buf;
    TBuf<TPosition::CO1> cbuf;
    pipe.InitBuffer(a1buf, M * K * sizeof(BF));
    pipe.InitBuffer(b1buf, STAGES * W * CHUNK * sizeof(BF));
    pipe.InitBuffer(a2buf, 2 * M * STEP * sizeof(BF));
    pipe.InitBuffer(b2buf, 2 * W * STEP * sizeof(BF));
    pipe.InitBuffer(cbuf, M * W * sizeof(float));
    auto a1 = a1buf.Get<BF>();
    auto b1 = b1buf.Get<BF>();
    auto a2 = a2buf.Get<BF>();
    auto b2 = b2buf.Get<BF>();
    auto c = cbuf.Get<float>();

    GlobalTensor<BF> gx, gw, gy;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(x) + group * K);
    gw.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(w) + (group * N + column) * K);
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(y) + group * N + column);

    gw.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    loadX(a1, gx, rows);
    // Both operands use MTE2, so the first ready event covers x as well.
    for (uint32_t i = 0; i < STAGES; ++i) {
      loadW<W>(b1, gw, i, i);
    }
    LoadData2DParams aCopy{};
    aCopy.repeatTimes = M * STEP / 256;
    aCopy.srcStride = 1;
    LoadData2DParams bCopy{};
    bCopy.repeatTimes = W * STEP / 256;
    bCopy.srcStride = 1;
    MmadParams mm{};
    mm.m = M;
    mm.n = W;
    mm.k = STEP;
    mm.cmatrixSource = false;
    for (uint32_t i = 0; i < BATCHES; ++i) {
      uint32_t s = i % STAGES;
      WaitFlag<HardEvent::MTE2_MTE1>(s);
#pragma unroll
      for (uint32_t j = 0; j < CHUNK / STEP; ++j) {
        uint32_t k = i * CHUNK + j * STEP;
        uint32_t p = j % 2;
        if (k >= 2 * STEP) {
          WaitFlag<HardEvent::M_MTE1>(p + 4);
        }
        auto aa = a2[p * M * STEP];
        auto bb = b2[p * W * STEP];

        if constexpr (Down)
          LoadData(aa, a1[k * M], aCopy);
        else {
          int gid = column / 64;
          int base = gid - 2 * (gid & 1);
          int tile = (base + (1 - 2 * (gid & 1)) * int(k / STEP)) & 15;
          LoadData(aa, a1[tile * STEP * M], aCopy);
        }
        LoadData(bb, b1[(s * CHUNK + j * STEP) * W], bCopy);
        SetFlag<HardEvent::MTE1_M>(p + 4);
        WaitFlag<HardEvent::MTE1_M>(p + 4);
        mm.cmatrixInitVal = k == 0;
        mm.unitFlag = k + STEP == K ? 3 : 2;
        Mmad(c, aa, bb, mm);
        if constexpr (W < 160) PipeBarrier<PIPE_M>();
        if (k + 2 * STEP < K) {
          SetFlag<HardEvent::M_MTE1>(p + 4);
        }
      }
      if (i + STAGES < BATCHES) {
        SetFlag<HardEvent::MTE1_MTE2>(s);
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        loadW<W>(b1, gw, i + STAGES, s);
      }
    }
    FixpipeParamsV220 fix{};
    fix.nSize = W;
    fix.mSize = rows;
    fix.srcStride = M;
    fix.dstStride = G * N;
    fix.ndNum = 1;
    fix.unitFlag = 3;
    fix.quantPre = QuantMode_t::F322BF16;
    Fixpipe(gy, c, fix);
  }
};
}  // namespace
