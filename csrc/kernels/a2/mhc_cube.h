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
#include "mhc_basic.h"
struct HcPreTilingData;
#include "../../moe/hc_pre/op_kernel/hc_pre_cube_compute.h"

namespace {
constexpr int SQ_PARTS = 20 * 256;

__aicore__ inline int sq_offset(int n) { return n * (OFF + K); }
__aicore__ inline int raw_offset(int n) { return sq_offset(n) + SQ_PARTS; }
__aicore__ inline int stat_offset(int n) { return raw_offset(n) + n * (H / 2); }

// The installed header is used for comparison only. Keep the original
// x^2 and XW^T in separate L0C tiles and preserve the two precision modes.
__aicore__ inline void original_cube(GM_ADDR TMP, GM_ADDR W, int n, int bid = GetBlockIdx()) {
  const uint64_t t = bid, k = t * MIX_K;
  auto x = gm<float>(TMP)[n * OFF + k];
  HcPre::MmParams p{static_cast<uint64_t>(n), MIX_K, 24, MIX_K, k, 24, K, 32, K, true, true};
  TPipe pipe;
  HcPre::HcCubeCompute<false> engine;
  engine.Init(x, gm<float>(W), &pipe);
  engine.WaitBL1Mte1ToMte2Flag();
  engine.CopyInB1(0, k, MIX_K, p);
  engine.ComputeDecode(x, x, gm<float>(TMP)[sq_offset(n) + t * 256], gm<float>(TMP)[t * n * 32], p, false, false, 0, 0);
  engine.SetBL1Mte1ToMte2Flag();
  engine.End();
}

// On split projections, the first 64 KiB tile does not depend on X.
// It can reach L0B while AIVs are still rounding post and collapse.
__aicore__ inline void preload_b() {
  auto l1b = LocalTensor<float>(TPosition::B1, 131072, 32768);
  auto b = LocalTensor<float>(TPosition::B2, 0, 16384);
  LoadData2DParams ld{};
  ld.startIndex = 0;
  ld.repeatTimes = 128;
  ld.srcStride = 1;
  ld.dstGap = 0;
  fence<HardEvent::MTE2_MTE1>();
  LoadData(b, l1b, ld);
}

template <int STEPK, bool SEPARATE, int SQK = STEPK, bool PACK = false, bool PRELOAD = false>
__aicore__ inline void project(GM_ADDR TMP, int n, int bid = GetBlockIdx()) {
  static_assert(512 % STEPK == 0 && 1024 % SQK == 0);
  auto l1a = LocalTensor<float>(TPosition::A1, 0, 16384);
  auto l1b = LocalTensor<float>(TPosition::B1, 131072, 32768);
  auto a = LocalTensor<float>(TPosition::A2, 0, 16384);
  auto b = LocalTensor<float>(TPosition::B2, 0, 16384);
  auto c = LocalTensor<float>(TPosition::CO1, 0, 768);
  auto x = gm<float>(TMP)[n * OFF + bid * MIX_K];
  Nd2NzParams p{};
  p.ndNum = 1;
  p.nValue = n;
  p.dValue = MIX_K;
  p.srcNdMatrixStride = 1;
  p.srcDValue = K;
  p.dstNzC0Stride = 16;
  p.dstNzNStride = 1;
  p.dstNzMatrixStride = 1;
  DataCopy(l1a, x, p);
  if constexpr (!SEPARATE) {
    p.dstNzC0Stride = 32;
    DataCopy(l1b[24 * 8], x, p);
  }
  fence<HardEvent::MTE2_MTE1>();
  LoadData2DParams ld{};
  ld.startIndex = 0;
  ld.repeatTimes = 128;
  ld.srcStride = 1;
  ld.dstGap = 0;
  LoadData(a, l1a, ld);
  SetHF32TransMode(1);
  SetHF32Mode(1);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (i > 0) fence<HardEvent::M_MTE1>();
    if (!PRELOAD || i > 0) LoadData(b, l1b[i * 16384], ld);
    fence<HardEvent::MTE1_M>();
    for (int j = 0; j < 512; j += STEPK) {
      MmadParams mm;
      mm.m = 16;
      mm.n = SEPARATE ? 24 : 32;
      mm.k = STEPK;
      mm.cmatrixInitVal = (i == 0 && j == 0);
      mm.cmatrixSource = false;
      mm.unitFlag = 0;
      Mmad(c, a[i * 8192 + j * 16], b[j * 32], mm);
      if constexpr (STEPK < 512) PipeBarrier<PIPE_M>();
    }
  }
  SetHF32Mode(0);
  if constexpr (SEPARATE) {
    fence<HardEvent::M_MTE1>();
    LoadData(b, l1a, ld);
    fence<HardEvent::MTE1_M>();
    for (int j = 0; j < MIX_K; j += SQK) {
      MmadParams mm;
      mm.m = 16;
      mm.n = 16;
      mm.k = SQK;
      mm.cmatrixInitVal = (j == 0);
      mm.cmatrixSource = false;
      mm.unitFlag = 0;
      Mmad(c[512], a[j * 16], b[j * 16], mm);
      if constexpr (SQK < 512) PipeBarrier<PIPE_M>();
    }
  }
  fence<HardEvent::M_FIX>();
  DataCopyCO12DstParams out{};
  out.nSize = SEPARATE ? 24 : 32;
  out.mSize = n;
  out.quantPre = QuantMode_t::NoQuant;
  out.nz2ndEn = true;
  out.dstStride = 32;
  out.srcStride = 16;
  out.unitFlag = 0;
  SetFixpipeNz2ndFlag(1, 1, 1);
  DataCopy(gm<float>(TMP)[bid * n * 32], c, out);
  if constexpr (SEPARATE) {
    if constexpr (PACK) {
      // Only rows/columns 0..5 are consumed. Keep the row stride at
      // 32, so the vector stage can reduce both projections at once.
      out.nSize = 8;
      DataCopy(gm<float>(TMP)[bid * n * 32 + 24], c[512], out);
    } else {
      out.mSize = n;
      out.nSize = 16;
      out.dstStride = 16;
      out.nz2ndEn = false;
      DataCopy(gm<float>(TMP)[sq_offset(n) + bid * 256], c[512], out);
    }
  }
}

__aicore__ inline void cube_dispatch(GM_ADDR tmp, GM_ADDR w, int n, int projection, bool preload = false) {
  if (preload && projection == 4) {
    project<512, true, 1024, true, true>(tmp, n);
    return;
  }
  switch (projection) {
    case 0:
      project<512, false>(tmp, n);
      break;
    case 1:
      project<512, true>(tmp, n);
      break;
    case 2:
      project<32, false>(tmp, n);
      break;
    case 3:
      project<32, true>(tmp, n);
      break;
    case 4:
      project<512, true, 1024, true>(tmp, n);
      break;
    case 5:
      project<512, true, 512, true>(tmp, n);
      break;
    case 6:
      project<512, true, 32>(tmp, n);
      break;
    default:
      original_cube(tmp, w, n);
  }
}
__aicore__ inline bool separate_square(int p) { return p == 1 || p == 3 || p == 6 || p == 7; }
}  // namespace
