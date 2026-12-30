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
#include "mhc_stages.h"
namespace {
__aicore__ inline void prepare_mixer(GM_ADDR SCALE, GM_ADDR BASE, int task) {
  auto base = ub<float>(6144, 24);
  auto scale = ub<float>(6272, 8);
  auto rm = ub<float>(6400, 256);
  auto ind = ub<uint32_t>(9216, 32);
  DataCopy(base, gm<float>(BASE), 24);
  DataCopyPad(scale, gm<float>(SCALE), DataCopyExtParams{1, 12, 0, 0, 0},
              DataCopyPadExtParams<float>{false, 0, 0, 0.f});
  if (task == 0) {
#pragma unroll
    for (int i = 0; i < 32; ++i) ind.SetValue(i, 4 * ((i / 8) * 4 + i % 4));
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) ind.SetValue(i, 4 * ((task - 1) * 4 + i % 4));
  }
  fence<HardEvent::S_V>();
  fence<HardEvent::MTE2_V>();
  Brcb(rm[128], scale, 1, {1, 8});
  Duplicate(rm[64], 1.0f, 32);
  vbar();
}
__aicore__ inline void prepare_gamma(GM_ADDR gamma) {
  auto gb = ub<B>(12288, H);
  auto gf = ub<float>(49152, H);
  DataCopy(gb, gm<B>(gamma), H);
  fence<HardEvent::MTE2_V>();
  Cast(gf, gb, RoundMode::CAST_NONE, H);
}
__aicore__ inline void finish(GM_ADDR TMP, GM_ADDR SCALE, GM_ADDR BASE, GM_ADDR PRE, GM_ADDR POST, GM_ADDR COMB, int n,
                              float ne, float he, int iters, int id, bool split, bool specialize = false,
                              bool prefetched = false) {
  int t = id % n, task = id / n;
  auto z = ub<float>(0, 20 * 32);
  auto base = ub<float>(6144, 24);
  auto scale = ub<float>(6272, 8);
  auto rm = ub<float>(6400, 256);
  auto m = ub<float>(8192, 32);
  auto a = ub<float>(8448, 128);
  auto ind = ub<uint32_t>(9216, 32);
  if (split) {
    // Assemble the first 8 entries of each tile's t-th row of XX^T
    // after the 24 XW^T logits, to reduce both in a single vector Add.
    DataCopy(z, gm<float>(TMP)[t * 32], DataCopyParams{20, 3, static_cast<uint16_t>(n * 4 - 3), 1});
    DataCopy(z[24], gm<float>(TMP)[sq_offset(n) + t * 16], DataCopyParams{20, 1, 31, 3});
  } else {
    DataCopy(z, gm<float>(TMP)[t * 32], DataCopyParams{20, 4, static_cast<uint16_t>((n - 1) * 4), 0});
  }
  if (!prefetched) prepare_mixer(SCALE, BASE, task);
  fence<HardEvent::MTE2_V>();
#pragma unroll
  for (int i = 1; i < 20; ++i) {
    Add(z, z, z[i * 32], 32);
    vbar();
  }
  Brcb(rm, z[24], 1, {1, 8});
  vbar();
  Muls(rm, rm[t * 8], 1.f / K, 8);
  vbar();
  Adds(rm, rm, ne, 8);
  vbar();
  Sqrt(rm, rm, 8);
  vbar();
  Div(rm, rm[64], rm, 8);
  vbar();
  const BinaryRepeatParams bc{1, 1, 0, 8, 8, 0};
  if (task == 0) {
    Mul(z[8], z[8], rm, 16, 1, bc);
    vbar();
    Mul(z[8], z[8], rm[144], 16, 1, bc);
    vbar();
    Add(z[8], z[8], base[8], 16);
    vbar();
    Gather(m, z[8], ind, static_cast<uint32_t>(0), 32);
    vbar();
    WholeReduceMax(a, m, 4, 4, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
    vbar();
    Brcb(a[32], a, 1, {1, 8});
    vbar();
    Sub(m, m, a[32], 32);
    vbar();
    Exp(m, m, 32);
    vbar();
    row_norm<true>(m, a, he);
    col_norm(m, a, he);
    if (specialize && iters == 20) {
#pragma unroll 4
      for (int i = 1; i < 20; ++i) {
        row_norm<false>(m, a, he);
        col_norm(m, a, he);
      }
    } else {
      for (int i = 1; i < iters; ++i) {
        row_norm<false>(m, a, he);
        col_norm(m, a, he);
      }
    }
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<float>(COMB)[t * 16], m, DataCopyExtParams{4, 16, 0, 0, 0});
  } else {
    Mul(z, z, rm, 8);
    vbar();
    Mul(z, z, rm[128 + (task - 1) * 8], 8);
    vbar();
    Add(z, z, base, 8);
    vbar();
    Gather(m, z, ind, static_cast<uint32_t>(0), 8);
    vbar();
    Muls(m, m, -1.f, 8);
    vbar();
    Exp(m, m, 8);
    vbar();
    Adds(m, m, 1.f, 8);
    vbar();
    Div(m, rm[64], m, 8);
    vbar();
    if (task == 1)
      Adds(m, m, he, 8);
    else
      Muls(m, m, 2.f, 8);
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<float>(task == 1 ? PRE : POST)[t * 4], m, DataCopyExtParams{1, 16, 0, 0, 0});
  }
}

// mode=0 CANN half-interval reduction and vector reciprocal
// mode=1 CANN half-interval reduction and scalar sqrt
// mode=2 legacy 80 lanes -> 10 -> 1 for diagnostics
// mode=3 vector reciprocal with scalar extraction for Muls
__aicore__ inline void normalize(GM_ADDR X, GM_ADDR Y, GM_ADDR GAMMA, GM_ADDR STATS, int t, float eps, int mode,
                                 bool prefetched = false) {
  auto yb = ub<B>(0, H);
  auto gb = ub<B>(12288, H);
  auto yf = ub<float>(24576, H);
  auto gf = ub<float>(49152, H);
  auto sq = ub<float>(73728, H);
  auto rm = ub<float>(98304, 256);
  DataCopy(yb, gm<B>(X)[t * H], H);
  if (!prefetched) DataCopy(gb, gm<B>(GAMMA), H);
  fence<HardEvent::MTE2_V>();
  Cast(yf, yb, RoundMode::CAST_NONE, H);
  if (!prefetched) Cast(gf, gb, RoundMode::CAST_NONE, H);
  vbar();
  Mul(sq, yf, yf, H);
  Duplicate(rm[112], 1.f, 8);
  vbar();
  if (mode == 2) {
    WholeReduceSum(rm, sq, 64, 80, 1, 1, 8);
    vbar();
    WholeReduceSum(rm[80], rm, 8, 10, 1, 1, 1);
    vbar();
    WholeReduceSum(rm[96], rm[80], 10, 1, 1, 1, 1);
    vbar();
  } else {
    Add(sq, sq, sq[4096], 1024);
    vbar();
#pragma unroll
    for (int halfdim = 2048; halfdim >= 64; halfdim /= 2) {
      Add(sq, sq, sq[halfdim], halfdim);
      vbar();
    }
    WholeReduceSum(rm[96], sq, 64, 1, 0, 1, 0);
    vbar();
  }
  if (mode == 1) {
    fence<HardEvent::V_S>();
    float inv = 1 / sqrt(rm.GetValue(96) * (1.f / H) + eps);
    Duplicate(rm[128], inv, 8);
    Muls(yf, yf, inv, H);
    vbar();
  } else {
    Brcb(rm[128], rm[96], 1, {1, 8});
    vbar();
    Muls(rm[128], rm[128], 1.f / H, 8);
    vbar();
    Adds(rm[128], rm[128], eps, 8);
    vbar();
    Sqrt(rm[128], rm[128], 8);
    vbar();
    Div(rm[128], rm[112], rm[128], 8);
    vbar();
    if (mode == 3) {
      fence<HardEvent::V_S>();
      Muls(yf, yf, rm.GetValue(128), H);
      vbar();
    } else {
      Mul(yf, yf, rm[128], 64, 80, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
      vbar();
    }
  }
  Mul(yf, yf, gf, H);
  vbar();
  Cast(yb, yf, RoundMode::CAST_RINT, H);
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<B>(Y)[t * H], yb, H);
  if (STATS != nullptr) DataCopy(gm<float>(STATS)[t * 8], rm[128], 8);
}
}  // namespace
