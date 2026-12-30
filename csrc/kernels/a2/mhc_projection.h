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
// Two dependent shifted-mHC boundaries and optional W8A8 Qa/KV projection.
// The original mode 204 helpers and all their rounding points are preserved.
#include "mhc_cube.h"
#include "mhc_vector.h"
#include "mhc_quant.h"
namespace {
constexpr int W = 96, G = 19, S = 1280, OUT = 1792;
constexpr float NE = 1.e-20f, HE = 1.e-6f;
__aicore__ inline void barrier() {
  PipeBarrier<PIPE_ALL>();
  SyncAll<false>();
}

// B is packed [19,160,96,32]. Only the last 32 output columns are padded.
// Reserve upper 256 KiB, leaving mhc's own L1 regions untouched.
__aicore__ inline LocalTensor<int8_t> slot(int p) {
  return LocalTensor<int8_t>(TPosition::B1, 262144 + 131072 * (p & 1), S * W);
}
__aicore__ inline void load_part(GM_ADDR b, int idx, int p) {
  auto src = gm<int8_t>(b)[(idx * H + p * S) * W];
  src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  DataCopy(slot(p), src, S * W);
}
__aicore__ inline void qkv(GM_ADDR q, GM_ADDR b, GM_ADDR out, int idx, int n, bool early) {
  auto ax = LocalTensor<int8_t>(TPosition::A1, 0, 16 * H);
  auto a = LocalTensor<int8_t>(TPosition::A2, 0, 16 * S);
  auto w = LocalTensor<int8_t>(TPosition::B2, 0, W * S / 2);
  auto c = LocalTensor<int32_t>(TPosition::CO1, 0, 16 * W);
  Nd2NzParams cp{1, static_cast<uint16_t>(n), H, 0, H, 16, 1, 0};
  DataCopy(ax, gm<int8_t>(q), cp);
  if (!early) load_part(b, idx, 0);
  fence<HardEvent::MTE2_MTE1>();
  LoadData2DParams ld{};
  ld.srcStride = 1;
  for (int p = 0; p < 4; p++) {
    if (p < 3 && !(p == 0 && early)) load_part(b, idx, p + 1);
    if (p) fence<HardEvent::M_MTE1>();
    ld.repeatTimes = S / 32;
    LoadData(a, ax[p * 16 * S], ld);
    for (int j = 0; j < 2; ++j) {
      if (j) fence<HardEvent::M_MTE1>();
      ld.repeatTimes = W * (S / 2) / 512;
      LoadData(w, slot(p)[j * W * (S / 2)], ld);
      fence<HardEvent::MTE1_M>();
      MmadParams mm{};
      mm.m = n;
      mm.n = W;
      mm.k = S / 2;
      mm.cmatrixInitVal = (p == 0 && j == 0);
      Mmad(c, a[j * 16 * (S / 2)], w, mm);
    }
    fence<HardEvent::MTE1_MTE2>();
    fence<HardEvent::MTE2_MTE1>();
  }
  fence<HardEvent::M_FIX>();
  FixpipeParamsV220 fp{};
  fp.nSize = idx == G - 1 ? 64 : W;
  fp.mSize = n;
  fp.srcStride = 16;
  fp.dstStride = OUT;
  fp.quantPre = QuantMode_t::NoQuant;
  Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(gm<int32_t>(out)[idx * W], c, fp);
  CrossCoreSetFlag<2, PIPE_FIX>(8);
}
}  // namespace
namespace {
__aicore__ inline void dequant(GM_ADDR result, GM_ADDR ws, GM_ADDR sx, GM_ADDR ab, int row) {
  auto x = ub<int32_t>(0, OUT);
  auto f = ub<float>(8192, OUT), sc = ub<float>(16384, OUT);
  auto w = ub<B>(24576, OUT), y = ub<B>(28672, OUT);
  DataCopy(x, gm<int32_t>(result)[row * OUT], OUT);
  DataCopy(w, gm<B>(ws), OUT);
  float mul = gm<float>(sx).GetValue(row);
  fence<HardEvent::MTE2_V>();
  fence<HardEvent::S_V>();
  Cast(f, x, RoundMode::CAST_NONE, OUT);
  Cast(sc, w, RoundMode::CAST_NONE, OUT);
  vbar();
  Muls(sc, sc, mul, OUT);
  vbar();
  Mul(f, f, sc, OUT);
  vbar();
  Cast(y, f, RoundMode::CAST_RINT, OUT);
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<B>(ab)[row * OUT], y, OUT);
}
}  // namespace
#define ARGS                                                                                                        \
  GM_ADDR x, GM_ADDR r, GM_ADDR pre, GM_ADDR post, GM_ADDR comb, GM_ADDR w, GM_ADDR scale, GM_ADDR base,            \
      GM_ADDR gamma, GM_ADDR nr, GM_ADDR y, GM_ADDR np, GM_ADDR nc, GM_ADDR na, GM_ADDR tmp, GM_ADDR q, GM_ADDR sx, \
      GM_ADDR b, GM_ADDR out, GM_ADDR ws, GM_ADDR ab

namespace {
template <int D, bool Both>
__aicore__ inline void part(GM_ADDR result, GM_ADDR ws, GM_ADDR sx, GM_ADDR ab, int idx, int n, int which) {
  int first = Both ? which * 3 : 0;
  int rows = Both ? (which == 0 ? 3 : n - 3) : n;
  constexpr int SIZE = 6 * D;
  auto x = ub<int32_t>(0, SIZE);
  auto v = ub<float>(4096, SIZE), sc = ub<float>(8192, SIZE);
  auto w = ub<B>(12288, D), y = ub<B>(16384, SIZE);
  auto h = ub<float>(20480, 8), sf = ub<float>(20608, 64);
  DataCopy(w, gm<B>(ws)[idx * W], D);
  DataCopyPad(h, gm<float>(sx)[first], DataCopyExtParams{1, static_cast<uint32_t>(4 * rows), 0, 0, 0},
              DataCopyPadExtParams<float>{true, 0, static_cast<uint8_t>(8 - rows), 0.f});
  fence<HardEvent::MTE2_V>();
  Cast(v, w, RoundMode::CAST_NONE, D);
  Brcb(sf, h, 1, {1, 8});
  vbar();
  for (int j = 0; j < rows; ++j) {
    Mul(sc[j * D], v, sf[j * 8], 64, 1, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    if constexpr (D != 64) Mul(sc[j * D + 64], v[64], sf[j * 8], 32, 1, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
  }
  vbar();
  CrossCoreWaitFlag(8);
  int base = first * OUT + idx * W;
  DataCopy(x, gm<int32_t>(result)[base], DataCopyParams{static_cast<uint16_t>(rows), D / 8, (OUT - D) / 8, 0});
  fence<HardEvent::MTE2_V>();
  Cast(v, x, RoundMode::CAST_NONE, rows * D);
  vbar();
  Mul(v, v, sc, rows * D);
  vbar();
  Cast(y, v, RoundMode::CAST_RINT, rows * D);
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<B>(ab)[base], y, DataCopyParams{static_cast<uint16_t>(rows), D / 16, 0, (OUT - D) / 16});
}
}  // namespace
