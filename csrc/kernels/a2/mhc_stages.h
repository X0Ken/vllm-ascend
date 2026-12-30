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
namespace {
template <bool NORMALIZE, bool STORE_XF = false, bool REDUCED_IN_UB = false>
__aicore__ inline void post_collapse(GM_ADDR X, GM_ADDR R, GM_ADDR PRE, GM_ADDR POST, GM_ADDR COMB, GM_ADDR GAMMA,
                                     GM_ADDR NEXT, GM_ADDR Y, GM_ADDR TMP, float eps, int block = GetBlockIdx()) {
  // Five 1024-wide tiles per token, at most 30 resident blocks on A3.
  constexpr int S = 5;
  constexpr int D = H / S;
  const uint32_t idx = block, t = idx / S, lane = idx % S;
  const uint32_t xo = t * H + lane * D, ro = t * 4 * H + lane * D;
  const BinaryRepeatParams bc{1, 1, 0, 8, 8, 0};
  const DataCopyParams rows{4, D / 16, (H - D) / 16, 0};
  const DataCopyParams rows_out{4, D / 16, 0, (H - D) / 16};
  auto coeff = ub<float>(0, 32);
  auto scale = ub<float>(256, 256);
  auto raw = ub<B>(2048, 6 * D);
  auto xf = ub<float>(16384, 6 * D);
  auto dst = ub<float>(40960, 4 * D);
  auto p = ub<float>(57344, 4 * D);
  auto newr = ub<B>(73728, 4 * D);
  auto yf = ub<float>(81920, D);
  auto yb = ub<B>(86016, D);
  auto sq = ub<float>(90112, D);
  auto rm = ub<float>(94208, 128);

  DataCopyPad(coeff, gm<float>(PRE)[t * 4], DataCopyExtParams{1, 16, 0, 0, 0},
              DataCopyPadExtParams<float>{false, 0, 0, 0.f});
  DataCopyPad(coeff[8], gm<float>(POST)[t * 4], DataCopyExtParams{1, 16, 0, 0, 0},
              DataCopyPadExtParams<float>{false, 0, 0, 0.f});
  DataCopy(coeff[16], gm<float>(COMB)[t * 16], 16);
  // The fused HCCS exchange leaves its reduced tile at the start of raw.
  if constexpr (!REDUCED_IN_UB) DataCopy(raw, gm<B>(X)[xo], D);
  DataCopy(raw[D], gm<B>(R)[ro], rows);
  if constexpr (NORMALIZE) DataCopy(raw[5 * D], gm<B>(GAMMA)[lane * D], D);
  fence<HardEvent::MTE2_V>();
  Brcb(scale, coeff, 4, {1, 8});
  Cast(xf, raw, RoundMode::CAST_NONE, (NORMALIZE ? 6 : 5) * D);
  vbar();
#pragma unroll
  for (int j = 0; j < 4; ++j) Mul(dst[j * D], xf, scale[(8 + j) * 8], 64, D / 64, bc);
// The stock A3 HcPost adds the residual paths after multiplying x by post.
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) Mul(p[j * D], xf[(i + 1) * D], scale[(16 + 4 * i + j) * 8], 64, D / 64, bc);
    vbar();
    Add(dst, dst, p, 4 * D);
    vbar();
  }
  Cast(newr, dst, RoundMode::CAST_RINT, 4 * D);
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<B>(NEXT)[ro], newr, rows_out);
  vbar();
  Cast(dst, newr, RoundMode::CAST_NONE, 4 * D);
  vbar();
  if constexpr (STORE_XF) {
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<float>(TMP)[ro], dst, DataCopyParams{4, D / 8, 0, (H - D) / 8});
  }
  Mul(yf, dst, scale, 64, D / 64, bc);
#pragma unroll
  for (int i = 1; i < 4; ++i) {
    vbar();
    MulAddDst(yf, dst[i * D], scale[i * 8], static_cast<uint64_t>(64), D / 64, bc);
  }
  vbar();
  Cast(yb, yf, RoundMode::CAST_RINT, D);
  if constexpr (NORMALIZE) {
    // HcPre returns BF16. Preserve this rounding before RMSNorm.
    vbar();
    Cast(yf, yb, RoundMode::CAST_NONE, D);
    vbar();
    Mul(sq, yf, yf, D);
    vbar();
    WholeReduceSum(rm, sq, 64, D / 64, 1, 1, 8);
    vbar();
    WholeReduceSum(rm[32], rm, D / 64, 1, 1, 1, 1);
    vbar();
    Brcb(rm[64], rm[32], 1, {1, 8});
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<float>(TMP)[idx * 8], rm[64], 8);
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    DataCopy(rm, gm<float>(TMP)[t * S * 8], S * 8);
    fence<HardEvent::MTE2_V>();
    Add(rm[48], rm, rm[16], 16);
    vbar();
    Add(rm[64], rm[48], rm[56], 8);
    vbar();
    Add(rm[64], rm[64], rm[32], 8);
    vbar();
    Muls(rm[64], rm[64], 1.0f / H, 8);
    vbar();
    Adds(rm[64], rm[64], eps, 8);
    Duplicate(rm[72], 1.0f, 8);
    vbar();
    Sqrt(rm[64], rm[64], 8);
    vbar();
    Div(rm[64], rm[72], rm[64], 8);
    vbar();
    Mul(yf, yf, rm[64], 64, D / 64, bc);
    vbar();
    Mul(yf, yf, xf[5 * D], D);
    vbar();
    Cast(yb, yf, RoundMode::CAST_RINT, D);
  }
  fence<HardEvent::V_MTE3>();
  DataCopy(gm<B>(Y)[xo], yb, D);
}
__aicore__ inline void col_norm(LocalTensor<float> m, LocalTensor<float> a, float eps) {
  Add(a[16], m, m[8], 8);
  vbar();
  Add(a[16], a[16], m[16], 8);
  vbar();
  Add(a[16], a[16], m[24], 8);
  vbar();
  Adds(a[16], a[16], eps, 8);
  vbar();
  Div(m, m, a[16], 32, 1, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
  vbar();
}
template <bool First>
__aicore__ inline void row_norm(LocalTensor<float> m, LocalTensor<float> a, float eps) {
  WholeReduceSum(a, m, 4, 4, 1, 1, 1);
  vbar();
  if constexpr (!First) {
    Adds(a, a, eps, 4);
    vbar();
  }
  Brcb(a[32], a, 1, {1, 8});
  vbar();
  Div(m, m, a[32], 32);
  vbar();
  if constexpr (First) {
    Adds(m, m, eps, 32);
    vbar();
  }
}
}  // namespace
