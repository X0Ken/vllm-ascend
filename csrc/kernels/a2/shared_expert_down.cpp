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
#include "decode_tile.h"
#include "shared_expert.h"

namespace {
template <int W>
__aicore__ inline void vector(GM_ADDR raw, GM_ADDR ws, GM_ADDR xs, GM_ADDR dst, int col, int t, int sub,
                              int signal = 8) {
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
  DataCopy(wb, gm<B>(ws)[col], W);
  DataCopyPad(sf, gm<float>(xs)[r0], DataCopyExtParams{1, static_cast<uint32_t>(4 * rows), 0, 0, 0},
              DataCopyPadExtParams<float>{true, 0, static_cast<uint8_t>(8 - rows), 0.f});
  sync1<HardEvent::MTE2_V>();
  Brcb(sf[64], sf, 1, {1, 8});
  for (int j = 0; j < rows; j++) {
    Cast(sc[j * W], wb, RoundMode::CAST_NONE, W);
  }
  vb();
  CrossCoreWaitFlag(signal);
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
  sync1<HardEvent::V_MTE3>();
  DataCopy(gm<B>(dst)[r0 * N + col], yb, DataCopyParams{rows, W / 16, 0, (N - W) / 16});
}
}  // namespace

extern "C" __global__ __aicore__ void shared_expert_down(GM_ADDR x, GM_ADDR w, GM_ADDR ws, GM_ADDR xs, GM_ADDR raw,
                                                         GM_ADDR y, int t) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  const auto tile = DecodeTile::get<20>(t);
  const int id = tile.stripe, start = tile.start;
  t = tile.rows;
  x += start * 288;
  xs += start * sizeof(float);
  raw += start * N * sizeof(int32_t);
  y += start * N * sizeof(B);
  if ASCEND_IS_AIC {
    cube<288, 5120, 256, 96, 96>(x, w, raw, id * 256, t);
  } else {
    vector<256>(raw, ws, xs, y, id / 2 * 256, t, id % 2);
  }
}

extern "C" void launch_shared_expert_down(void* stream, uint8_t* x, uint8_t* w, uint8_t* ws, uint8_t* xs, uint8_t* raw,
                                          uint8_t* y, int rows) {
  shared_expert_down<<<20 * ((rows + 15) / 16), nullptr, stream>>>(x, w, ws, xs, raw, y, rows);
}
