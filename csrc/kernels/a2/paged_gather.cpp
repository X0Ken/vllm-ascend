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
constexpr int AttentionRows = 512;
#include "paged_attention.h"
// Match physical address order within each two-key DMA of the native
// sparse attention implementation. Keep terminal and padded pairs in
// logical order. The order affects rounding of BF16 attention outputs.
template <int Ratio, int C>
__aicore__ inline void gatherKeysImpl(GM_ADDR keys, GM_ADDR indices, GM_ADDR ct, GM_ADDR result, GM_ADDR seq,
                                      GM_ADDR counts, int cap, int physical, int stride) {
  TPipe pipe;
  static_assert(C % 6 == 0);
  constexpr int Per = C / 6, W = (512 + 8 * Per - 1) / (8 * Per) * 8, P = 128 / Ratio;
  static_assert(W <= 128);
  int query = GetBlockIdx() / Per;
  int begin = (GetBlockIdx() % Per) * W;
  int start = query * 512 + begin;
  int request = query / 6;
  ct += request * (cap / 128) * sizeof(int32_t);
  int total = gm<int32_t>(seq).GetValue(request);
  if (total < 6 || total > cap) total = 6;
  int end = (total - 5 + query % 6) / Ratio;
  int valid = gm<int32_t>(counts).GetValue(query);
  if (valid <= begin || valid > 512 || valid > end) return;
  int len = valid - begin;
  if (len > W) len = W;
  auto ids = ub<int32_t>(0, W);
  // Reserve a full 128K-token page row without overlapping the gathered BF16 keys.
  constexpr int PageCount = 1024;
  auto pages = ub<int32_t>(512, PageCount);
  auto data = ub<B>(512 + PageCount * sizeof(int32_t), W * 512);
  DataCopy(ids, gm<int32_t>(indices)[start], (len + 7) & ~7);
  DataCopyPad(pages, gm<int32_t>(ct), DataCopyExtParams{1, (uint32_t)(cap / 128 * 4), 0, 0, 0},
              DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
  fence<HardEvent::MTE2_S>();
  auto src = gm<B>(keys);
#pragma unroll 4
  for (int j = 0; j + 1 < len; j += 2) {
    unsigned x = ids.GetValue(j), y = ids.GetValue(j + 1);
    unsigned i0 = x < cap / Ratio ? x : 0, i1 = y < cap / Ratio ? y : 0;
    unsigned p0 = pages.GetValue(i0 / P), p1 = pages.GetValue(i1 / P);
    if (p0 >= physical) p0 = 0;
    if (p1 >= physical) p1 = 0;
    int64_t a = int64_t(p0) * stride + (i0 % P) * 512, b = int64_t(p1) * stride + (i1 % P) * 512;
    // CANN uses separate reads when its byte stride is outside
    // [0, INT32_MAX). A BF16 key occupies 512 elements.
    constexpr int64_t MaxDelta = 512 + (2147483647LL - 1) / sizeof(B);
    bool ordered = ((a > b) & (a - b <= MaxDelta) & (x < end - 1) & (y < end - 1) & (end > 0));
    int64_t left = ordered ? b : a;
    int64_t right = ordered ? a : b;
    DataCopy(data[j * 512], src[left], 512);
    DataCopy(data[(j + 1) * 512], src[right], 512);
  }
  if (len & 1) {
    unsigned x = ids.GetValue(len - 1);
    if (x >= cap / Ratio) x = 0;
    unsigned p = pages.GetValue(x / P);
    if (p >= physical) p = 0;
    DataCopy(data[(len - 1) * 512], src[int64_t(p) * stride + (x % P) * 512], 512);
  }
  fence<HardEvent::MTE2_MTE3>();
  DataCopy(gm<B>(result)[start * 512], data, len * 512);
}

extern "C" __global__ __aicore__ void gatherSelectedKeys(GM_ADDR keys, GM_ADDR indices, GM_ADDR ct, GM_ADDR result,
                                                         GM_ADDR seq, GM_ADDR counts, int cap, int physical, int stride,
                                                         int ratio) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (ratio == 1)
    gatherKeysImpl<1, 36>(keys, indices, ct, result, seq, counts, cap, physical, stride);
  else
    gatherKeysImpl<2, 36>(keys, indices, ct, result, seq, counts, cap, physical, stride);
}
extern "C" void gather_selected_keys(void* stream, int tokens, int ratio, int capacity, int cpages, int stride,
                                     uint8_t** a) {
  gatherSelectedKeys<<<tokens * 6, nullptr, stream>>>(a[9], a[11], a[10], a[12], a[3], a[13], capacity, cpages, stride,
                                                      ratio);
}
