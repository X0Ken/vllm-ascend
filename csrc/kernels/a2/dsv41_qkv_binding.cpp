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
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
using U = uint8_t*;
using T = at::Tensor;
extern "C" void launch_dsv41_qkv(void*, U, U, U, U, U, U, U, U, U, U, U, int, int, int, int, int, int, int64_t, int64_t,
                                 int);
U ptr(const T& t) { return reinterpret_cast<U>(t.data_ptr()); }
std::tuple<T, T, T> run(const T& ab, const T& qg, const T& kg, const T& c, const T& s, const T& lut, T cache,
                        const T& xy) {
  const auto n = ab.size(0);
  TORCH_CHECK(n >= 5 && n <= 96);
  for (const auto& x : {ab, qg, kg, cache}) {
    TORCH_CHECK(x.device() == ab.device() && x.scalar_type() == at::kBFloat16);
  }
  TORCH_CHECK(ab.dim() == 2 && ab.size(1) == 1792 && ab.is_contiguous());
  TORCH_CHECK(qg.is_contiguous() && qg.numel() == 1280 && kg.is_contiguous() && kg.numel() == 512);
  for (const auto& x : {c, s}) {
    TORCH_CHECK(x.device() == ab.device() && x.scalar_type() == at::kFloat && x.dim() >= 2 && x.size(0) >= n &&
                x.size(-1) == 64 && x.stride(-1) == 1 && x.stride(0) >= 64 && x.stride(0) <= (1 << 20));
  }
  TORCH_CHECK(lut.device() == ab.device() && lut.scalar_type() == at::kInt && lut.is_contiguous() &&
              lut.numel() == 128);
  TORCH_CHECK(xy.device() == ab.device() && (xy.scalar_type() == at::kInt || xy.scalar_type() == at::kLong) &&
              xy.dim() == 2 && xy.size(0) >= n && xy.size(1) == 2 && xy.stride(1) == 1 && xy.stride(0) >= 2 &&
              xy.stride(0) < 256);
  TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == 512 && cache.stride(3) == 1);
  auto bf = at::empty({n, 1280}, ab.options());
  auto qi = at::empty({n, 1280}, ab.options().dtype(at::kChar));
  auto scale = at::empty({n}, ab.options().dtype(at::kFloat));
  U a = ptr(ab), q = ptr(qg), k = ptr(kg), cx = ptr(c), sx = ptr(s), l = ptr(lut), ca = ptr(cache), m = ptr(xy),
    b = ptr(bf), i = ptr(qi), f = ptr(scale);
  const int cs = c.stride(0), ss = s.stride(0), st = xy.stride(0), np = cache.size(0), block = cache.size(1),
            width = xy.element_size();
  const int64_t ps = cache.stride(0), rs = cache.stride(1);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("dsv41_qkv_norm").SetCustomHandler([=]() -> int {
    launch_dsv41_qkv(stream, a, q, k, cx, sx, l, ca, m, b, i, f, n, cs, ss, st, np, block, ps, rs, width);
    return 0;
  });
  cmd.Run();
  return {bf, qi, scale};
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "dsv41_qkv_norm(Tensor ab,Tensor q_gamma,Tensor k_gamma,Tensor c,Tensor s,Tensor lut,Tensor(a!) cache,Tensor xy) "
      "-> (Tensor,Tensor,Tensor)");
  m.impl("dsv41_qkv_norm", c10::DispatchKey::PrivateUse1, &run);
}

namespace {
extern "C" void launch_dsv41_query_rope(void*, int, int, int, U*);
T query_rope(const T& qi, const T& qs, const T& weights, const T& scales, const T& c, const T& s, const T& lut) {
  TORCH_CHECK(qi.dim() == 2 && qi.size(1) == 1280);
  const auto n = qi.size(0);
  TORCH_CHECK(n >= 5 && n <= 96);
  for (const auto& x : {qi, qs, weights, scales, lut}) {
    TORCH_CHECK(x.device() == qi.device() && x.is_contiguous());
  }
  TORCH_CHECK(qi.scalar_type() == at::kChar && qs.scalar_type() == at::kFloat && qs.numel() == n);
  TORCH_CHECK(weights.scalar_type() == at::kChar && weights.dim() == 2 && weights.size(0) == 8 &&
              weights.size(1) == 512 * 1280);
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.numel() == 4096);
  TORCH_CHECK(lut.scalar_type() == at::kInt && lut.numel() == 128);
  for (const auto& x : {c, s}) {
    TORCH_CHECK(x.device() == qi.device() && x.scalar_type() == at::kFloat && x.dim() >= 2 && x.size(0) >= n &&
                x.size(-1) == 64 && x.stride(-1) == 1 && x.stride(0) >= 64 && x.stride(0) <= (1 << 20));
  }
  auto raw = at::empty({n, 4096}, qi.options().dtype(at::kInt));
  auto y = at::empty({n, 8, 512}, qi.options().dtype(at::kBFloat16));
  const int cs = c.stride(0), ss = s.stride(0);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  U x = ptr(qi), w = ptr(weights), ws = ptr(scales), xs = ptr(qs), cx = ptr(c), sx = ptr(s), l = ptr(lut),
    buf = ptr(raw), out = ptr(y);
  at_npu::native::OpCommand cmd;
  cmd.Name("dsv41_query_rope").SetCustomHandler([=]() -> int {
    U args[] = {x, w, ws, xs, cx, sx, l, buf, out};
    launch_dsv41_query_rope(stream, n, cs, ss, args);
    return 0;
  });
  cmd.Run();
  return y;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def("dsv41_query_rope(Tensor qi,Tensor qs,Tensor weights,Tensor scales,Tensor c,Tensor s,Tensor lut) -> Tensor");
  m.impl("dsv41_query_rope", c10::DispatchKey::PrivateUse1, &query_rope);
}
