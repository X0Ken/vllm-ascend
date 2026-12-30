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
// Three queue submissions retain the shared-expert events from vLLM-Ascend.
// This operator never performs EP communication or modifies the expert map.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/FormatHelper.h>

namespace {
using at::Tensor;
using Ptr = uint8_t*;
using U = uint32_t;
constexpr int H = 5120, I = 2304;
extern "C" void launch_ep8_dispatch(void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, U, U, U);
extern "C" void ep8_project(void*, Ptr, Ptr, Ptr, Ptr, Ptr, U, U, U);
extern "C" void ep8_act(void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, U, U, U, U);
extern "C" void launch_ep8_sum(void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, U, U);

Ptr ptr(const Tensor& a) { return static_cast<Ptr>(a.data_ptr()); }
Ptr arg(const Tensor& x, const Tensor& a, at::ScalarType type, at::IntArrayRef dims, bool baseFormat = true) {
  TORCH_CHECK(a.device() == x.device() && a.is_contiguous() && a.scalar_type() == type);
  TORCH_CHECK(a.sizes() == dims && reinterpret_cast<uintptr_t>(a.data_ptr()) % 32 == 0);
  TORCH_CHECK(at_npu::native::FormatHelper::IsBaseFormatType(a) == baseFormat);
  return ptr(a);
}
auto current(const Tensor& a) {
  auto s = c10_npu::getCurrentNPUStream();
  TORCH_CHECK(s.device_index() == a.device().index());
  return s.stream();
}

std::tuple<Tensor, Tensor, Tensor, Tensor> up(const Tensor& x, const Tensor& ids, const Tensor& w, const Tensor& sc,
                                              const Tensor& bias, int64_t first) {
  int64_t e = w.size(0), t = x.size(0), k = e == 48 ? 6 : 3, m = t * k;
  TORCH_CHECK(x.dim() == 2 && t > 0 && t <= 96 && t % (e == 48 ? 6 : 5) == 0);
  TORCH_CHECK((e == 48 || e == 16) && first >= 0 && first < 8 * e && first % e == 0);

  auto i = arg(x, x, at::kBFloat16, {t, H}), labels = arg(x, ids, at::kInt, {t, k});
  auto weight = arg(x, w, at::kInt, {e, H, 2 * I / 8}, false), scales = arg(x, sc, at::kLong, {e, 2 * I});
  auto b = arg(x, bias, at::kFloat, {e, 2 * I});
  auto idx = at::empty({m}, ids.options()), tags = at::empty_like(idx);
  auto bits = at::empty({m, H}, x.options().dtype(at::kChar));
  auto sx = at::empty({m}, x.options().dtype(at::kFloat));
  auto raw = at::empty({2 * m, 2 * I}, x.options().dtype(at::kHalf));
  auto mid = at::empty({m, I}, bits.options());
  auto sm = at::empty_like(sx);
  auto j = ptr(idx), p = ptr(tags), a = ptr(bits), z = ptr(sx), r = ptr(raw), q = ptr(mid), s = ptr(sm);
  auto stream = current(x);
  at_npu::native::OpCommand cmd;
  cmd.Name("ep8_up").SetCustomHandler([=]() {
    launch_ep8_dispatch(stream, i, labels, a, j, p, z, first, e, t);
    ep8_project(stream, a, p, weight, scales, r, m, e, 0);
    ep8_act(stream, r, p, b, z, q, s, 2 * I, e, m, 1);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  });
  cmd.Run();
  return {mid, sm, idx, tags};
}

Tensor down(const Tensor& mid, const Tensor& tags, const Tensor& w, const Tensor& sc) {
  int64_t e = w.size(0), m = mid.size(0);
  TORCH_CHECK((e == 16 || e == 48) && m > 0 && m <= 576);

  auto x = arg(mid, mid, at::kChar, {m, I}), p = arg(mid, tags, at::kInt, {m});
  auto weight = arg(mid, w, at::kInt, {e, I, H / 8}, false), scales = arg(mid, sc, at::kLong, {e, 1, H});
  auto out = at::empty({2 * m, H}, mid.options().dtype(at::kHalf));
  auto y = ptr(out);
  auto stream = current(mid);
  at_npu::native::OpCommand cmd;
  cmd.Name("ep8_down").SetCustomHandler([=]() {
    ep8_project(stream, x, p, weight, scales, y, m, e, 1);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  });
  cmd.Run();
  return out;
}

Tensor combine(const Tensor& raw, const Tensor& bias, const Tensor& scales, const Tensor& idx, const Tensor& tags,
               const Tensor& weights, const Tensor& extra) {
  int64_t e = bias.size(0), t = extra.size(0), k = e == 48 ? 6 : 3, m = t * k;
  TORCH_CHECK((e == 16 || e == 48) && t > 0 && t <= 96);
  auto x = arg(raw, raw, at::kHalf, {2 * m, H}), b = arg(raw, bias, at::kFloat, {e, H});
  auto s = arg(raw, scales, at::kFloat, {m}), j = arg(raw, idx, at::kInt, {m});
  auto a = arg(raw, tags, at::kInt, {m}), p = arg(raw, weights, at::kFloat, {t, k});
  auto shared = arg(raw, extra, at::kBFloat16, {t, H});
  auto out = at::empty({t, H}, raw.options().dtype(at::kBFloat16));
  auto y = ptr(out);
  auto stream = current(raw);
  at_npu::native::OpCommand cmd;
  cmd.Name("ep8_combine").SetCustomHandler([=]() {
    launch_ep8_sum(stream, x, b, s, j, a, p, y, shared, t, k);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  });
  cmd.Run();
  return out;
}
}  // namespace

extern "C" void launch_wave(void*, uint8_t**, int);

namespace {
Tensor run_wave(const Tensor& mid, const Tensor& tags, const Tensor& w, const Tensor& sc, const Tensor& bias,
                const Tensor& sm, const Tensor& idx, const Tensor& scores, const Tensor& shared) {
  const int64_t rows = shared.size(0);
  TORCH_CHECK(rows >= 6 && rows <= 96 && rows % 6 == 0);
  const int64_t routes = rows * 6;
  auto raw = at::empty({2 * routes, H}, mid.options().dtype(at::kHalf));
  auto result = at::empty({rows, H}, mid.options().dtype(at::kBFloat16));
  std::array<Ptr, 11> args = {arg(mid, mid, at::kChar, {routes, I}),
                              arg(mid, tags, at::kInt, {routes}),
                              arg(mid, w, at::kInt, {48, I, H / 8}, false),
                              arg(mid, sc, at::kLong, {48, 1, H}),
                              ptr(raw),
                              arg(mid, bias, at::kFloat, {48, H}),
                              arg(mid, sm, at::kFloat, {routes}),
                              arg(mid, idx, at::kInt, {routes}),
                              arg(mid, scores, at::kFloat, {rows, 6}),
                              arg(mid, shared, at::kBFloat16, {rows, H}),
                              ptr(result)};
  auto stream = current(mid);
  at_npu::native::OpCommand cmd;
  cmd.Name("dsv41_wave20").SetCustomHandler([=]() mutable {
    launch_wave(stream, args.data(), rows);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  });
  cmd.Run();
  return result;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def("ep8_up(Tensor x,Tensor ids,Tensor w,Tensor sc,Tensor bias,int first) -> (Tensor,Tensor,Tensor,Tensor)");
  m.def("ep8_down(Tensor mid,Tensor tags,Tensor w,Tensor sc) -> Tensor");
  m.def(
      "ep8_combine(Tensor raw,Tensor bias,Tensor scales,Tensor idx,Tensor tags,Tensor weights,Tensor shared) -> "
      "Tensor");
  m.def(
      "ep8_wave(Tensor mid,Tensor tags,Tensor w,Tensor sc,Tensor bias,Tensor sm,Tensor idx,Tensor scores,Tensor "
      "shared) -> Tensor");
  m.impl("ep8_up", c10::DispatchKey::PrivateUse1, &up);
  m.impl("ep8_down", c10::DispatchKey::PrivateUse1, &down);
  m.impl("ep8_combine", c10::DispatchKey::PrivateUse1, &combine);
  m.impl("ep8_wave", c10::DispatchKey::PrivateUse1, &run_wave);
}
