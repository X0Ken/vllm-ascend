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
// One shifted mHC boundary plus the projection that consumes its BF16 output.
#include <torch/library.h>
#include "tp_window.h"
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <vector>
using T = at::Tensor;
using U = uint8_t*;

extern "C" void roll_piece(void*, int, int, int, U*);

extern "C" void launch_gate(void*, int, int, U*);

extern "C" void launch_ep8_cross(void*, int, int, int, U*);
namespace {
std::vector<T> project(const at::TensorList x, const T& packed, const std::optional<T>& ws,
                       const c10::optional<c10::intrusive_ptr<TpWindow>>& window) {
  const bool cross = window.has_value() && ws.has_value();
  const bool wo = window.has_value() && !ws.has_value();
  TORCH_CHECK(x.size() == (cross ? 18 : wo ? 10 : 9) && x[0].dim() == 2);
  const int n = x[0].size(0);
  TORCH_CHECK(n == 5 || n == 6 || (cross && n > 6 && n <= 96 && n % 6 == 0));
  const int width = n == 6 ? 384 : 128;
  std::array<U, 32> args{};
  auto check = [&](int pos, const T& v, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(v.device() == x[0].device() && v.is_contiguous() && v.scalar_type() == dtype && v.sizes() == shape &&
                    reinterpret_cast<uintptr_t>(v.data_ptr()) % 32 == 0,
                "bad boundary tensor ", pos, " ", v.sizes(), " ", v.dtype());
    args[pos] = static_cast<U>(v.data_ptr());
  };
  check(0, x[0], at::kBFloat16, {n, wo ? 1024 : 5120});
  if (wo) check(17, x[9], at::kBFloat16, {1024 * 5120});
  check(1, x[1], at::kBFloat16, {n, 4, 5120});
  check(2, x[2], at::kFloat, {n, 4});
  check(3, x[3], at::kFloat, {n, 4});
  check(4, x[4], at::kFloat, {n, 4, 4});
  check(5, x[5], at::kFloat, {24, 20480});
  check(6, x[6], at::kFloat, {3});
  check(7, x[7], at::kFloat, {24});
  check(8, x[8], at::kBFloat16, {5120});
  std::vector<T> out;
  for (int i : {1, 0, 3, 4, 2}) {
    const auto pos = 9 + out.size();
    out.emplace_back(i == 0 && wo ? at::empty({n, 5120}, x[0].options()) : at::empty_like(x[i]));
    args[pos] = static_cast<U>(out.back().data_ptr());
  }
  auto alloc = [&](int pos, at::ScalarType dtype, at::IntArrayRef shape) {
    auto v = at::empty(shape, x[0].options().dtype(dtype));
    args[pos] = static_cast<U>(v.data_ptr());
    return v;
  };
  auto scratch = alloc(14, at::kFloat, {n * (20480 + 20 * 32) + 20 * 256});
  T raw;
  bool qa = ws.has_value();
  if (qa) {
    out.push_back(alloc(15, at::kChar, {n, 5120}));
    out.push_back(alloc(16, at::kFloat, {n}));
    check(17, packed, at::kChar, {19, 160, 96, 32});
    raw = alloc(18, at::kInt, {n, 1792});
    check(19, *ws, at::kBFloat16, {1792});
    out.push_back(alloc(20, at::kBFloat16, {n, 1792}));
  } else {
    check(15, packed, at::kBFloat16, {width / 32, 320, 32, 16});
    out.push_back(alloc(16, at::kFloat, {n, width}));
  }
  T epraw;
  if (cross) {
    TORCH_CHECK(qa);
    check(21, x[9], at::kChar, {n * 6, 2304});
    check(22, x[10], at::kInt, {n * 6});
    check(23, x[11], at::kInt, {48, 2304, 640});
    check(24, x[12], at::kLong, {48, 1, 5120});
    epraw = alloc(25, at::kHalf, {n * 12, 5120});
    check(26, x[13], at::kFloat, {48, 5120});
    check(27, x[14], at::kFloat, {n * 6});
    check(28, x[15], at::kInt, {n * 6});
    check(29, x[16], at::kFloat, {n, 6});
    check(30, x[17], at::kBFloat16, {n, 5120});
  }
  if (window) {
    TORCH_CHECK(n == 6 || cross);
    check(31, (*window)->table(), at::kLong, {9});
  }
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name(cross ? "ep8_cross"
           : qa  ? "mhc_qkv"
                 : "mhc_gate")
      .SetCustomHandler([=]() mutable {
        if (cross)
          launch_ep8_cross(stream, n, 1, 7, args.data());
        else if (qa)
          roll_piece(stream, n, 1, 7, args.data());
        else
          launch_gate(stream, n, width, args.data());
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
      });
  cmd.Run();
  return out;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.class_<TpWindow>("TpWindow")
      .def(torch::init<int64_t>())
      .def("local_pid", &TpWindow::localPid)
      .def("export_key", &TpWindow::exportKey)
      .def("connect", &TpWindow::connect)
      .def("disconnect", &TpWindow::disconnect)
      .def("close", &TpWindow::close);
  m.def(
      "mhc_project(Tensor[] input, Tensor packed, Tensor? weight_scale, __torch__.torch.classes._C_ascend.TpWindow? "
      "window=None) -> Tensor[]");
  m.impl("mhc_project", c10::DispatchKey::PrivateUse1, &project);
}
