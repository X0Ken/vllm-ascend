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
// Paged BF16 window attention with an optional compressed prefix.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <climits>

extern "C" void paged_window(void*, int, int, int, int, int, int, int, uint8_t**);
extern "C" void paged_prefix(void*, int, int, int, int, int, int, int, int, uint8_t**);
extern "C" void paged_sparse(void*, int, int, int, int, int, int, int, uint8_t**);
extern "C" void gather_selected_keys(void*, int, int, int, int, int, uint8_t**);
namespace {
using T = at::Tensor;
std::tuple<T, std::optional<T>> group(const T& q, const T& kv, const T& sink, const T& seq, const T& pages,
                                      const std::optional<T>& cmp, const std::optional<T>& cmp_pages, int64_t ratio,
                                      const std::optional<T>& indices, const std::optional<T>& lengths,
                                      const std::optional<T>& cos, const std::optional<T>& sin,
                                      const std::optional<T>& lut, const std::optional<T>& previous) {
  const int64_t tokens = q.size(0);
  const auto batch = seq.numel();
  TORCH_CHECK(batch >= 1 && batch <= 16);
  const int width = tokens / batch;
  TORCH_CHECK(tokens == width * batch && (width == 5 || width == 6) && q.sizes() == at::IntArrayRef({tokens, 8, 512}));
  TORCH_CHECK(kv.dim() == 4 && kv.size(0) > 0 && kv.size(0) <= INT_MAX / 128 && kv.size(1) == 128 && kv.size(2) == 1 &&
              kv.size(3) == 512 && kv.device() == q.device() && kv.scalar_type() == at::kBFloat16 &&
              kv.stride(3) == 1 && kv.stride(1) == 512 && kv.stride(0) >= 65536 && kv.stride(0) <= INT_MAX &&
              kv.stride(0) % 16 == 0);
  TORCH_CHECK(sink.sizes() == at::IntArrayRef({8}));
  TORCH_CHECK(pages.dim() == 2 && pages.size(0) == batch && pages.size(1) > 0 && pages.size(1) <= INT_MAX / 128);
  auto checked = [&](const T& z, at::ScalarType dtype) {
    TORCH_CHECK(z.device() == q.device() && z.scalar_type() == dtype && z.is_contiguous());
    return static_cast<uint8_t*>(z.data_ptr());
  };
  TORCH_CHECK(cmp.has_value() == cmp_pages.has_value() && (ratio != 0) == cmp.has_value());
  const int maxRows = ratio ? 512 : 160;
  auto score = at::empty({tokens, 2, 8, maxRows}, q.options().dtype(at::kFloat));
  auto prob = at::empty({tokens, 2, 8, maxRows}, q.options());
  auto pv = at::empty({tokens, 2, 8, 512}, q.options().dtype(at::kFloat));
  auto out = at::empty(q.sizes(), q.options());
  std::array<uint8_t*, 17> args = {
      checked(q, at::kBFloat16), static_cast<uint8_t*>(kv.data_ptr()), checked(sink, at::kFloat),
      checked(seq, at::kInt),    checked(score, at::kFloat),           checked(prob, at::kBFloat16),
      checked(pv, at::kFloat),   checked(out, at::kBFloat16),          checked(pages, at::kInt)};
  TORCH_CHECK(reinterpret_cast<uintptr_t>(args[0]) % 32 == 0 && reinterpret_cast<uintptr_t>(args[1]) % 32 == 0);
  const int capacity = pages.size(1) * 128, physical = kv.size(0), windowStride = kv.stride(0);
  int cpages = 0, stride = 0;
  if (ratio) {
    TORCH_CHECK(width == 6 && (batch == 1 || indices.has_value()) && (ratio == 1 || ratio == 2));
    const auto& z = *cmp;
    TORCH_CHECK(z.dim() == 4 && z.size(0) > 0 && z.size(0) <= INT_MAX / 128 && z.size(1) == 128 / ratio &&
                z.size(2) == 1 && z.size(3) == 512 && z.stride(3) == 1 && z.stride(1) == 512 &&
                z.stride(0) >= 512 * 128 / ratio && z.stride(0) <= INT_MAX && z.stride(0) % 16 == 0 &&
                z.device() == q.device() && z.scalar_type() == at::kBFloat16);
    TORCH_CHECK(cmp_pages->dim() == 2 && cmp_pages->size(0) == batch && cmp_pages->size(1) >= pages.size(1) &&
                (batch == 1 || cmp_pages->size(1) == pages.size(1)));
    cpages = z.size(0);
    stride = z.stride(0);
    args[9] = static_cast<uint8_t*>(z.data_ptr());
    args[10] = checked(*cmp_pages, at::kInt);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(args[9]) % 32 == 0);
  }
  const bool sparse = indices.has_value();
  TORCH_CHECK(cos && sparse == lengths.has_value());
  TORCH_CHECK(sparse || !previous);
  T gathered;
  if (sparse) {
    TORCH_CHECK(ratio != 0 && capacity <= 131072 && indices->sizes() == at::IntArrayRef({tokens, 512}) &&
                lengths->numel() == tokens);
    args[11] = checked(*indices, at::kInt);
    if (previous) {
      TORCH_CHECK(previous->sizes() == at::IntArrayRef({tokens, 512, 512}));
      args[12] = checked(*previous, at::kBFloat16);
      TORCH_CHECK(reinterpret_cast<uintptr_t>(args[12]) % 32 == 0);
      args[11] = nullptr;  // Reuse only the selected keys. Scores and SWA are per layer.
    } else {
      gathered = at::empty({tokens, 512, 512}, q.options());
      args[12] = static_cast<uint8_t*>(gathered.data_ptr());
    }
    args[13] = checked(*lengths, at::kInt);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(args[11]) % 32 == 0);
  }
  int cs = 0, ss = 0;
  TORCH_CHECK(cos.has_value() == sin.has_value() && sin.has_value() == lut.has_value());
  if (cos) {
    auto trig = [&](const T& x) {
      TORCH_CHECK(x.device() == q.device() && x.scalar_type() == at::kFloat && x.dim() >= 2 && x.size(0) == tokens &&
                  x.size(-1) == 64 && x.stride(-1) == 1 && x.numel() == tokens * 64 && x.stride(0) >= 64 &&
                  x.stride(0) <= 1048576 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0);
      return static_cast<uint8_t*>(x.data_ptr());
    };
    args[14] = trig(*cos);
    args[15] = trig(*sin);
    cs = cos->stride(0);
    ss = sin->stride(0);
    TORCH_CHECK(lut->numel() == 128 && reinterpret_cast<uintptr_t>(lut->data_ptr()) % 32 == 0);
    args[16] = checked(*lut, at::kInt);
  }
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name(sparse  ? "PagedSparseAttention"
           : ratio ? "PagedPrefixAttention"
                   : "PagedWindowAttention")
      .SetCustomHandler([=]() {
        auto ptrs = args;
        if (sparse) {
          if (ptrs[11]) gather_selected_keys(stream, tokens, ratio, capacity, cpages, stride, ptrs.data());
          paged_sparse(stream, tokens, ratio, capacity, physical, windowStride, cs, ss, ptrs.data());
        } else if (ratio) {
          paged_prefix(stream, ratio, capacity, physical, windowStride, cpages, stride, cs, ss, ptrs.data());
        } else
          paged_window(stream, tokens, width, capacity, physical, windowStride, cs, ss, ptrs.data());
        return 0;
      });
  cmd.Run();
  return {out, gathered.defined() ? std::optional<T>(gathered) : std::nullopt};
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "paged_decode_attention(Tensor q, Tensor kv, Tensor sink, Tensor seq, Tensor pages, Tensor? cmp, Tensor? "
      "cmp_pages, int ratio, Tensor? indices, Tensor? lengths, Tensor? cos=None, Tensor? sin=None, Tensor? lut=None, "
      "Tensor? previous=None) -> (Tensor, Tensor?)");
  m.impl("paged_decode_attention", c10::DispatchKey::PrivateUse1, &group);
}
