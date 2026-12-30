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
// MSD split produces two signed INT4 rows per INT8 activation.
// NZ weights are laid out as [E, N/64, K, 32 bytes]. No weight repacking.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
using I4 = int4b_t;
constexpr uint32_t A_BYTES = 16 * 5120 / 2;
constexpr uint32_t B_BYTES = 192 * 1024;
constexpr uint32_t SCALE_BYTES = 1024 * sizeof(uint64_t);
constexpr uint32_t AB0_BYTES = 32 * 1024;
constexpr uint32_t C0_BYTES = 64 * 1024;
static_assert((A_BYTES + B_BYTES + SCALE_BYTES) * 2 <= 512 * 1024);

struct Data {
  GlobalTensor<int8_t> x, w;
  GlobalTensor<uint32_t> info;
  GlobalTensor<uint64_t> scale;
  GlobalTensor<half> y;
  TBuf<TPosition::A1> xa;
  TBuf<TPosition::B1> wb;
  TBuf<TPosition::C1> sc;
  TBuf<TPosition::A2> a0;
  TBuf<TPosition::B2> b0;
  TBuf<TPosition::CO1> c0;
  uint32_t task = 0, b_slot = 0, mm_slot = 0;

  __aicore__ inline void init(TPipe& pipe, GM_ADDR xaddr, GM_ADDR tags, GM_ADDR waddr, GM_ADDR scaddr, GM_ADDR yaddr) {
    x.SetGlobalBuffer((__gm__ int8_t*)xaddr);
    w.SetGlobalBuffer((__gm__ int8_t*)waddr);
    info.SetGlobalBuffer((__gm__ uint32_t*)tags);
    scale.SetGlobalBuffer((__gm__ uint64_t*)scaddr);
    y.SetGlobalBuffer((__gm__ half*)yaddr);
    pipe.InitBuffer(xa, A_BYTES * 2);
    pipe.InitBuffer(wb, B_BYTES * 2);
    pipe.InitBuffer(sc, SCALE_BYTES * 2);
    pipe.InitBuffer(a0, AB0_BYTES * 2);
    pipe.InitBuffer(b0, AB0_BYTES * 2);
    pipe.InitBuffer(c0, C0_BYTES * 2);
    for (int i = 0; i < 2; ++i) {
      SetFlag<HardEvent::MTE1_MTE2>(i);
      SetFlag<HardEvent::MTE1_MTE2>(2 + i);
      SetFlag<HardEvent::M_MTE1>(i);
      SetFlag<HardEvent::FIX_M>(i);
      SetFlag<HardEvent::FIX_MTE2>(i);
    }
  }

  __aicore__ inline void end() {
    for (int i = 0; i < 2; ++i) {
      WaitFlag<HardEvent::MTE1_MTE2>(i);
      WaitFlag<HardEvent::MTE1_MTE2>(2 + i);
      WaitFlag<HardEvent::M_MTE1>(i);
      WaitFlag<HardEvent::FIX_M>(i);
      WaitFlag<HardEvent::FIX_MTE2>(i);
    }
  }

  // One transfer handles all column planes of a slice. Lengths/strides are
  // in 32-byte units, so one NZ plane at one K position is one unit.
  template <uint32_t K, uint32_t W, uint32_t SL>
  __aicore__ inline void read_b(uint64_t base, uint32_t part, uint32_t slot, uint32_t schedule) {
    WaitFlag<HardEvent::MTE1_MTE2>(slot);
    auto src = w[base + part * SL * 32];
    if (!(schedule & 1)) src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto dest = wb.Get<int8_t>()[slot * B_BYTES];
    DataCopyParams cp{W / 64, SL, K - SL, 0};
    DataCopy(dest, src, cp);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
  }

  template <uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK>
  __aicore__ inline void product(uint32_t row, uint32_t m, uint32_t eid, uint32_t col, uint32_t schedule) {
    static_assert(N % W == 0 && W % 64 == 0 && K % SL == 0 && SL % VK == 0 && VK % 64 == 0);
    static_assert(W * SL / 2 <= B_BYTES && W * VK / 2 <= AB0_BYTES && 16 * VK / 2 <= AB0_BYTES);
    static_assert(16 * W * sizeof(int32_t) <= C0_BYTES && 16 * K / 2 <= A_BYTES);
    constexpr uint32_t count = K / SL;
    uint32_t side = task++ & 1;
    auto ax = xa.Get<int8_t>()[side * A_BYTES];
    auto sx = sc.Get<uint64_t>()[side * (SCALE_BYTES / 8)];
    auto co = c0.Get<int32_t>()[side * (C0_BYTES / 4)];
    uint32_t channel = eid * N + col;
    uint64_t base = static_cast<uint64_t>(channel) * (K / 2);
    WaitFlag<HardEvent::MTE1_MTE2>(side + 2);
    Nd2NzParams cp{1, static_cast<uint16_t>(m), K / 2, 0, K / 2, 16, 1, 0};
    DataCopy(ax, x[row * (K / 2)], cp);
    WaitFlag<HardEvent::FIX_MTE2>(side);
    DataCopy(sx, scale[channel], DataCopyParams{1, W / 4, 0, 0});
    SetFlag<HardEvent::MTE2_FIX>(side);

    // Start the next read before lifting the current slice to L0.
    // Rotating K is safe for signed INT4 x INT4 with bounded INT32
    // accumulation. Each 5120-wide dot has magnitude <= 327680.
    uint32_t phase = schedule & 4 ? GetBlockIdx() % count : 0;
    read_b<K, W, SL>(base, phase, b_slot, schedule);
    for (uint32_t part = 0; part < count; ++part) {
      uint32_t at = (part + phase) % count;
      uint32_t next = (at + 1) % count;
      if (part + 1 < count && !(schedule & 2)) read_b<K, W, SL>(base, next, b_slot ^ 1, schedule);
      auto bx = wb.Get<int8_t>()[b_slot * B_BYTES].ReinterpretCast<I4>();
      WaitFlag<HardEvent::MTE2_MTE1>(b_slot);
      for (uint32_t step = 0; step < SL; step += VK) {
        WaitFlag<HardEvent::M_MTE1>(mm_slot);
        auto a = a0.Get<I4>()[mm_slot * 2 * AB0_BYTES];
        auto b = b0.Get<I4>()[mm_slot * 2 * AB0_BYTES];
        LoadData2dParams la{0, VK / 64, 1, 0, 0, false, 0};
        LoadData(a, ax.ReinterpretCast<I4>()[(at * SL + step) * 16], la);
        LoadData2dTransposeParams lb{0, W / 64, SL / 64, 3, 0, inc};
#pragma unroll
        for (uint32_t j = 0; j < VK; j += 64) LoadDataWithTranspose(b[j * W], bx[(step + j) * 64], lb);
        SetFlag<HardEvent::MTE1_M>(mm_slot);
        WaitFlag<HardEvent::MTE1_M>(mm_slot);
        if (step == 0 && part == 0) WaitFlag<HardEvent::FIX_M>(side);
        MmadParams mm{};
        mm.m = m;
        mm.n = W;
        mm.k = VK;
        mm.cmatrixInitVal = part == 0 && step == 0;
        Mmad(co, a, b, mm);
        SetFlag<HardEvent::M_MTE1>(mm_slot);
        mm_slot ^= 1;
      }
      SetFlag<HardEvent::MTE1_MTE2>(b_slot);
      b_slot ^= 1;
      if (part + 1 < count && (schedule & 2)) read_b<K, W, SL>(base, next, b_slot, schedule);
    }
    SetFlag<HardEvent::MTE1_MTE2>(side + 2);
    SetFlag<HardEvent::M_FIX>(side);
    WaitFlag<HardEvent::M_FIX>(side);
    WaitFlag<HardEvent::MTE2_FIX>(side);
    FixpipeParamsV220 fp{};
    fp.nSize = W;
    fp.mSize = m;
    fp.srcStride = 16;
    fp.dstStride = N;
    fp.quantPre = QuantMode_t::VDEQF16;
    Fixpipe<half, int32_t, CFG_ROW_MAJOR>(y[row * N + col], co, sx, fp);
    SetFlag<HardEvent::FIX_M>(side);
    SetFlag<HardEvent::FIX_MTE2>(side);
  }

  template <uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK>
  __aicore__ inline void run(uint32_t rows, uint32_t experts, uint32_t schedule) {
    constexpr uint32_t cols = N / W;
    uint32_t cursor = GetBlockIdx();
    uint32_t start = 0;
    while (start < rows) {
      uint32_t entry = info.GetValue(start);
      uint32_t eid = entry >> 8;
      uint32_t size = entry & 255u;
      if (eid >= experts || !size || start + size > rows) break;
      for (uint32_t r = 0; r < size; r += 8) {
        uint32_t m = (size - r < 8 ? size - r : 8) * 2;
        while (cursor < cols) {
          product<K, N, W, SL, VK>(2 * (start + r), m, eid, cursor * W, schedule);
          cursor += 20;
        }
        cursor -= cols;
      }
      start += size;
    }
  }
};
}  // namespace

extern "C" __global__ __aicore__ void ep8_gemm(GM_ADDR x, GM_ADDR tags, GM_ADDR w, GM_ADDR sc, GM_ADDR y, uint32_t rows,
                                               uint32_t experts, uint32_t schedule) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  TPipe pipe;
  Data data;
  data.init(pipe, x, tags, w, sc, y);
  if (experts == 48 && schedule == 0)
    data.run<5120, 4608, 128, 2560, 512>(rows, experts, 0);
  else if (schedule == 0)
    data.run<5120, 4608, 256, 1280, 256>(rows, experts, 2);
  else
    data.run<2304, 5120, 256, 1152, 192>(rows, experts, 2);
  data.end();
}

extern "C" void ep8_project(void* stream, uint8_t* x, uint8_t* info, uint8_t* w, uint8_t* scale, uint8_t* y,
                            uint32_t rows, uint32_t experts, uint32_t down) {
  ep8_gemm<<<20, nullptr, stream>>>(x, info, w, scale, y, rows, experts, down);
}
