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
#include "ep_wave.h"
#include "mhc_projection.h"
#include "transfer8.h"

#include "fanout8.h"
extern "C" __global__ __aicore__ void ep8Cross(ARGS, GM_ADDR mid, GM_ADDR tags, GM_ADDR wt, GM_ADDR sc, GM_ADDR raw,
                                               GM_ADDR bias, GM_ADDR sm, GM_ADDR idxs, GM_ADDR scores, GM_ADDR shared,
                                               GM_ADDR table, int rows, int mode) {
  constexpr int n = 6;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  int id = GetBlockIdx();
  bool both = mode & 1;
  bool shift = mode & 2;
  int early = mode / 4;

  int ix = id;
  if ASCEND_IS_AIC {
    epdot::project_ep(mid, tags, wt, sc, raw, 0, rows * 6);
  } else {
    SyncAll<false>();
  }
  // Complete the grouped W2 once. Each six-row tile reuses the same
  // 30 HCCS lanes and scratch, with global route indices into W2.
  for (int row = 0; row < rows; row += n) {
    if ASCEND_IS_AIV {
      if (ix < 30) {
        epmerge::ep_sum<6, 6, 5, true>(raw, bias, sm, idxs, tags, scores, x, shared, ix + row * 5, false, rows * 6);
        PipeBarrier<PIPE_ALL>();
        exchange8(table, ix);
      }
    }

    if ASCEND_IS_AIC {
      load_cube_w(w);
      preload_b();
      if (id < G && early > 0) {
        load_part(b, id, 0);
        if (early == 2) load_part(b, id, 1);
      }
    } else {
      if (ix < 5 * n)
        post_collapse<false, true, true>(x, r, pre, post, comb, gamma, nr, y, tmp + n * OFF * sizeof(float), NE, ix);
      else if (ix < 6 * n)
        prepare_gamma(gamma);
    }
    barrier();
    if ASCEND_IS_AIC {
      project<512, true, 1024, true, true>(tmp, n, id);
      if (id < G && early < 2) {
        if (early == 0) load_part(b, id, 0);
        load_part(b, id, 1);
      }
    } else {
      if (ix < 3 * n) prepare_mixer(scale, base, ix / n);
      if (ix >= 5 * n && ix < 6 * n) {
        normalize(y, y, gamma, nullptr, ix - 5 * n, NE, 1, true);
        quantize_y(q, sx, ix - 5 * n, 0);
      }
    }
    barrier();
    if ASCEND_IS_AIC {
      if (id < G) qkv(q, b, out, id, n, true);
    } else {
      if (ix < 3 * n) {
        finish(tmp, scale, base, na, np, nc, n, NE, HE, 20, ix, false, true, true);
        PipeBarrier<PIPE_ALL>();
      }
      int idx = id / 2;
      if (idx < G) {
        if (both) {
          if (idx == G - 1)
            part<64, true>(out, ws, sx, ab, idx, n, id & 1);
          else
            part<96, true>(out, ws, sx, ab, idx, n, id & 1);
        } else if (id & 1) {
          if (idx == G - 1)
            part<64, false>(out, ws, sx, ab, idx, n, 0);
          else
            part<96, false>(out, ws, sx, ab, idx, n, 0);
        } else {
          CrossCoreWaitFlag(8);
        }
      }
    }
    if (row + n < rows) {
      barrier();
      x += n * H * 2;
      r += n * 4 * H * 2;
      pre += n * 4 * 4;
      post += n * 4 * 4;
      comb += n * 16 * 4;
      nr += n * 4 * H * 2;
      y += n * H * 2;
      np += n * 4 * 4;
      nc += n * 16 * 4;
      na += n * 4 * 4;
      q += n * H;
      sx += n * 4;
      out += n * OUT * 4;
      ab += n * OUT * 2;
    }
  }
}
extern "C" void launch_ep8_cross(void* stream, int n, int rounds, int mode, uint8_t** a) {
  ep8Cross<<<20, nullptr, stream>>>(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12],
                                    a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23], a[24],
                                    a[25], a[26], a[27], a[28], a[29], a[30], a[31], n, mode);
}
