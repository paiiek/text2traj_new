# v2 Phase 4 §4 — run7-D (v5 manual-seed top-up) closure

**Status**: Phase 4 §4 closed. AC-1 MISSED. Held-out (R1) gate PASSED.
**Adapters**: `train/adapters/run7-A/final_epoch3` (v4 strict, 1008), `train/adapters/run7-D/final_epoch3` (v5 strict + 90 manual seeds, 1098).

## Headline numbers

| metric | target | run6 lenient+1536 | **run7-A (v4 strict)** | **run7-D (v5 + manual)** |
|---|---|---:|---:|---:|
| rule_based_pass_rate | ≥ 0.80 | 0.774 | 0.742 | **0.742** |
| kr_en_pass | ≥ 4/6 | 5/6 | 3/6 | **3/6** |
| llm_judge.lower_95_ci | ≥ 6.5 | 5.472 | 4.484 | **4.413** |
| llm_judge.mean | — | — | 5.645 | 5.661 |
| Held-out gate (R1) | ≥ 6/8 | 5/8 | 5/8 (FAIL) | **6/8 (PASS)** |
| AC-1 verdict | — | MISS | **MISS** | **MISS** |

**Wall**: run7-A 338s eval, run7-D 286s eval; train ~5h each on single 2080 Ti.

## Per-id delta (rule_score)

Sorted by `Δ run7-D − run6`, only rows with motion or persistent failure:

| id | category | run6 | 7-A | **7-D** | ΔD-A | ΔD-r6 | note |
|---|---|---:|---:|---:|---:|---:|---|
| ood-meta-08 | metaphor | 4.00 | 9.00 | **9.00** | 0 | **+5.00** | manual seeds C-2 hit |
| ood-long-02 | long | 4.00 | 7.00 | **9.00** | +2.00 | **+5.00** | held-out recovery |
| ood-long-03 | long | 7.33 | 8.33 | **9.00** | +0.67 | +1.67 | |
| ood-kren-02 | kr_en | 8.00 | 9.00 | **9.00** | 0 | +1.00 | |
| ood-kren-03 | kr_en | 8.00 | 8.00 | **9.00** | +1.00 | +1.00 | |
| ood-edge-04 | edge | 10.00 | 3.00 | **10.00** | **+7.00** | 0 | held-out recovery vs 7-A |
| ood-long-06 | long | 10.00 | 6.00 | **10.00** | +4.00 | 0 | recovery |
| ood-meta-02 | metaphor | 8.00 | 6.00 | **8.00** | +2.00 | 0 | |
| ood-long-05 | long | 9.00 | 8.00 | **8.50** | +0.50 | -0.50 | |
| ood-meta-03 | metaphor | 7.00 | 7.00 | **6.00** | -1.00 | -1.00 | |
| ood-long-01 | long | 10.00 | 9.00 | **9.00** | 0 | -1.00 | |
| ood-long-04 | long | 9.00 | 9.00 | **5.00** | **-4.00** | -4.00 | new D regression |
| ood-kren-05 | kr_en | 9.00 | 6.00 | **6.00** | 0 | **-3.00** | strict-filter regression |
| ood-kren-06 | kr_en | 9.00 | 3.00 | **3.00** | 0 | **-6.00** | strict-filter regression |
| ood-kren-04 | kr_en | 10.00 | 3.00 | **3.00** | 0 | **-7.00** | strict-filter regression |
| ood-meta-05 | metaphor (held) | 2.00 | 2.00 | **2.00** | 0 | 0 | persistent (LLM judge said low at run6 too) |
| ood-meta-07 | metaphor | 2.00 | 2.00 | **2.00** | 0 | 0 | RC1 unfixed |
| ood-poet-03 | poetic | 2.00 | 2.00 | **2.00** | 0 | 0 | RC4 manual seeds didn't help |
| ood-kren-01 | kr_en | 0.00 | 0.00 | **0.00** | 0 | 0 | RC3 wrap collapse |
| ood-edge-03 | edge | 3.00 | 3.00 | **3.00** | 0 | 0 | RC2 unfixed |

(Rows with all three at 8–10 and identical, omitted: edge-01/02/05, kren-02 already shown,
poet-01/02/04/05/06, meta-01/04/06.)

## Two distinct effects v4 strict caused

1. **Quality lift on metaphor** — meta-08 jumped 4→9 (run6→7-A) and persisted in 7-D.
   Confirms RC1 (label-spec mismatch) was real for meta-08; the 66→27-record cut
   removed enough bad labels for the model to learn the spec.
2. **Quantity loss on kr_en** — kren-04/05/06 all collapsed 9–10 → 3–6.
   v4 audit cut kr_en 358 → 250 (-30%) by capping per-seed at 50; the four
   *non-failing* kr_en seeds (kren-03/04/05/06) had 70–72 clean labels each
   and lost their over-coverage. The model lost density in exactly the seeds
   that were already passing.

The strict-filter therefore had **mixed sign**: net 0 on rule_pass, net 0 on
held-out (5→5 on 7-A) until v5 manual seeds added the +1 (edge-04 → 7-D 6/8).

## v5 manual seeds: targeted fix that mostly missed

`eval/manual_seeds.py` added 90 records (poet-03 +30, meta-07 +30, meta-08 +30)
based on rule-based gold trajectories. Effect:

| target | run6 | 7-A | 7-D | manual-seed verdict |
|---|---:|---:|---:|---|
| meta-07 (RC1) | 2 | 2 | 2 | **no effect** — model learned the manual seeds verbatim, fails on inference geometry |
| meta-08 (RC2) | 4 | 9 | 9 | already fixed by 7-A; manual seeds redundant |
| poet-03 (RC4) | 2 | 2 | 2 | **no effect** — 11 + 30 = 41 records still under-supplied for the static-multi-keyframe distinction |

Net: 7-D is 7-A + edge-04 recovery (held-out) + long-02 recovery (held-out) +
long-04 regression. The manual-seed direction did not move the targeted prompts.

## Persistent failure cluster (5 prompts)

| id | RC | run6 | 7-D | nature | next move candidate |
|---|---|---:|---:|---|---|
| meta-05 (held-out) | (new) | 2 | 2 | held-out, never trained on | DPO or seed expansion |
| meta-07 | RC1 | 2 | 2 | strict filter + manual seeds both ineffective | rule-judge audit (is the prompt itself contradictory?) |
| poet-03 | RC4 | 2 | 2 | 41 records still too few | aggressive top-up (≥80) or DPO |
| kren-01 | RC3 | 0 | 0 | model wraps az: −π → +π; LLM judge gave 9.0 at run6 | post-process az-clamp OR rule-judge audit |
| edge-03 | RC2 | 3 | 3 | label disagreement (az_range std=1.88) | label clustering or DPO |

## Held-out gate (R1) interpretation

run7-D is the first adapter to clear the contamination gate (6/8 vs run6 5/8,
run7-A 5/8). The R1 gate was added in r6 because 25/31 OOD prompts were
training seeds; passing it means generalization improved on the truly-unseen
8 prompts. **This is the only metric where v4+manual produced a clean win.**

## Decision

AC-1 missed under the original definition (rule_pass ≥ 0.80 on the full 31
prompts). Three escalation paths to compare in the next ralplan:

- **E1 — kr_en restoration**: rebuild v6 with strict filter but exempt kr_en
  per-seed cap (or raise to 70). Single-variable test of "did v4 over-cut
  kr_en cause the regression?" Cost: $0, ~5h GPU. Run8.
- **E2 — DPO smoke (Option C, ADR-armed escape valve)**: pairwise preferences
  from `eval/cache_llm_judge.jsonl` (97 records). Targets coherence-bound
  prompts (meta-07, poet-03). Cost: $0, ~3h GPU.
- **E3 — AC-1 redefinition on held-out**: argue contamination invalidates the
  full-31 gate and that R1 (≥6/8 held-out) is the honest AC. Already passing
  on 7-D. Cost: $0, docs-only, but requires user buy-in.
- **E4 — Rule-judge audit**: kren-01 LLM=9.0 vs rule=0 at run6 suggests rule
  judge wraps may be over-strict; meta-07 may be self-contradictory. Audit
  before more GPU spend. Cost: $0, ~1h.

Recommended sequence: E4 → (E1 or E2 based on E4 outcome) → re-eval. E3 stays
as fallback if E1+E2 also miss.
