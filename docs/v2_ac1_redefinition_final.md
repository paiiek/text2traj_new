# v2 AC-1' Redefinition — Final Verdict on R1' (n=28)

**Date**: 2026-05-06
**Scope**: Phase 4 §5 Step 4 (E3) execution — synthesize 20 truly-held-out prompts, re-eval all three current adapters under the redefined AC-1' gate (`rule_pass ≥ 24/28 AND Wilson lower 95% CI ≥ 0.65`).
**Reference**: `docs/v2_ac1_redefinition_draft.md` (Step 1b draft); `docs/v2_phase4_section5_ralplan.md` Step 4.

## TL;DR

**AC-1' MISSED on all three adapters.** Three adapters are statistically indistinguishable on R1' (all 16/28 = 0.571, Wilson [0.391, 0.735]). The contamination gap on the original 31-prompt eval is **17 percentage points** (run7-D: 0.742 → 0.571). The R1' gate did its job: it exposed that the model's *true* held-out performance is well below the AC-1 threshold and was being inflated by seed contamination on the contaminated full-eval set.

## 1. Setup

### 1.1 R1' construction

R1' (n=28) = original R1 (n=8, hard-coded held-out IDs in `eval/run7_pipeline.sh:77-78`) ∪ R1 expansion (n=20, hand-authored in `tests/fixtures/ood_prompts_r1_expansion.json`).

R1 expansion category split: poet 6 + meta 6 + kr_en 4 + edge 4. Mode split: static 7 / trajectory 13. Direction split: none 7 / lateral 5 / approaching 6 / receding 2.

Authoring criteria (per Step 1b draft §3.1):
- novel vs `tests/fixtures/ood_prompts.json` and not paraphrases of `eval/synth*.jsonl` training pool;
- unambiguous spec (no poet-03-style "weaving" label-questions);
- hand-reviewable in <5 min each.

### 1.2 Eval invocation

`bash eval/run_r1prime.sh` — runs `eval/run_phase6.py` with `--max-new-tokens 1536`, `--fixture-path tests/fixtures/ood_prompts_r1_expansion.json` against each of:
- `train/adapters/run6/final_epoch3` (Phase 3.5 baseline; lenient JSON repair already in `backends/local.py`)
- `train/adapters/run7-A/final_epoch3` (v4 strict, 1008 records)
- `train/adapters/run7-D/final_epoch3` (v5 strict + 90 manual seeds, 1098 records)

Outputs: `eval/results_phase6_<TAG>_r1exp.json` and aggregate `eval/results_phase6_r1prime_summary.json`.

LLM judge deferred — AC-1' rule-side gate fails decisively for all three; spending API budget on LLM rescore would not move the verdict.

## 2. Aggregate results

| adapter | R1 (n=8) | R1exp (n=20) | R1' (n=28) | pass-rate | Wilson 95% CI | AC-1' (≥24/28 ∧ lo≥0.65) |
|---|---|---|---|---:|---|:---:|
| run6 (Phase 3.5)        | 5/8 | 11/20 | **16/28** | 0.571 | [0.391, 0.735] | **FAIL** |
| run7-A (v4 strict)      | 5/8 | 11/20 | **16/28** | 0.571 | [0.391, 0.735] | **FAIL** |
| run7-D (v5 manual seed) | 6/8 | 10/20 | **16/28** | 0.571 | [0.391, 0.735] | **FAIL** |

All three adapters land at *exactly* 16/28 on R1'. The R1 (8) deltas (run7-D's +1 over run6/run7-A) are recovered by R1 expansion (run7-D loses one of run6's passes). **Net: zero discriminative information across data-side interventions on truly-held-out prompts.**

### 2.1 kr_en subset (R1 expansion only, n=4)

| adapter | kr_en pass | rate |
|---|---|---:|
| run6   | 3/4 | 0.75 |
| run7-A | 3/4 | 0.75 |
| run7-D | 3/4 | 0.75 |

All three pass `kren-02/03/04`, all three fail `r1exp-kren-01` ("비가 right side에서 시작해서 점점 머리 위로 와서 쏟아진다"). On R1' kr_en aux gate (≥3/4): all PASS. But this still aggregates to the same 16/28 total rule_pass.

## 3. Per-prompt breakdown (R1 expansion only)

| id | category | spec | run6 | run7-A | run7-D | failure mode |
|---|---|---|---|---|---|---|
| r1exp-poet-01 | poetic | static n=1 | 3.0 ❌ | 10.0 ✅ | 10.0 ✅ | run6 single-kf overshoot |
| r1exp-poet-02 | poetic | static n=1 | 10.0 ✅ | 10.0 ✅ | 10.0 ✅ | — |
| r1exp-poet-03 | poetic | static n=1 | 10.0 ✅ | 10.0 ✅ | 3.0 ❌ | run7-D static-fail |
| r1exp-poet-04 | poetic | static n=1 | 10.0 ✅ | 2.0 ❌ | 2.0 ❌ | v4-strict regression on static |
| r1exp-poet-05 | poetic | lateral 4-10 | 3.0 ❌ | 3.0 ❌ | 3.0 ❌ | single-kf collapse (consistent) |
| r1exp-poet-06 | poetic | lateral 3-8 | 7.0 ✅ | 7.0 ✅ | 7.0 ✅ | — |
| r1exp-meta-01 | metaphor | lateral 3-8 | 7.0 ✅ | 3.0 ❌ | 3.0 ❌ | v4-strict regression (lateral collapse) |
| r1exp-meta-02 | metaphor | approaching 3-8 | ERR (schema) | 6.9 ✅ | 6.9 ✅ | run6 schema-error |
| r1exp-meta-03 | metaphor | receding 2-6 | 9.0 ✅ | ERR (refusal) | ERR (refusal) | model refused to JSON for "hope receding like a tide" |
| r1exp-meta-04 | metaphor | approaching 3-8 | 5.0 ❌ | 5.0 ❌ | 5.0 ❌ | partial: structural OK, dynamic short |
| r1exp-meta-05 | metaphor | lateral 4-10 | 2.0 ❌ | 2.0 ❌ | 2.0 ❌ | single-kf collapse (consistent) |
| r1exp-meta-06 | metaphor | approaching 2-6 | 3.0 ❌ | 3.0 ❌ | 3.0 ❌ | single-kf collapse (consistent) |
| r1exp-kren-01 | kr_en | approaching 3-8 | 2.0 ❌ | 2.0 ❌ | 2.0 ❌ | single-kf collapse (consistent) |
| r1exp-kren-02 | kr_en | approaching 3-8 | 8.0 ✅ | 7.0 ✅ | 7.0 ✅ | — |
| r1exp-kren-03 | kr_en | approaching 3-8 | 9.0 ✅ | 6.0 ✅ | 6.0 ✅ | — |
| r1exp-kren-04 | kr_en | receding 2-6 | 7.0 ✅ | 7.0 ✅ | 7.0 ✅ | — |
| r1exp-edge-01 | edge | static n=1 | 10.0 ✅ | 10.0 ✅ | 10.0 ✅ | — |
| r1exp-edge-02 | edge | lateral 3-8 | 2.0 ❌ | 7.0 ✅ | 7.0 ✅ | run6 single-kf, recovered by v4+ |
| r1exp-edge-03 | edge | static n=1 | 10.0 ✅ | 10.0 ✅ | 10.0 ✅ | — |
| r1exp-edge-04 | edge | static n=1 | 3.0 ❌ | 3.0 ❌ | 3.0 ❌ | static-fail (consistent overshoot) |

**Failure mode tally** (R1 expansion fails, n=9 distinct fail-positions across adapters):
- **single-keyframe collapse on multi-kf trajectory spec**: 4/9 (poet-05, meta-05, meta-06, kren-01) — consistent across all 3 adapters; matches Step 1a dominant mode A.
- **static overshoot** (output >1 kf on static n=1 spec): 1/9 (edge-04 consistent across all 3) + 1 partial (poet-04 on run7-A/D, regression vs run6).
- **partial dynamic shortfall** (structurally OK but dynamic_range or envelope_coherence fails): 1/9 (meta-04).
- **adapter-specific regression** (v4-strict caused new failures): 2/9 (poet-04, meta-01) — direct evidence that v4 strict filtering hurt some held-out prompts even as it helped meta-08 in the contaminated set.
- **model refusal / schema error**: 2/9 (meta-02 on run6, meta-03 on run7-A/D) — output was English prose refusing to generate spatial JSON, or missing `el` field.

## 4. Statistical interpretation

The Step 1b power analysis assumed *true* p ∈ {0.65, 0.85} and concluded n=28 was the minimum to discriminate. Empirically observed p = 0.571, **below the 0.65 FAIL threshold**. The Wilson lower CI [0.391] does not even clear the FAIL bar with confidence, but the point estimate sits decisively below.

| target p | n needed for Wilson lower CI ≥ 0.65 (from draft §2) |
|---|---|
| 0.85 | 28 |
| 0.78 | 60 (marginal) |
| 0.57 | **never** — no n clears 0.65 if true p < 0.65 |

Conclusion: this is not an n-budget problem. It is a model-capability problem, exactly as the draft predicted in §5 R2 ("failure means the model needs to actually improve, not the gate needs to widen further").

## 5. Strategic implications

### 5.1 The contamination thesis is confirmed

run7-D's 0.742 on the contaminated 31-prompt eval is now contextualized:
- 23 of 31 prompts pass on the contaminated eval.
- The 23 passes are concentrated on prompts whose exact text or close paraphrases appear in the synthesizer training pool.
- On 20 truly-novel held-out prompts (R1 expansion), the same adapter scores 10/20 = 0.500.
- Aggregate on 28 truly-novel = 16/28 = 0.571 — a **17 pp drop** from the contaminated number.

The original AC-1 (≥0.80 on the 31-prompt eval) was measuring memorization more than generalization. The R1' gate replaces it with an honest measure.

### 5.2 Data-side levers have hit a wall

run6 → run7-A → run7-D varied data composition (no boost → v4 strict → v5 manual seeds), totaling ~2 GPU-days of training across three adapters. **All three score identically on R1'.** This is strong evidence that further data-side surgery (E1 = `--per-seed-cap 0` global, projected at Step 3, ~5h GPU) will not materially shift the held-out ceiling. The dominant failure mode (single-keyframe collapse on multi-kf trajectory specs, observed in 4 of 9 distinct R1' failures) is a *prior* the model has learned and is robust to data deltas of this scale.

### 5.3 The path forward

Per ralplan §"Decision matrix at Step 1 gate" and §5 of the redefinition draft, the empirical FAIL on R1' triggers user re-engagement on strategic options:

| option | mechanism | evidence-cost | upside | risk |
|---|---|---|---|---|
| **A. Step 5 (E2 — DPO smoke)** | preference-pair fine-tune on existing 97 cached prefs | ~3h GPU + 200-400 LOC | could shift the prior away from single-kf collapse if prefs encode that signal | thin pref count; r6 ADR explicitly framed as infra-only smoke, not AC-closer |
| **B. Step 3 (E1 — global cap removal)** | retrain on uncapped v6 (~1500-1800 records) | ~5h GPU | unlikely to shift held-out (3 adapters identical here) | burns GPU; predicted to not move |
| **C. Backbone scaling** | promote to 7B (Phase 0 escape valve B) | re-do GPU probe + ~12h GPU | only lever with credible upside per Phase 4 §4 closure doc | costs and timeline; OOM risk per Phase 0 |
| **D. Accept lower bar** | redefine AC-1 to honest 0.55–0.60 with R1' as canonical eval; ship as v2-bounded | ~0 cost | candor; honest baseline for v3 | ships product below original target |
| **E. Hybrid (recommended)** | (1) ship R1' as canonical eval; (2) Step 5 DPO smoke as last-mile sweetener; (3) plan v3 around 7B backbone | ~3h GPU + docs | best of B and D without burning new pretrain | requires v3 roadmap commitment |

## 6. Decision required (user gate)

Per ralplan Step 4 gate ("user explicit signoff"), proceeding past this point requires user input. **Recommendation**: **Option E** (hybrid) — close v2 with R1' as the honest canonical eval, run Step 5 DPO smoke as last-mile try, and surface 7B as the v3 plan trigger.

The closure verdict on v2 AC-1 *as originally defined* is **MISSED** — and the R1' evidence shows it would have been MISSED honestly even if more data deltas had been tried, because the underlying ceiling is not a data-volume problem.

## 7. Artifacts

- `tests/fixtures/ood_prompts_r1_expansion.json` — R1 expansion (20 prompts).
- `eval/run_r1prime.sh` — eval pipeline for R1' on N adapters.
- `eval/run_phase6.py` — extended with `--fixture-path` flag (Phase 4 §5 Step 4 patch).
- `eval/results_phase6_run6_r1exp.{json,summary.md}` — run6 R1 expansion eval.
- `eval/results_phase6_run7-A_r1exp.{json,summary.md}` — run7-A R1 expansion eval.
- `eval/results_phase6_run7-D_r1exp.{json,summary.md}` — run7-D R1 expansion eval.
- `eval/results_phase6_r1prime_summary.json` — aggregate R1' summary across 3 adapters.
- `docs/v2_phase4_section5_ralplan.md` — synthesized plan (r8).
- `docs/v2_phase4_section5_judge_audit.md` — Step 1a (r9).
- `docs/v2_ac1_redefinition_draft.md` — Step 1b (r9).
- `docs/v2_ac1_redefinition_final.md` — this document (r10).
