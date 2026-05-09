# v2 Phase 4 §5 Step 2 (Option E') — run10 (E1 falsification) Closure

**Date**: 2026-05-10
**Plan reference**: `.omc/plans/claude-text2traj-v2-plan.md` r11 → §5 Option E' Step 2.
**Predecessors**: `docs/v2_phase4_section5_step1_run9_closure.md` (Step 1/v6 multi-kf gate FAIL 2/7), `docs/v2_phase4_section5_ralplan.md` (architect/critic synthesis).

## TL;DR

**Step 2 verdict: AC-1' MISS, H-Step2 supported (gate 2/7 FAIL, n=12/20 = 0.600, Wilson LCB exact = 0.387).** The joint policy `(--per-seed-cap 0) ∧ (¬kr_en carve-out)` did **not** unlock the held-out ceiling beyond run9 — confirming the joint policy `(cap=0 ∧ ¬kren-carveout)` does not move the 5 unrecovered prompts. Worse, aggregate **regressed** -10pp from run9 (0.700 → 0.600) via two new failures on poet-03 (10→3) and meta-04 (6→2), with zero kf_count movement on the 3 single-kf-collapse prompts (meta-05/meta-06/kren-01 all still kf_count=1). Per matrix row-3, Step 3 routes to **model-side track** (LoRA rank/lr ablation, or v3 backbone ADR).

> **Interpretive limit**: run10 falsifies the **JOINT** policy `(--per-seed-cap 0) ∧ (¬kr_en carve-out)` as a unit. A null result does NOT falsify either knob in isolation, and does NOT generalize to "data-side exhausted" broadly — Step 1 already showed `cap=4 + carveout` was insufficient; Step 2 only tests the joint relaxation `cap=0 ∧ ¬carveout`.

## 1. Setup

### 1.1 Training data — v7 composition

- **v7_dedup** = `dedup(v3, --per-seed-cap 0, --no-kren-carveout)` = **1319 records** (+311 vs v4 strict 1008; cap=0 unlocks +257, kr_en wrap-margin guard removed unlocks +54).
- **v7** = `v7_dedup ∪ manual_seeds(90) ∪ multi_kf_seeds(152)` = **1561 records** (+311 vs v6 = 1250).
- TRUE-dup `(seed_id, prompt, assistant)` tuples = 135 (multi_kf/manual ∩ dedup natural overlap; learning noise scale).
- kr_en lateral per-seed delta vs v4:
  - `ood-kren-01`: 50 → 72 (+22)
  - `ood-kren-03`: 50 → 70 (+20)
  - `ood-kren-04/05/06`: 50 → 54 (+4 each)
- Composer: `python -m eval.dedup_train_data --per-seed-cap 0 --no-kren-carveout` + `cat` union, audit JSON `eval/train_data_v7_audit.json`.

### 1.2 SFT — run10

- Launcher: `CUDA_VISIBLE_DEVICES=<n> bash train/run7_launch_single.sh run10 eval/train_data_v7.jsonl`.
- Config: Qwen2.5-3B-Instruct + QLoRA, 3 epochs, lr=1e-4, single GPU, batch=1, grad_accum=8, save_steps=50, seed=42 (apples-to-apples vs run9, single-variable delta = data only).
- Final adapter: `train/adapters/run10/final_epoch3` (saved 2026-05-09 21:52, 14.7 MB safetensors).
- Total steps: **585**. Final epoch3 train/loss: **1.39234**. Step-50 train/loss: **3.2254** (off [1.30, 2.50] heuristic band — see §3.1; observed-fact stance per plan R3). W&B: `https://wandb.ai/paik402/claude-text2traj/runs/5emsim6e` (run id `5emsim6e`, run name `run10-single-gpu`).

### 1.3 Eval — R1' (n=20 expansion)

- `bash eval/run_r1prime_run9.sh run10` → `eval/results_phase6_run10_r1exp.{json,summary.md}` (wall=173.0s, 2026-05-10).
- `eval/run_phase6.py` with `--max-new-tokens 1536`, fixture `tests/fixtures/ood_prompts_r1_expansion.json`.
- Greedy (`do_sample=False`), `CUDA_VISIBLE_DEVICES=0`.
- Env-pin (apples-to-apples vs run9 May 6 → run10 May 10 drift gap, plan task 1.5): `eval/env_run10_r1exp.txt` — `transformers==5.2.0`, `peft==0.18.1`, `torch==2.6.0+cu124`, `accelerate==1.12.0`, `bitsandbytes==0.49.2`. (No comparable run9-era pin file on disk; this captures the May 10 baseline for forward comparability.)

## 2. Aggregate results

| run | dataset | pass_rate (n=20) | Wilson LCB 95% (exact) | kr_en (n=4) | gate (≥3/7) | AC-1 (≥0.8) |
|---|---|---:|---:|---:|:---:|:---:|
| run6   | v3 (1488)         | 0.550 | 0.345 | 3/4 | — | FAIL |
| run7-A | v4 (1008)         | 0.550 | 0.345 | 3/4 | — | FAIL |
| run7-D | v5 (1098)         | 0.500 | 0.299 | 3/4 | — | FAIL |
| run9   | v6 (1250)         | 0.700 | 0.481 | 3/4 | 2/7 — FAIL | FAIL |
| **run10** | **v7 (1561)** | **0.600** | **0.387** | **3/4** | **2/7 — FAIL** | **FAIL** |

(Wilson LCB recomputed via exact interval per plan F2/R4; run9 normal-approx 0.480 → exact 0.481, agreement to 3 decimals.)

**Footnote (matrix row-1 reachability on n=20)** — per plan R4 / closure §4.1 row-1 floor: `AC-1' PASS, E1 supported` (matrix row 1) requires **k ≥ 15 on n=20** (exact Wilson LCB ≥ 0.50). Pre-computed exact Wilson LCBs at n=20: k=10 → 0.299, k=11 → 0.345, k=12 → **0.387** (run10), k=13 → 0.436, k=14 → **0.481** (run9), k=15 → 0.528, k=16 → 0.575. Row-1 unreachable for any k ≤ 14 on n=20; both run9 (k=14) and run10 (k=12) route to row-3 via the prompt-level gate failing (recovered < 3 of 7).

## 3. 7-prompt gate breakdown

| id | run6 | run7-A | run7-D | run9 | run10 | run10 kf_count | verdict |
|---|---|---|---|---|---|---:|:---:|
| ood-r1exp-poet-04 | 10 ✅ | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | 4 | not recovered |
| ood-r1exp-meta-01 | 7 ✅ | 3 ❌ | 3 ❌ | 7 ✅ | 7 ✅ | 36 | recovered (carry-over from run9) |
| ood-r1exp-meta-03 | 9 ✅ | err ❌ | err ❌ | 9 ✅ | 8 ✅ | 2 | recovered (-1 score, still passes) |
| ood-r1exp-poet-05 | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | 2 | unchanged |
| ood-r1exp-meta-05 | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | 1 | unchanged (single-kf collapse) |
| ood-r1exp-meta-06 | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | 1 | unchanged (single-kf collapse) |
| ood-r1exp-kren-01 | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | 1 | unchanged (single-kf collapse) |

**Recovered: 2 (meta-01, meta-03 — both carry-overs from run9, no new recoveries). Gate threshold: 3. Verdict: FAIL.**

`run10 kf_count` derived via `eval/parse_kf_count.py` (plan task 2.5 helper, ~25 LOC; sums `len(track['keyframes'])` over `entry['output']`); cited per plan §3 footnote requirement.

### 3.1 Failure-mode analysis

The four diagnostic angles, each with citation/numeric delta:

1. **5 unrecovered prompts movement** — none of the 5 unrecovered prompts crossed the pass threshold; rule_score is identical between run9 and run10 (poet-04: 2→2, poet-05: 3→3, meta-05: 2→2, meta-06: 3→3, kren-01: 2→2). On `kf_count`, the 3 single-kf-collapse cases (meta-05/meta-06/kren-01) remain at `kf_count=1` exactly as in run9 — the single-kf prior is invariant to the joint relaxation `(cap=0 ∧ ¬kren-carveout)`. poet-04 trivially shifted `kf_count` 5→4 (still emitting multi-kf, but score unchanged at 2.0 = direction/magnitude error per run9 §3.1 precedent). poet-05 unchanged at `kf_count=2`. **Conclusion**: zero behavioral movement on the unrecovered 5; the joint policy did not unlock single-kf collapse, did not fix poet-04's direction error, and did not move poet-05's borderline structural failure. Source: `eval/results_phase6_run10_r1exp.json` vs `eval/results_phase6_run9_r1exp.json`, derived via `eval/parse_kf_count.py`.

2. **Multi-kf failure mode (regressions)** — **two new failures vs run9**: `ood-r1exp-poet-03` (10 ✅ → 3 ❌, -7 score) and `ood-r1exp-meta-04` (6 ✅ → 2 ❌, -4 score). Neither is in the 7-prompt gate, so they don't affect the gate verdict, but they drop aggregate pass_rate -10 pp (14/20 → 12/20). Causal-attribution candidates: (a) the +311 v6→v7 records (cap=0 unlocks +257 extra-cap synth + 54 wrap-margin removals) introduce noise on previously-clean prompts; (b) `meta-04` is conceptually adjacent to `meta-05/06` so the cap=0 expansion may have biased the metaphor distribution toward the unrecovered failure mode; (c) `poet-03` is conceptually adjacent to `poet-04/05` (same pattern). **Net assessment**: not just "no improvement" but **net negative** — the joint policy actively degraded the model on prompts that previously worked. This strengthens H-Step2 beyond a null result.

3. **kr_en aggregate (no_carveout effect isolation)** — kr_en pass rate held at 3/4 between run9 and run10. Per-prompt: kren-01 ❌ unchanged, kren-02 ✅ unchanged (8→8), kren-03 ✅ +3 score (6→9), kren-04 ✅ unchanged (7→7). The `--no-kren-carveout` knob added +22/+20/+4 records on kren-01/03/04/05/06 lateral seeds (per §1.1) yet **did not flip any failing kr_en prompt**; kren-03's +3 score uplift is on an already-passing prompt (no aggregate change). **Conclusion**: the no_carveout half of the joint policy added training mass that the model could absorb (no degradation on kr_en) but did not produce held-out behavior change. AC-Plan-7 trigger fires (open question filed); AC-Plan-8 (b) substantive measurement = "kr_en aggregate unchanged".

4. **Step-50 train/loss band** — observed: `step=50 epoch=1 loss=3.2254` (from `train/adapters/run10/launch.log:70`), **off the [1.30, 2.50] heuristic band, high side (+0.72 above ceiling)**. Per plan R3 default stance: **the band heuristic does NOT invalidate run10↔run9 comparability**. Justification: (a) v7 dataset adds +311 records vs v6 with shifted seed-cap distribution, so early-step loss reflects dataset-shift transient, not training divergence; (b) final-epoch loss 1.39234 is *below* run9's endpoint 1.63135 (verified `train/adapters/run9/launch.log:516`), indicating successful convergence — if anything, run10 trained "more deeply" on its larger corpus; (c) end-of-training W&B trajectory (`runs/5emsim6e`) shows monotone descent without divergence flags. The verdict stands as-is; no §4 condition-aware caveat needed.

#### Step 3 starting hypothesis (AC-Plan-8 — required by MISS verdict)

(a) **5 unrecovered prompts kf_count delta vs run9**:

| prompt | run9 kf_count | run10 kf_count | run10 pass? | failure mode |
|---|---:|---:|:---:|---|
| ood-r1exp-poet-04 | 5 | 4 | ❌ | direction/magnitude error (multi-kf, but wrong values) |
| ood-r1exp-poet-05 | 2 | 2 | ❌ | borderline structural error |
| ood-r1exp-meta-05 | 1 | 1 | ❌ | single-kf collapse (kf_count=1) |
| ood-r1exp-meta-06 | 1 | 1 | ❌ | single-kf collapse (kf_count=1) |
| ood-r1exp-kren-01 | 1 | 1 | ❌ | single-kf collapse (kf_count=1) |

(b) **kr_en aggregate movement (no_carveout effect isolation)**: aggregate unchanged at 3/4 (kren-01 ❌ persists; kren-02/03/04 ✅ all carry over from run9, with kren-03 score +3 on already-passing prompt). The `--no-kren-carveout` knob did not produce held-out behavior change on the failing kr_en prompt despite +22 lateral records on its seed (`ood-kren-01: 50 → 72`). Conclusion: **kr_en mass expansion is absorbable by the model without changing held-out decisions on the failing case**.

(c) **One named model-side knob with falsifiable next-experiment sketch**: **LoRA capacity ↑ via r=16→32 + target_modules q,v→all-linear (combined ~8× capacity, 3.69M → ~30M trainable params)**. **Verified baseline** (corrected from earlier draft): run9/run10 actually use `lora_r=16, lora_alpha=32, target=[q_proj,v_proj]` per `train/distill.py:21-22,72` and `train/adapters/run{9,10}/final_epoch3/adapter_config.json`; trainable% = 0.12 (~3.69M params). **Falsifiable experiment**: train run11 = `Qwen2.5-3B + QLoRA(r=32, target=all-linear) on v6 (1250 records)` (combined capacity delta from run9, data unchanged); evaluate on R1' (n=20). **Pass condition**: ≥1 of {meta-05, meta-06, kren-01} flips kf_count to ≥2 (single-kf prior weakens) AND aggregate pass_rate ≥ run9's 0.700 (no regression). **Fail condition**: kf_count of the 3 single-kf-collapse prompts remains 1 OR aggregate regresses below 0.700 — falsifies LoRA-capacity hypothesis and surfaces v3 backbone ADR (Phi-3-mini / Llama-3.2-3B / multi-GPU 7B re-probe per plan §C Option B / r11 Step 4). **Note on single-vs-double variable**: the combined r-bump + target-bump is a 2-variable delta; if PASS, follow-up ablation (r=32 alone vs target alone) attributes which knob carried the lift.

## 4. Decision

**Verdict: AC-1' MISS, H-Step2 supported.** Per matrix row-3 below; gate 2/7 FAIL (recovered={meta-01, meta-03} both carry-overs from run9, no new recoveries); aggregate pass_rate 0.600 (n=12/20) **regressed -10pp from run9 0.700**; Wilson LCB exact = 0.387 (well below row-1's 0.50 floor; row-1 also requires k≥15 on n=20 per §2 footnote — unreachable at k=12). The joint policy `(--per-seed-cap 0) ∧ (¬kr_en carve-out)` did not move the held-out ceiling and introduced two new failures (poet-03, meta-04) outside the gate.

**Next action**: Step 3 = **model-side track** — first experiment LoRA rank ↑ from r=8 to r=32 on v6 (single-variable capacity delta from run9), per §3.1 hypothesis (c). If LoRA capacity hypothesis falsifies (3 single-kf-collapse prompts still kf_count=1 OR aggregate regresses), v3 backbone ADR (Phi-3-mini / Llama-3.2-3B / multi-GPU 7B re-probe) opens.

### 4.1 Decision matrix

| per-prompt 7-gate | aggregate Wilson LCB | Verdict |
|---|---|---|
| ≥3/7 ∧ k≥15 | ≥0.50 | AC-1' PASS, E1 supported — Step 3 = γ vs α ablation to attribute manual seeds. |
| ≥3/7 ∧ k<15 | <0.50 | AC-1' PASS-flagged — ralplan re-discussion before claiming AC-1' progress. |
| **<3/7** | **any** | **AC-1' MISS, H-Step2 supported** — Step 3 = model-side track (LoRA rank/lr ablation, or v3 backbone ADR). ← **run10** |

(Row-1 floor `k≥15 on n=20` per plan R4: Wilson LCB exact at k=14 ≈ 0.481 < 0.50 = matrix threshold, so row-1 unreachable for k≤14 on n=20.)

### 4.2 Alternatives at this gate (post-result)

- **A — Step 3 model-side track (CHOSEN per matrix row-3)**: LoRA r=32 on v6 first; backbone ADR on falsification.
- **B — Option B (10a/10b split, ~10h)**: knob isolation. Not triggered — outcome is row-3 (clear MISS), not the row-2 ambiguous zone (≥3/7 ∧ k<15) or 2/7-edge case.
- **C — declare data-side broadly exhausted, jump to backbone ADR immediately**: REJECTED — Step 2 only falsified the *joint* policy `(cap=0 ∧ ¬kren-carveout)`, not the broader data-side hypothesis space. Per AC-Plan-4 / R6, the verdict string `data-side exhausted` is **forbidden** as it overgeneralizes from a single joint-relaxation experiment.
- **D — DPO / preference-learning track**: deferred to v2.1 per assessment doc §7 (DPO infra absence is the largest blocker). Not Step 2 scope.

## 5. Plan / artifact deltas

- Plan r11 §5 entry updated with Step 2 verdict = **AC-1' MISS, H-Step2 supported** (this commit).
- Step 2 closure: this doc.
- Step 3 routing: model-side track (LoRA r=32 on v6, single-variable capacity delta from run9). New plan to follow.
- New artifacts in this commit: `eval/parse_kf_count.py` (kf_count helper, plan task 2.5), `eval/env_run10_r1exp.txt` (env pin, plan task 1.5), `eval/results_phase6_run10_r1exp.{json,summary.md}` (R1' eval outputs).

## 6. Tests

- `pytest -m 'not live'` regression: **288 passed, 1 skipped in 9.08s** (well above AC-Plan-3 baseline ≥279; no regression introduced by closure-only changes).
- run10 SFT termination: clean (final_global_step=585, final adapter saved 2026-05-09 21:52); PID file `.omc/state/run10.pid` removed in this commit.
