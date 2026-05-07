# v2 Phase 4 §5 Step 2 (Option E') — run10 (E1 falsification) Closure

**Date**: 2026-05-07
**Plan reference**: `.omc/plans/claude-text2traj-v2-plan.md` r11 → §5 Option E' Step 2.
**Predecessors**: `docs/v2_phase4_section5_step1_run9_closure.md` (Step 1/v6 multi-kf gate FAIL 2/7), `docs/v2_phase4_section5_ralplan.md` (architect/critic synthesis).

## TL;DR

**TBD after R1' eval.** Step 2 hypothesis (H-Step2): `--per-seed-cap 0 + --no-kren-carveout` (joint lever) will not move the held-out ceiling on the 5/7 unrecovered prompts (poet-04, poet-05, meta-05, meta-06, kren-01) — confirming data-side levers exhausted. Verdict pending.

> **Interpretive limit**: run10 falsifies or supports the **JOINT** policy `(--per-seed-cap 0) ∧ (¬kr_en carve-out)` as a unit. A null result does NOT falsify either knob in isolation. If the result is ambiguous (PASS by per-prompt but Wilson LCB < 0.50, OR per-prompt count = 2/7), Option B (10a/10b split, ~10h) re-enters the queue for separate user signoff.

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
- Final adapter: `train/adapters/run10/final_epoch3` (TBD).
- Total steps: TBD. Final epoch3 train/loss: TBD. W&B: `paik402/claude-text2traj/runs/<TBD>` (auto-named `run10-single-gpu`).

### 1.3 Eval — R1' (n=20 expansion)

- `bash eval/run_r1prime_run9.sh run10` → `eval/results_phase6_run10_r1exp.{json,summary.md}`.
- `eval/run_phase6.py` with `--max-new-tokens 1536`, fixture `tests/fixtures/ood_prompts_r1_expansion.json`.
- Greedy (`do_sample=False`).

## 2. Aggregate results

| run | dataset | pass_rate (n=20) | Wilson LCB 95% | kr_en (n=4) | gate (≥3/7) | AC-1 (≥0.8) |
|---|---|---:|---:|---:|:---:|:---:|
| run6   | v3 (1488)         | 0.550 | 0.345 | 3/4 | — | FAIL |
| run7-A | v4 (1008)         | 0.550 | 0.345 | 3/4 | — | FAIL |
| run7-D | v5 (1098)         | 0.500 | 0.299 | 3/4 | — | FAIL |
| run9   | v6 (1250)         | 0.700 | 0.480 | 3/4 | 2/7 — FAIL | FAIL |
| **run10** | **v7 (1561)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

(Wilson LCB on n=20 with normal-approx; final closure to recompute via exact Wilson interval.)

## 3. 7-prompt gate breakdown

| id | run6 | run7-A | run7-D | run9 | run10 | run10 kf_count | verdict |
|---|---|---|---|---|---|---:|:---:|
| ood-r1exp-poet-04 | 10 ✅ | 2 ❌ | 2 ❌ | 2 ❌ | TBD | TBD | TBD |
| ood-r1exp-meta-01 | 7 ✅ | 3 ❌ | 3 ❌ | 7 ✅ | TBD | TBD | TBD |
| ood-r1exp-meta-03 | 9 ✅ | err ❌ | err ❌ | 9 ✅ | TBD | TBD | TBD |
| ood-r1exp-poet-05 | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | TBD | TBD | TBD |
| ood-r1exp-meta-05 | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | TBD | TBD | TBD |
| ood-r1exp-meta-06 | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | TBD | TBD | TBD |
| ood-r1exp-kren-01 | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | TBD | TBD | TBD |

**Recovered: TBD. Gate threshold: 3. Verdict: TBD.**

### 3.1 Failure-mode analysis

TBD. Diagnostic angles:
- Of the 5 unrecovered (poet-04, poet-05, meta-05, meta-06, kren-01): does any move? Especially kren-01 (the one prompt directly targeted by no_carveout — kr_en lateral +22 records on its seed)?
- Did any of the 2 recovered (meta-01, meta-03) regress? If yes, cap=0 introduced new regression.
- Did kr_en aggregate (n=4) shift? Carveout removal should expand kr_en mass; check held_out kr_en pass rate vs run9's 3/4.
- Step-50 train/loss in band? (Reference run9 final 1.63; expected step-50 ~2× final ⇒ band [1.30, 2.50] absolute, fallback if W&B fetch fails.)

## 4. Decision

### 4.1 Decision matrix

| per-prompt 7-gate | aggregate Wilson LCB | Verdict |
|---|---|---|
| ≥3/7 | ≥0.50 | AC-1' PASS, **E1 (joint) supported** — Step 3 = γ vs α ablation to attribute manual seeds. |
| ≥3/7 | <0.50 | AC-1' PASS but flagged — ralplan re-discussion before claiming AC-1' progress. |
| <3/7 | any | AC-1' MISS, **H-Step2 supported (joint exhausted)** — Step 3 = model-side track (LoRA rank/lr ablation, or v3 backbone ADR). |

### 4.2 Alternatives at this gate (post-result)

- **A — Continue per matrix above** (default).
- **B — Option B (10a/10b split, ~10h)**: re-enter knob isolation if matrix outcome is ambiguous (≥3/7 ∧ Wilson LCB <0.50, OR per-prompt count exactly 2/7).
- **C — model-side track**: LoRA r=32, longer warmup, alt loss schedule; defers per §4.1 if H-Step2 holds.
- **D — v3 backbone ADR**: defer to a separate doc; not Step 2 scope.

## 5. Plan / artifact deltas

- Plan r11 §5 entry updated with Step 2 verdict (this commit).
- Step 2 closure: this doc.
- Step 3 routing: per matrix §4.1.
- WIP `--no-kren-carveout` flag in `eval/dedup_train_data.py` bundled into this commit (per user choice 2026-05-07).

## 6. Tests

- `pytest -q` regression: TBD (run as part of this commit).
- run10 SFT termination: TBD; PID file `.omc/state/run10.pid` cleanup if used.
- Stale run7-A/D PID files removed in this commit (`rm .omc/state/run7-{A,D}{,_pipeline}.pid`).
