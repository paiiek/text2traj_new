# v2 Phase 4 §5 Step 1 (Option E') — run9 Closure

**Date**: 2026-05-06
**Plan reference**: `.omc/plans/claude-text2traj-v2-plan.md` r11 → §5 Option E' Step 1.
**Predecessors**: `docs/v2_ac1_redefinition_final.md` (Step 4/E3 R1' diagnostic), `docs/v2_phase4_section5_ralplan.md` (architect/critic synthesis).

## TL;DR

**Step 1 acceptance gate FAILED — 2/7 prompt-level recoveries (≥3 required).** The multi-kf seed pack (152 records, `eval/multi_kf_seed_pack.py`) recovered the two v4-strict negative-regression prompts (meta-01, meta-03) but did **not** transfer to the genuine multi-keyframe-collapse prompts (meta-05, meta-06, kren-01). Aggregate moved meaningfully (R1exp pass_rate 0.500 → 0.700, +20 pp), so the lever is real, but per the plan the gate is prompt-level not aggregate.

Per Option E' branch policy, **Step 2 (E1 falsification, ~5h GPU) is now surfaced for user signoff. Auto-launch is disallowed.**

## 1. Setup

### 1.1 Training data

- `eval/multi_kf_seed_pack.py` (deterministic generator, mirrors `eval/manual_seeds.py`).
- `eval/multi_kf_seed_prompts.json` — 152 hand-curated multi-kf trajectory specs.
- `eval/multi_kf_seeds_records.jsonl` — 152/152 judge-passing records (no rejects).
- `eval/train_data_v6.jsonl` = v5 (1098) ∪ pack (152) = **1250 records**, no `seed_id` collision (`mkf-*` prefix).

### 1.2 SFT — run9

- Launcher: `train/run7_launch_single.sh run9 eval/train_data_v6.jsonl`.
- Config: Qwen2.5-3B-Instruct + QLoRA, 3 epochs, lr=1e-4, single GPU (CUDA_VISIBLE_DEVICES=0).
- Final adapter: `train/adapters/run9/final_epoch3` (14.7 MB safetensors).
- Total steps: 468 (target 468). Final epoch3 train/loss 1.63 (no divergence). W&B: `paik402/claude-text2traj/runs/ky3ke84o`.

### 1.3 Eval — R1' (n=20 expansion)

- `bash eval/run_r1prime_run9.sh run9` → `eval/results_phase6_run9_r1exp.{json,summary.md}` (139.2 s wall).
- `eval/run_phase6.py` with `--max-new-tokens 1536`, fixture `tests/fixtures/ood_prompts_r1_expansion.json`.
- Greedy (`do_sample=False`).

## 2. Aggregate results

| run | pass_rate (n=20) | kr_en (n=4) | gate (≥3/7) | AC-1 (≥0.8) |
|---|---:|---:|:---:|:---:|
| run6   | 0.550 | 3/4 | — | FAIL |
| run7-A | 0.550 | 3/4 | — | FAIL |
| run7-D | 0.500 | 3/4 | — | FAIL |
| **run9** | **0.700** | **3/4** | **2/7 — FAIL** | **FAIL** |

run9 is the highest-scoring adapter on R1' to date by 15 pp absolute, but kr_en stays 3/4 and aggregate is still 10 pp below AC-1.

## 3. 7-prompt gate breakdown

| id | run6 | run7-A | run7-D | run9 | run9 kf_count | verdict |
|---|---|---|---|---|---:|:---:|
| ood-r1exp-poet-04 | 10 ✅ | 2 ❌ | 2 ❌ | 2 ❌ | 5 | not recovered |
| ood-r1exp-meta-01 | 7 ✅ | 3 ❌ | 3 ❌ | **7 ✅** | 36 | recovered (v4-strict regression undone) |
| ood-r1exp-meta-03 | 9 ✅ | err ❌ | err ❌ | **9 ✅** | 2 | recovered (v4-strict refusal undone) |
| ood-r1exp-poet-05 | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | 2 | unchanged |
| ood-r1exp-meta-05 | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | 1 | unchanged (single-kf collapse) |
| ood-r1exp-meta-06 | 3 ❌ | 3 ❌ | 3 ❌ | 3 ❌ | 1 | unchanged (single-kf collapse) |
| ood-r1exp-kren-01 | 2 ❌ | 2 ❌ | 2 ❌ | 2 ❌ | 1 | unchanged (single-kf collapse) |

**Recovered: 2 (meta-01, meta-03). Gate threshold: 3. Verdict: FAIL.**

### 3.1 Failure-mode analysis

The multi-kf seed pack succeeded against **its actual training signal** — the v4-strict negative-regression cases (meta-01/03), which were canonical multi-kf trajectory specs that v4 strict had broken. It did **not** transfer to:

- **meta-05, meta-06, kren-01** — single-keyframe collapse persists (`kf_count=1` in run9 output despite multi-kf prompt). The 152 seeds did not move the model's *decision* to emit one keyframe vs many on these prompts. The features that gate single-vs-multi-kf decoding are not aligned with the seeds we authored.
- **poet-04** — model emits 5 keyframes (multi-kf decision is correct) but rule_score still 2.0 — direction/magnitude error, not kf-count error. Out of scope for the multi-kf lever.
- **poet-05** — emits 2 keyframes; rule judge unhappy with structure. Borderline case.

This validates **half** of the Critic's adversarial claim from r11: v4 strict *was* a negative causal channel (meta-01/meta-03 prove it) and the multi-kf lever was real (aggregate +20 pp), but the **specific seeds we authored did not generalize** to the unrecovered three single-kf-collapse prompts.

## 4. Decision

**Gate FAIL → Surface Step 2 (E1 falsification) per Option E' branch policy. Auto-launch disallowed; user signoff required.**

### 4.1 Recommendation

The gate failure isolates a sharper hypothesis:

- **H-Step2**: a *global* synthesis cap (`--per-seed-cap 0`, no kr_en carve-out) will not move the held-out ceiling on the unrecovered 5/7 prompts either, because the failure is not about training-data mass but about *which behaviors the model can reach by SFT on this corpus*.
- If H-Step2 holds (Step 2 also fails the recovery gate), data-side levers are **genuinely** exhausted (no longer a Critic-disputed claim) and v3 must move to either (a) preference learning over alt-output pairs (DPO infra ADR), or (b) backbone change (Phi-3-mini / Llama-3.2-3B / multi-GPU offload re-probe per r11 Step 4).
- If H-Step2 falsifies (Step 2 recovers ≥3), Option E' was wrong about per-seed-cap being the wrong knob, and v6/v7 with adjusted caps is the next iteration.

Cost: ~5h GPU + 1 SFT run + 1 R1' eval. Same blast radius as Step 1.

### 4.2 Alternatives at this gate

- **A — Run Step 2 (E1 falsification) now.** Recommended.
- **B — Skip Step 2; declare data-side exhausted; jump to v3 backbone ADR.** Faster but loses the falsification evidence; the Critic flagged the "exhausted" claim as premature in r10, repeating it here without Step 2 evidence repeats the same mistake.
- **C — Iterate on multi-kf seeds (v7 = v6 + targeted seeds for meta-05/06/kren-01).** Risk: confirmation-bias loop on 3 specific prompts. Step 5 (third-party blind n=10) should bound this before iterating.
- **D — Accept lower AC-1' bar (~0.65?) and ship.** Spec-violation; deferred unless user explicitly relaxes the gate.

## 5. Plan / artifact deltas

- Plan r11 §5 entry updated with Step 1 FAIL outcome (this commit).
- Step 1 closure: this doc.
- Step 2 (Option A above) gated on user signoff. No autonomous GPU spend.

## 6. Tests

- `pytest -q` regression: pending (run as part of this commit).
- run9 SFT terminated cleanly; PID file `.omc/state/run9.pid` is stale and removed in this commit.
- Autopilot trail `.omc/autopilot/spec.md` retired post-commit.
