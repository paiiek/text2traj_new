# v2 Phase 4 §5 — RALPLAN-DR Consensus on AC-1 Escalation

**Status**: Plan synthesized 2026-05-05 via ralplan consensus loop (Planner → Architect → Critic → orchestrator verification). Critic ITERATE verdict; 5 of 7 required fixes validated, 2 invalidated by direct evidence-check below.

**Prerequisites**: Phase 4 §4 closed (commit 1b5bd71). Tests 278 passed / 2 skipped / 0 failed.

## Critic verdicts validated (5)
- **F3** — E1 must be `--per-seed-cap 0` GLOBAL, not kr_en-only carve-out. `eval/dedup_train_data.py:80-94` already has a kr_en-conditional wrap-margin guard; stacking a second category-conditional rule violates principle 3 at the causal level.
- **F4** — Lock new rule judge as `eval/judge_v2.py` (separate file). Mandatory retro-recompute of run5/6/7-A/7-D under judge_v2 BEFORE any AC-1 closure. No closure on changed instrument without re-baselining priors (principle 6).
- **F5** — Statistical gate: AC-1 PASS requires `n_pass ≥ 25/31` AND Wilson lower 95% CI on rule_pass ≥ 0.65. The 0.78/0.80 arithmetic-only gate cannot statistically distinguish PASS from FAIL (current 23/31=0.742 has CI [0.55, 0.88]).
- **F6** — E2 (DPO) is conditionally deferred, not indefinitely. Trigger only after E4+E1 both fail to close AC, and only as infra-validation (does training loop converge?), not as AC closer (97 prefs is thin).
- **F7** — Add explicit rollback protocol for E4: if judge_v2 retro-recompute *worsens* prior runs, revert to original judge, log as separate finding.

## Critic verdicts invalidated (2, with evidence)

### F1 — "Planner's kren-01 run6 premise is false"

**Critic claim**: At run6, kren-01 was a `BackendError` (JSON parse fail), `rule_score=null`. The rule=0/LLM=9.0 pattern only appears at run7-A/run7-D.

**Evidence check**:
| file | kren-01 status | rule | judge | error |
|---|---|---:|---:|---|
| `eval/results_phase6_run6.json` (Phase 3 raw, greedy n=1024) | error | null | null | BackendError no JSON |
| `eval/results_phase6_run6_sweep_greedy_n1536.json` (Phase 3.5 sweep #2) | error | null | null | BackendError no JSON |
| `eval/results_phase6_run6_lenient_n1536.json` (Phase 3.5 best, lenient repair) | **ok** | **0.0** | **9.0** | — |

The canonical run6 baseline cited in `docs/v2_phase4_section4_run7-D_closure.md` and plan §4 is the **lenient+1536** variant (commit 8272d13 introduced the JSON repair that recovered the 4 Phase 3 ERROR prompts including kren-01). On that baseline, kren-01 has the genuine rule=0 / LLM=9.0 disagreement Planner cited. Critic checked the un-repaired Phase 3 raw artifact.

**Verdict**: F1 invalidated. Planner's premise stands.

### F2 — "kren-01 has two stacked rule zeros (wrap-gate AND count_in_band=0)"

**Critic claim**: kren-01 output has 2 keyframes vs `min_keyframes=4`, so `count_in_band=0` independently of the wrap-gate. Fixing wrap-gate alone cannot flip kren-01 to PASS.

**Evidence check**: `tests/fixtures/ood_prompts.json` (Critic referenced "min/max=4/10" but that is a different prompt id):

```json
{"id": "ood-kren-01", "category": "kr_en",
 "min_keyframes": 2, "max_keyframes": 6}
```

run7-D output for kren-01: 2 keyframes — within band. Direct re-judge:
```
total=0.0 sv=0.0 cib=0.0 dc=0.0 dr=0.0 ec=0.0
notes: ['kf[0→1] az jump > π (likely wrap confusion)']
```

`structural_validity=0` cascades all five criteria to 0 via the gate at `judge.py:13`. count_in_band would be 2.0 (PASS) absent the structural gate.

**Verdict**: F2 invalidated. Wrap-gate is the single point of failure. Fixing wrap-gate WOULD lift kren-01 — but the output `az: -π → +π` is genuinely degenerate under the project's binaural convention (`binaural.py:23`: "az > 0 = RIGHT"); both -π and +π are "behind". The model is producing a static-behind output, not a lateral pass. **The rule judge is correct to fail kren-01; the LLM judge's 9.0 is the actual error** (semantic-text interpretation without applying the binaural convention). Therefore E4's optimistic scenario "rule-judge bug → close AC directly" is weakened: kren-01 is a *model bug + LLM-judge bug*, not a rule-judge bug.

## Step 1a baseline probe (executed during synthesis)

Direct re-judge of 5 persistent fails on run7-D (ground truth for the audit):

| id | spec(min/max) | output(n_kfs) | total | sv | cib | dc | dr | ec | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| meta-05 | 4-10 | **1** | 2.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | under min |
| meta-07 | 3-10 | **1** | 2.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | under min |
| poet-03 | 1/1 | **3** | 2.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | over max |
| kren-01 | 2-6 | 2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | wrap-jump (sv gate) |
| edge-03 | 2-6 | **1** | 3.0 | 2.0 | 1.0 | 0.0 | 0.0 | 0.0 | under min (graceful) |

**Consolidated failure modes (3, not 5)**:
- **A. Single-keyframe collapse** (meta-05, meta-07, edge-03 — 3/5): model outputs 1 keyframe regardless of spec min. count_in_band=0 forces dc/dr/ec to also fail (need ≥2 kfs to compute).
- **B. Multi-keyframe overshoot on static spec** (poet-03 — 1/5): spec is exactly 1 kf; model outputs 3.
- **C. Wrap-jump structural fail** (kren-01 — 1/5): output `az: -π → +π` triggers `judge.py:120` wrap-margin gate. Per binaural.py:23 convention, output is genuinely degenerate — not a rule-judge bug.

**Implication for E1 (cap removal)**: the dominant failure mode (A: single-kf collapse) is unlikely to be cured by raising per-seed cap. The model has learned a strong 1-kf prior; restoring data density on the *passing* seeds doesn't shift this. E1's value is restoring kren-04/05/06 (which DID have multi-kf labels and DID pass at run6); it does not address modes A/B/C.

**Implication for E4 (rule-judge audit)**: only kren-01 has a structurally questionable rule (wrap-gate). The other 4 are model-output mismatches against legitimate spec. E4's "find ≥2 false-fails" path is essentially limited to the kren-01 wrap-gate decision. If we accept the binaural-convention argument, E4 produces 0 judge changes.

**Implication for E3 (R1 redefinition)**: 1 of the 5 persistent fails is held-out (meta-05); on R1 (n=8), single-kf collapse on poet-03 is the second R1 fail. R1 = 6/8 = exactly these two failures.

These three implications shift the consensus weight toward Step 4 (E3 + held-out expansion) earlier in the sequence than the original Planner draft. Updated gate rules below reflect this.

## Final consensus plan

### Step 0 — corrections (~15 min, $0)
Already encoded in this document. No further plan-text edits needed beyond this file.

### Step 1 — E4-dry + E3-draft in parallel (~1.5h, $0, 0 GPU)

**1a. E4-dry** — manual rule-judge audit on the 5 persistent fails. **No code changes**, only a written verdict per fail:
- meta-05 (held-out, rule=2): inspect rule breakdown; classify as {model-fail | rule-bug | label-noise}
- meta-07 (RC1, rule=2): same. Spec self-contradictory? Rule too strict?
- poet-03 (RC4, rule=2): does static-keyframe rule mis-classify metaphorical multi-source poetry?
- kren-01 (RC3, rule=0): **prior-evidence verdict = model-bug + LLM-judge-bug** (this file); no rule fix justified
- edge-03 (RC2, rule=3): label disagreement (az_range std=1.88) — does rule penalize valid variation?

Output: `docs/v2_phase4_section5_judge_audit.md` with per-fail (current_rule, breakdown, candidate_defect, defect_type, judge_v2_proposed_change_or_NO_CHANGE).

**1b. E3-draft** — power analysis on R1 held-out gate.
- Compute Wilson 95% CI on R1=6/8 → already known [0.349, 0.968]; n=8 cannot resolve 0.65 vs 0.85.
- Compute n required to distinguish 0.65 vs 0.85 at 80% power, α=0.05 (Cohen's effect size approx → n≈30 prompts per group).
- Propose held-out expansion target: synthesize ~20 additional truly-held-out prompts (poetic + metaphor + kr_en weighted) before promoting R1 to AC-1.
- Output: `docs/v2_ac1_redefinition_draft.md` with the redefinition argument + power analysis + held-out expansion roadmap.

**Step 1 gate** (joint review, requires user signoff):

| audit outcome | next step |
|---|---|
| ≥2 reproducible judge defects (not kren-01) → judge_v2 worth implementing | Step 2 |
| 0–1 defects AND R1 power roadmap accepted → expand held-out, then re-eval | Step 4 (E3 with held-out expansion) |
| 0 defects AND user prefers GPU lever | Step 3 (E1 global cap removal) |

User has explicit veto at this gate; do not auto-fall-through.

### Step 2 — judge_v2 lock + retro-recompute (~1.5h, $0) [conditional]

Only if Step 1 finds ≥2 reproducible judge defects.
- Implement minimal changes in `eval/judge_v2.py`. Do NOT mutate `judge.py`.
- Add CLI flag to `eval/run_phase6.py`: `--judge-version v1|v2` (default v1).
- Run re-eval against existing artifacts: run5, run6_lenient_n1536, run7-A, run7-D. Log all four deltas in `docs/v2_phase4_section5_judge_v2_deltas.md`.
- AC closure decision happens only after seeing all four retro-deltas.
- **Rollback**: if any prior run worsens by ≥3pp under judge_v2, revert. Do not silently use favorable subset.

**Step 2 gate**: under judge_v2, run7-D rule_pass ≥ 25/31 AND Wilson lower CI ≥ 0.65 AND kr_en ≥ 4/6 AND llm_lci ≥ 6.5?
- YES → close v2 AC-1 PASS, write `docs/v2_phase4_section5_closure.md`, advance to AC-2/3.
- NO → continue to Step 3.

### Step 3 — E1 run8 v6 (`--per-seed-cap 0` global) (~5h GPU, $0) [conditional]

Only if Steps 1+2 fail to close AC. Single-variable test of cap-as-bottleneck:
- Modify `eval/dedup_train_data.py`: keep v4 strict per-criterion logic, set `--per-seed-cap 0` (no cap, all categories) on the v4 input.
- Build `train_data_v6.jsonl` (expected ~1500–1800 records — full retention of strict-pass labels).
- Train run8 with same hyperparameters as run7-A (3B, lr=1e-4, 3 epochs, LoRA r=16/α=32).
- Eval to `eval/results_phase6_run8.{json,summary.md}`.

**Step 3 gate**: same Wilson-CI gate as Step 2.
- YES → close.
- NO, kr_en ≥ 4/6 AND rule_pass within 1pp of threshold → Step 5 (DPO smoke-test, infra only).
- NO, kr_en still < 4/6 → Step 4 (E3 + held-out expansion).

### Step 4 — E3 redefinition with held-out expansion (~2h synth + 1h docs, ~$3) [conditional]

Triggered if Steps 1–3 cannot clear the original AC-1 OR if Step 1 gate routed here directly.
- Synthesize 20 new truly-held-out prompts (split 6 poet + 6 meta + 4 kr_en + 4 edge).
- Re-eval all three adapters (run6, run7-A, run7-D) on expanded R1' set (n=28).
- Compute Wilson CIs.
- Write `docs/v2_ac1_redefinition_final.md` proposing R1' (n=28) ≥ 0.70 lower CI as AC-1', or close on R1' empirical pass-rate.

**Step 4 gate**: user explicit signoff on AC-1 redefinition.
- YES → close v2 with AC-1' on R1'.
- NO → escalate to r8 plan revision (out-of-scope).

### Step 5 — E2 DPO smoke test (~3h GPU + 200–400 LOC, $0) [conditional, infra-only]

Triggered ONLY as infra validation under conditions:
- Step 3 ran AND rule_pass within 1pp of threshold.
- Pair-construction strategy explicitly designed (current 97 cached prefs is thin).
- Scoped as "does the DPO training loop converge cleanly?" not "does AC close?".

If E2 produces a passing adapter, treat as a separate evidence pass under the same Wilson-CI gate; do not retroactively claim AC closure on n=97 prefs.

## Decision summary

**Start with Step 1 (E4-dry + E3-draft in parallel)**. ~1.5h offline, zero GPU, complementary information lanes. Step 1 gate routes to whichever of Steps 2/3/4 has the strongest evidence. Statistical-honesty (Wilson CI) and reproducibility (judge_v2 separate file + retro-recompute) are baked into every closure gate.

## ADR

- **Decision**: Sequence E4-dry+E3-draft (parallel) → judge_v2 (conditional) → E1 global cap (conditional) → E3 with held-out expansion (conditional) → E2 DPO infra-only (conditional). Statistical gate: Wilson lower 95% CI ≥ 0.65 on rule_pass throughout.
- **Drivers**:
  - D1 — Evidence-density per GPU-hour: 1.5h offline beats 5h GPU as first move.
  - D2 — Principle 3 honor: E1 reframed to global cap removal (no category carve-out).
  - D3 — Principle 6 honor: judge_v2 separate + retro-recompute mandatory before AC closure.
  - D4 — Statistical honesty: 23/31 cannot resolve PASS vs FAIL; Wilson CI gate replaces arithmetic threshold.
- **Alternatives explicitly invalidated**:
  - Planner's E4 → E1 → (E2|E3): violates principle 6 on "MAY close on judge change"; E1 kr_en-only is principle-3-causally-invalid.
  - Architect's "E2 defer indefinitely": prematurely kills r6-ADR-armed escape valve; reframed as conditional infra-only.
  - Pure E1-first: burns 5h GPU before knowing if rule judge is correct.
  - Pure E3-first: redefining AC before instrument check reads as goalpost-moving.
- **Why chosen**: minimizes GPU spend, respects principles 3 and 6, baked-in statistical honesty, all four levers preserved with measurement-correction-first ordering.
- **Consequences**:
  - Step 1 always runs; offline-only, low-risk.
  - Steps 2/3/4/5 are conditional; can short-circuit at any closure gate.
  - User signoff required at three points: Step 1 gate, Step 4 gate, Step 5 trigger.
  - Held-out expansion (Step 4) costs ~$3 synth, expanding AC numerator from n=8 to n=28 — material gain in statistical power.
- **Follow-ups**:
  - After Step 1: file judge audit doc + redefinition draft; gate to user.
  - After any closure: write `docs/v2_phase4_section5_closure.md` with which path closed and which levers remained unused.
  - r8 trigger: if Step 4 user-rejected, replan with deep-interview escalation.

## Verification commands (executable)

```bash
# Step 1a (start)
python3 -c "
import json, sys; sys.path.insert(0, '.')
from eval.judge import rule_based_judge
seed = json.load(open('tests/fixtures/ood_prompts.json'))
results = json.load(open('eval/results_phase6_run7-D.json'))['results']
fails = ['ood-meta-05','ood-meta-07','ood-poet-03','ood-kren-01','ood-edge-03']
for fid in fails:
    r = next(x for x in results if x['id']==fid)
    s = next(x for x in seed if x['id']==fid)
    out = r.get('sources') or []
    v = rule_based_judge(s, out)
    print(f'{fid}: total={v.total} sv={v.structural_validity} cib={v.count_in_band} dc={v.direction_coherence} dr={v.dynamic_range} ec={v.envelope_coherence} notes={v.notes}')
"
```
