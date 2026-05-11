# C9 Diversity-Weighted SFT — Critic Review (RALPLAN consensus, iteration 2)

**Plan**: `.omc/plans/c9-diversity-sft-plan.md` (711 lines, DELIBERATE mode, ITERATION 2)
**Architect verdict (iter 2)**: APPROVE with 3 non-blocking nits
**Reviewer lane**: Critic (read-only)
**Mode**: THOROUGH
**Verdict**: **ITERATE** — 2 MAJOR + 3 MINOR. Critic explicitly authorizes inline corrections: "No Planner re-pass required after this iteration; treat as in-flight precision corrections during plan-promotion."

---

## Pre-commitment predictions

1. AC-8 wall-time math under-estimated — confirmed in OPPOSITE direction (over-estimated, not under)
2. AC-3 "+3 extra copies" semantic ambiguity — NOT a defect, internally consistent
3. Principle 4 erosion — UPHELD genuinely
4. Bin edges (Nit-3) post-hoc — confirmed defect, escalated MAJOR

---

## Cross-check results

| # | Item | Result | Cite |
|---|---|---|---|
| 1 | Multi-track count = 310 in v6 | PASS | Independently re-audited `eval/train_data_v6.jsonl`; 310 (24.8%) exactly |
| 2 | `train/distill.py` no val mechanism | PASS | grep at lines 253-291, no `--val-data`, no eval loop |
| 3 | Fixture schema match | PASS | `tests/fixtures/ood_prompts_r1_expansion.json` — top-level list, 20 dicts, `"text"` key |
| 4 | `run_phase6.py` decoding flags exposed | PASS | Lines 120-123 expose --do-sample, --temperature, --top-p, --repetition-penalty |
| 5 | AC-3 arithmetic 1250 + 3×310 = 2180; bound [2100,2250] | PASS | Math correct; "1× + 3 extra = 4 total copies" reading consistent |
| 6 | Post-upsample MT share (4×310)/2180 = 56.9% | PASS | 1240/2180 = 0.5688 |
| 7 | AC-8 wall-time defensibility | **FAIL** | Run9 actual = 92 min on 1250 records (measured from wandb start → final_epoch3 mtime). Plan claims "6h/1250 ratio" — fabricated. → Critic-A1 |

---

## Architect-nit verdicts

- **Nit-1 (union-count drift 1066 vs 1083)**: RATIFY as diagnostic-only. Union rejected as primary; std formula choice should be locked → Critic-A3.
- **Nit-2 (AC-8 wall-time)**: ESCALATE to MAJOR (Critic-A1). Architect's ADR-budget-scaling defense is structurally broken — ADR figure was planning estimate, not measurement.
- **Nit-3 (bin edges)**: ESCALATE to MAJOR (Critic-A2). The triple-count threshold IS the gate's threshold definition, not a closure-doc detail.

---

## Critic NEW findings

### Critic-A1 — AC-8 wall-time provenance fabricated (MAJOR)

Run9 actual wall = 92 min on 1250 records (measured from `wandb run-20260506_161407` → `train/adapters/run9/final_epoch3` mtime 2026-05-06 17:46:04). Linear scale to 2180 = 2.67 GPU-h, not 4.5h. Plan's "run9 ratio of 6h/1250 records scaled" has no source. Fix: replace with measured provenance.

### Critic-A2 — Output-diversity-triple bin edges define the gate (MAJOR)

Phase 7 line 415 uses triple count as gate-flipping condition. Bucket coarseness × bar height define the gate. Deferring bin edges to executor enables p-hacking. Fix: pre-register `n_tracks ∈ {1, 2, 3+}`, `dist/gain_std ∈ [0,0.05)/[0.05,0.10)/[0.10,0.20)/[0.20,∞)` in plan body. Compute RUN9_TRIPLE_COUNT baseline. Lock gate as `run12-c9 triple count > RUN9_TRIPLE_COUNT`.

### Critic-A3 — Std formula not specified (MINOR)

`numpy.std` ddof=0 vs ddof=1 produces different counts at threshold. Fix: add `numpy.std(values, ddof=0)  # population std` to §5 Phase 2 module API.

### Critic-A4 — Scenario 2′ disambiguation hand-wavy (MINOR)

"Lower a priori support" undefined. Fix: use numeric thresholds:
- mtr@greedy ≥ 0.10 + single-track regression ≥ 10pp → bottleneck → C9.r
- mtr@greedy ≤ 0.05 + regression ≤ 5pp → data-lever exhausted → C10
- Otherwise → closure author adjudicates

### Critic-A5 — Greedy eval missing --repetition-penalty (MINOR)

HF `generate()` applies repetition_penalty in greedy mode (logits modification before argmax). Plan's "doesn't matter" comment is wrong. Fix: explicit `--repetition-penalty 1.0` in greedy invocation; update comment.

---

## Principle-consistency audit

| Principle | Status |
|---|---|
| 1. Single-variable change | UPHELD |
| 2. Falsify mode-collapse | UPHELD |
| 3. No-spend until ralplan'd | UPHELD |
| 4. Reuse, don't invent | UPHELD (Edit-2b genuinely closed val-loss patch) |
| 5. Contamination non-negotiable | UPHELD (correct fixture schema in audit) |

---

## Acceptance criteria stress test

16/18 mechanically testable. AC-8 (Critic-A1) and AC-16 (Critic-A2) require fixes.

---

## Self-audit

| Finding | FLAW vs PREFERENCE | Confidence |
|---|---|---|
| Critic-A1 | FLAW | HIGH (measured filesystem evidence) |
| Critic-A2 | FLAW | HIGH (gate logic verified at line 415) |
| Critic-A3 | FLAW (minor) | HIGH |
| Critic-A4 | PREFERENCE-leaning FLAW | MEDIUM |
| Critic-A5 | FLAW | HIGH (verified against HF behavior) |

---

## Final verdict

**ITERATE** with 5 inline corrections. **No Planner re-pass required** after fixes are applied; treat as in-flight precision corrections during plan-promotion.

**MAJOR (must fix)**:
- Critic-A1: replace fabricated wall-time provenance with measured 92min @ 1250 records → ~2.6 GPU-h scaled
- Critic-A2: pre-register bin edges in plan body, gate is `> RUN9_TRIPLE_COUNT` (relative)

**MINOR (recommended)**:
- Critic-A3: lock numpy.std ddof=0
- Critic-A4: numeric thresholds for Scenario 2′
- Critic-A5: --repetition-penalty 1.0 in greedy invocation

Total iteration effort: ~30 minutes. After Planner v3 applies edits, executor takes over directly.

---

## Realist check

None of the 5 findings cause data loss, security, or financial impact. Critic-A1 and Critic-A2 stay MAJOR because documentation integrity (A1) and gate-threshold pre-registration discipline (A2) compound across iterations — fix once, prevent confabulation/p-hacking habits.

---

## References

- Plan: `.omc/plans/c9-diversity-sft-plan.md`
- Architect v1: `.omc/plans/c9-architect-review.md` (ITERATE)
- Architect v2: `.omc/plans/c9-architect-review-v2.md` (APPROVE)
- Measured run9 wall-time: `wandb run-20260506_161407` → `train/adapters/run9/final_epoch3` 17:46:04 = 92min
- Hypothesis: `docs/v2_mode_collapse_diagnostic.md`
- Predicate: `docs/v2.1_c8_decoding_sweep_closure.md`
