# v2 AC-1 Redefinition Draft (E3) — Power Analysis & Held-Out Expansion Roadmap

**Date**: 2026-05-06
**Scope**: Phase 4 §5 Step 1b. Statistical power analysis for the current AC-1 gate and proposal for an R1' (expanded held-out) gate that can statistically distinguish PASS from FAIL.
**Reference**: `docs/v2_phase4_section5_ralplan.md` Step 1b; principle 6 (statistical honesty / Wilson CI) baked into all gates.

## 1. Current state — empirical and statistical

### 1.1 run7-D measured pass-rates

| metric | observed | Wilson 95% CI | gate threshold | passes? |
|---|---|---|---:|:---:|
| `rule_pass` (full eval n=31) | 23/31 = 0.742 | [0.568, 0.863] | ≥ 25/31 = 0.806 | **NO** (also CI lower 0.568 < 0.65) |
| R1 held-out (n=8) | 6/8 = 0.750 | [0.409, 0.929] | (informal) | undefined gate |
| `kr_en` (n=6) | 4/6 = 0.667 | [0.300, 0.903] | ≥ 4/6 = 0.667 | arithmetic ✓ but CI [0.30, 0.90] is uninformative |

### 1.2 Discrimination ceiling at current n

The Wilson lower 95% CI required to clear 0.65:

| pass-fraction | Wilson CI lower at n=31 | clears 0.65? |
|---|---|:---:|
| 23/31 = 0.742 | 0.568 | NO |
| 24/31 = 0.774 | 0.602 | NO |
| 25/31 = 0.806 | 0.637 | NO (just below) |
| 26/31 = 0.839 | 0.674 | YES |
| 27/31 = 0.871 | 0.711 | YES |

**Implication**: at n=31, even the original arithmetic gate (25/31) cannot pass the Wilson-CI ≥ 0.65 statistical bar. We need **at least 26/31 (= 84%)** under the current eval set for AC-1 to clear honestly. That is +3 prompts vs. current — a real gap, not noise.

## 2. Power analysis for held-out R1

The Step 1 ralplan deliverable: power-required `n` to distinguish 0.65 (FAIL) from 0.85 (PASS) at 80% power, α=0.05.

### 2.1 Wilson CI as a function of n, assuming true p=0.85

| n  | k (≈p_true · n) | observed | Wilson lower 95% CI | discriminates 0.65? |
|---:|---:|---:|---:|:---:|
| 8  | 7  | 0.875 | 0.529 | NO |
| 12 | 10 | 0.833 | 0.552 | NO |
| 16 | 14 | 0.875 | 0.640 | NO (just below) |
| 20 | 17 | 0.850 | 0.640 | NO (just below) |
| 24 | 20 | 0.833 | 0.641 | NO |
| 28 | 24 | 0.857 | **0.685** | **YES** |
| 31 | 26 | 0.839 | 0.674 | YES |
| 40 | 34 | 0.850 | 0.709 | YES (margin) |
| 50 | 42 | 0.840 | 0.715 | YES |
| 60 | 51 | 0.850 | 0.739 | YES |

### 2.2 Wilson CI as a function of n, assuming true p=0.78 (current)

| n  | k (≈p_true · n) | observed | Wilson lower 95% CI | discriminates 0.65? |
|---:|---:|---:|---:|:---:|
| 8  | 6  | 0.750 | 0.409 | NO |
| 28 | 22 | 0.786 | 0.605 | NO |
| 31 | 24 | 0.774 | 0.602 | NO |
| 40 | 31 | 0.775 | 0.625 | NO (just below) |
| 50 | 39 | 0.780 | 0.648 | NO (margin) |
| 60 | 47 | 0.783 | 0.664 | YES (margin) |
| 100 | 78 | 0.780 | 0.689 | YES |

### 2.3 Reading

- If the true model performance is **0.85** (the AC target), **n≈28** is the minimum to clear Wilson lower CI ≥ 0.65 — i.e., we can call PASS with statistical confidence.
- If the true model performance is **0.78** (current empirical), no realistic n clears the gate. We need real model improvement, not just more data points.
- Current R1 (n=8) is statistically silent — CI [0.41, 0.93] cannot resolve PASS vs FAIL at any reasonable threshold.

## 3. Proposed R1' (expanded held-out) gate

### 3.1 Synthesis target

Per ralplan Step 1b: **20 new truly-held-out prompts**, raising R1 from n=8 to **n=28**.

| category | current R1 | add | total in R1' | rationale |
|---|---:|---:|---:|---|
| poet | 1 | 6 | 7 | poet-03 ambiguity (label-question) needs neighbors to dilute |
| meta(phor) | 2 (meta-05, meta-08) | 6 | 8 | dominant fail mode (single-kf collapse); need spread |
| kr_en | 2 (kren-04, kren-05) | 4 | 6 | only category passing arithmetic gate; verify under wider sample |
| edge | 1 (edge-04) | 4 | 5 | rare category; minimum viable representation |
| long | 2 (long-04, long-05) | 0 | 2 | already covered in original R1 |
| **total** | **8** | **20** | **28** | matches power-analysis n=28 threshold |

### 3.2 Synthesis cost & method

- Method: same poet-prompt synthesizer used in Phase 4 §3 C-1 (`eval/synthesize_poet.py` family); for kr_en/edge use the manual-curation seed strategy of Phase 4 §D.
- Cost: ~$3 estimated (under Phase 4 §3 lever budget; far below Phase 5b distillation envelope).
- Quality gate: each new prompt must (a) be truly novel (not a paraphrase of existing R1 or eval), (b) have an unambiguous spec (avoid the poet-03 weaving-question), (c) be reviewable by hand within 5 min.

### 3.3 R1' AC-1 gate definition

**AC-1' on R1' (n=28)**:
- `rule_pass` ≥ 24/28 (= 0.857) **AND** Wilson lower 95% CI ≥ 0.65
- Equivalently: 24/28 → CI [0.685, 0.943] passes both arms.
- 23/28 = 0.821 → CI [0.644, 0.911] fails Wilson (0.644 < 0.65) but is the marginal case.

Auxiliary criteria (carried over):
- `kr_en` ≥ 5/6 on the original kr_en eval **AND** ≥ 4/6 in R1' kr_en subset
- `llm_judge.lower_95_ci` ≥ 6.5 (unchanged from Phase 3)

### 3.4 Re-eval scope

When R1' is built, re-eval all three current adapters under judge v1 (or v2 if Step 2 ran):
- run6 (Phase 3.5 lenient+1536 baseline)
- run7-A (v4 strict)
- run7-D (v5 manual-seed)

Output: `docs/v2_ac1_redefinition_final.md` with three Wilson CIs + closure verdict.

## 4. Decision matrix at Step 1 gate

| Step 1 audit verdict (1a) | Step 1b accepted? | Recommended Step | Rationale |
|---|---|---|---|
| 0 defects (current) | YES | **Step 4 (E3)** | rule judge clean, expand to discriminative n |
| 0 defects | NO | Step 3 (E1) | user prefers GPU lever over instrument-redef |
| 1 defect | YES | Step 4 then Step 2 | expansion + targeted judge fix |
| ≥2 defects | YES/NO | Step 2 | judge_v2 has measurable AC-shifting potential |

The 1a result is **0 defects**, so this draft proposes routing to Step 4 unless the user explicitly rejects R1' redefinition (in which case route to Step 3, GPU lever).

## 5. Risks and mitigations

- **R1**: synthesizer drift produces prompts that subtly recapitulate training distribution. **Mitigation**: each new prompt manually reviewed; hold blind-test set internally.
- **R2**: 20 new prompts is still small in absolute terms — Wilson CI at n=28 has lower bound 0.685 only when *true* p≥0.85. Lower true performance still fails. **Mitigation**: this is *correct behavior* — failure means the model needs to actually improve, not the gate needs to widen further.
- **R3**: AC-1 redefinition may read as goalpost-moving. **Mitigation**: explicit user signoff gate (ralplan Step 4 gate); transparent power analysis documenting *why* n=8 cannot resolve PASS/FAIL.

## 6. Recommendation

Accept R1' (n=28) as the AC-1 evaluation surface, with gate `rule_pass ≥ 24/28 AND Wilson lower ≥ 0.65`. Synthesize the 20 new prompts (~$3, ~2h) and re-eval all three current adapters before claiming any closure. If even with R1' the model fails, the gate has done its job — escalate to E1 (training lever) under Step 3.
