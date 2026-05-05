# v2 Phase 4 §5 Step 1a — Rule-Judge Audit (E4-dry)

**Date**: 2026-05-06
**Scope**: 5 persistent fails on run7-D (`eval/results_phase6_run7-D.json`)
**Method**: direct re-judge via `eval.judge.rule_based_judge` against canonical fixtures (`tests/fixtures/ood_prompts.json`); no code changes.
**Reference**: `docs/v2_phase4_section5_ralplan.md` Step 1a; ralplan doc §"Step 1a baseline probe" already executed identical probe during synthesis — this audit re-runs and adds per-fail verdicts.

## Probe re-execution

```
ood-meta-05: spec=4-10 mode=trajectory dir=lateral n_kfs=[1]
  total=2.0 sv=2.0 cib=0.0 dc=0.0 dr=0.0 ec=0.0   llm=0.0 (FAIL)
ood-meta-07: spec=3-10 mode=trajectory dir=lateral n_kfs=[1]
  total=2.0 sv=2.0 cib=0.0 dc=0.0 dr=0.0 ec=0.0   llm=2.0 (FAIL)
ood-poet-03: spec=1-1 mode=static    dir=none    n_kfs=[3]
  total=2.0 sv=2.0 cib=0.0 dc=0.0 dr=0.0 ec=0.0   llm=6.0 (PASS)
ood-kren-01: spec=2-6 mode=trajectory dir=lateral n_kfs=[2]
  total=0.0 sv=0.0 cib=0.0 dc=0.0 dr=0.0 ec=0.0   llm=9.0 (PASS)
  notes=['kf[0→1] az jump > π (likely wrap confusion)']
ood-edge-03: spec=2-6 mode=trajectory dir=lateral n_kfs=[1]
  total=3.0 sv=2.0 cib=1.0 dc=0.0 dr=0.0 ec=0.0   llm=2.0 (FAIL)
```

Results match ralplan §"Step 1a baseline probe" exactly — re-execution confirms reproducibility.

## Per-fail verdicts

### ood-meta-05 — "regret circling overhead like a slow black bird"

| field | value |
|---|---|
| current_rule | 2.0 (sv=2, all dynamic=0) |
| breakdown | n_kfs=1 vs spec [4,10]; cib=0 (more than ±1 below min); dc/dr/ec all 0 because lateral direction with <2 kfs cannot be scored |
| candidate_defect | none |
| defect_type | **model-fail** (single-keyframe collapse on a clearly-multi-kf spec) |
| judge_v2_proposed_change | **NO_CHANGE** |

**Reasoning**: Spec is unambiguous — "circling" is lateral motion, min=4. Output 1 kf cannot represent any motion. Rule correctly fails. LLM also fails (0.0). No conflicting signal to investigate.

### ood-meta-07 — "the dawn breaking over the eastern hills with birdcalls scattering everywhere"

| field | value |
|---|---|
| current_rule | 2.0 (sv=2, all dynamic=0) |
| breakdown | n_kfs=1 vs spec [3,10]; same cascade as meta-05 |
| candidate_defect | none |
| defect_type | **model-fail** (single-keyframe collapse) |
| judge_v2_proposed_change | **NO_CHANGE** |

**Reasoning**: "scattering everywhere" implies multi-source lateral spread; min=3 is reasonable. Output 1 kf is degenerate. Rule and LLM agree (both fail). No defect.

### ood-poet-03 — "the cicadas weaving a curtain of sound around the porch"

| field | value |
|---|---|
| current_rule | 2.0 (sv=2, all static=0 because n_kfs≠1) |
| breakdown | n_kfs=3 vs spec [1,1] static; cib=0 (more than ±1 above max); dc/dr/ec all require len==1 in static mode → 0 |
| candidate_defect | **arguable** — spec marks this as static, but "weaving" lexically implies motion |
| defect_type | **label-question** (not rule-bug, not model-bug under current spec) |
| judge_v2_proposed_change | **NO_CHANGE** to rule; flag for label-review separately if redefinition needed |

**Reasoning**: LLM scored 6.0 (PASS) — likely interpreting "curtain weaving" as ambient/diffuse static texture and accepting multi-source as legitimate spatial spread. Rule strictly enforces spec. The disagreement is genuine, but the resolution is *not* a rule change — it is a question of whether the fixture label is correct. Changing the rule to be lenient on static-overshoot would weaken its discriminative power on actually-failing cases (e.g., ood-poet-01 outputting 5 kfs would also pass). **Recommendation**: defer to E3 (held-out expansion will dilute the contribution of this single ambiguous prompt).

### ood-kren-01 — "왼쪽에서 오른쪽으로 자동차가 지나간다"

| field | value |
|---|---|
| current_rule | 0.0 (sv=0 wrap-jump gate) |
| breakdown | output az: -π → +π, jump=2π > π → `_structural_validity` returns 0; cascades all 5 criteria to 0 |
| candidate_defect | **investigated and rejected** per ralplan §F2 invalidation |
| defect_type | **model-fail + LLM-judge-fail** (output is genuinely degenerate per `binaural.py:23` convention; LLM accepted text intent without applying spatial convention) |
| judge_v2_proposed_change | **NO_CHANGE** |

**Reasoning**: Per `binaural.py:23` ("az > 0 = RIGHT"), both -π and +π are "behind". A -π→+π jump represents a static-behind output, not a left→right pass. The wrap-margin gate is correct; the LLM=9.0 is the actual error (semantic acceptance without spatial-convention check). Removing the wrap-gate would silently pass other genuine wrap-confused outputs. **No rule change**. (Separate note: LLM-judge could be improved to apply the binaural convention, but that is a different instrument and out of scope here.)

### ood-edge-03 — "a sound that exists only in dreams, drifting past behind"

| field | value |
|---|---|
| current_rule | 3.0 (sv=2, cib=1, dc/dr/ec=0) |
| breakdown | n_kfs=1 vs spec [2,6]; cib=1.0 (graceful credit at mn-1); dc/dr/ec all 0 because lateral direction with <2 kfs cannot be scored |
| candidate_defect | none |
| defect_type | **model-fail** (single-keyframe collapse on multi-kf spec) |
| judge_v2_proposed_change | **NO_CHANGE** |

**Reasoning**: "drifting past behind" is lateral motion; min=2 is conservative. Output 1 kf collapses to static and rule correctly partial-credits structure but zeros all dynamic criteria. LLM also fails (2.0). No defect.

## Aggregate audit verdict

| dimension | count |
|---|---:|
| reproducible rule-judge defects (would change verdict on re-judge) | **0** |
| label-questions (spec arguable, but not rule-bug) | 1 (poet-03) |
| model+LLM-judge bugs (rule correct, both other signals wrong/inconsistent) | 1 (kren-01) |
| pure model-fails (rule correctly fails) | 3 (meta-05, meta-07, edge-03) |

## Routing implication for Step 1 gate

Per `docs/v2_phase4_section5_ralplan.md` Step 1 gate routing table:

| audit outcome | next step | this audit |
|---|---|---|
| ≥2 reproducible judge defects → judge_v2 worth implementing | Step 2 | ✗ (0 defects) |
| 0–1 defects AND R1 power roadmap accepted → expand held-out | Step 4 | **✓ candidate** |
| 0 defects AND user prefers GPU lever | Step 3 | available |

**Recommended route**: **Step 4 (E3 + held-out expansion)** — 0 reproducible rule-judge defects means judge_v2 (Step 2) yields no AC movement. The dominant failure mode is "model outputs 1 keyframe regardless of spec" (3/5 of persistent fails: meta-05, meta-07, edge-03), which neither E1 (per-seed-cap) nor E4 (judge_v2) addresses. The remaining failures are kren-01 (model+LLM bug, no rule fix) and poet-03 (label-question, dilutes under expansion).

**Step 3 (E1 global cap removal) is NOT ruled out** — it remains the strongest *training-side* lever, and the user may prefer to test whether higher data density on `kr_en`/`long`/`metaphor` shifts the single-keyframe prior. Per ralplan, this is an explicit user-veto gate.

## Next action

Pair this audit with Step 1b (`docs/v2_ac1_redefinition_draft.md`) for joint user review at Step 1 gate. No autonomous progression past the gate (ralplan: "User has explicit veto at this gate; do not auto-fall-through.").
