# C9 Diversity-Weighted SFT — Architect Re-Review (ITERATION 2)

**Plan**: `.omc/plans/c9-diversity-sft-plan.md` (711 lines, DELIBERATE mode, **ITERATION 2**)
**Iteration 1 review**: `.omc/plans/c9-architect-review.md` (verdict: ITERATE; F1/F2/F3/F4/F5/F6 + Edit-6)
**Reviewer lane**: Architect (read-only)
**Verdict**: **APPROVE** — all six iteration-1 blockers are mechanically verified resolved; one minor textual inaccuracy (AC-8 wall-time provenance wording) and one minor numeric drift (union count off by ~1pp due to std-formula choice) flagged as **non-blocking nits** for Critic awareness, not for re-iteration.

---

## 1. Verification log — each F-blocker

### F1/F6 — Upsample math wrong by ~2×, hypothesis not delivered

**Claimed iteration-2 fix**: switched to multi-track-only selection; |S|=310, v9=2180 at 4×; post-upsample MT share 56.9%; AC-3 bound [2100, 2250]; AC-5 ≥ 0.55.

**Architect re-verification** (re-ran the audit on `eval/train_data_v6.jsonl`):

| Metric | Plan claim (iter 2) | Architect re-audit | Status |
|---|---|---|---|
| total v6 records | 1250 | 1250 | ✓ |
| multi-track (n_tracks ≥ 2) | 310 (24.8%) | **310 (24.8%)** | ✓ |
| dist_std ≥ 0.10 (track 0) | 783 (62.6%) | 802 (64.2%) | Δ +19 (see §3 nit) |
| gain_std ≥ 0.10 (track 0) | 916 (73.3%) | 940 (75.2%) | Δ +24 (see §3 nit) |
| el_std ≥ 0.10 (track 0) | 468 (37.4%) | 486 (38.9%) | Δ +18 (see §3 nit) |
| Union (≥1 of 4) | 1066 (85.3%) | 1083 (86.6%) | Δ +17 (see §3 nit) |
| v9 size at 4× multi-track-only | 2180 | **2180** | ✓ (load-bearing) |
| Post-upsample MT share (multi-track-only) | 56.9% | **56.9%** (4×310/2180) | ✓ (load-bearing) |
| AC-3 bound [2100, 2250] contains 2180 | yes | **yes** | ✓ |
| AC-5 target ≥ 0.55 (claim 0.569) | yes | **yes** (56.9% > 55%) | ✓ |

**Verdict on F1/F6**: **VERIFIED RESOLVED**.
- The load-bearing claim (multi-track-only selection, |S|=310, v9=2180, MT share 56.9%) reproduces exactly.
- The minor union-count drift (1066 vs 1083) is an artifact of population-std vs sample-std (Bessel correction) and **does not affect any plan decision** — Iteration 2 explicitly *rejected* the union as primary, so its exact count is now only diagnostic. The plan transparently re-uses Architect iteration-1's numbers verbatim, which is acceptable since they round to the same percentages.
- "`len(assistant_array) ≥ 2`" claim verified: each v6 record has `messages` (user+assistant); assistant content parses as JSON array of `{label, keyframes:[...]}` dicts; `len(array) ≥ 2` is the correct multi-track predicate (record 0 manually inspected — single-track "silence" with len=1).
- Hypothesis-delivery check: 56.9% **cleanly crosses majority parity** (≥50%); the iteration-1 framing "rebalance minority to majority" is now mechanically delivered.

### F2 — Val-loss diagnostic mechanically infeasible

**Claimed iteration-2 fix**: Edit-2b adopted — val-loss diagnostic dropped; output-diversity-triple count + novelty fingerprint added as memorization detectors; AC-16 NEW; R2 mitigation revised; Principle 4 preserved.

**Architect re-verification**:
- Re-read `train/distill.py` end to end: still no train/val split mechanism. `_build_parser` (lines 253–291) has no `--val-data` flag. The `train` function (lines 87–250) has a single DataLoader built from `load_jsonl(data_path)` (line 125, 175–181) with no second loader, no eval loop, no per-step val loss logging. **Iteration-1 finding confirmed: any val-loss diagnostic still requires a trainer patch.**
- Plan §3.2 "Must NOT Have" now explicitly lists "No `train/distill.py` patch (per Edit-2b — val-loss diagnostic dropped; Principle 4 preserved)." Plan §5 Phase 5 monitor list no longer mentions val loss. Plan §10 observability block has "(REMOVED iteration 2: val loss curve...)" annotation. AC-16 NEW (line 509) requires "train loss endpoint + output-diversity-triple-count + novelty-fingerprint ratio. No closure-claim 'no memorization' is permitted without these three signals reported."
- Disclosed-weakness note present in §4 Q3 ("the R1' output-diversity check is a *post-training* signal and only fires if the model actually emits multi-track outputs"). Honest about the narrower detection envelope.

**Verdict on F2**: **VERIFIED RESOLVED**. Principle 4 holds; trainer untouched.

**Subsidiary concern — output-diversity-triple precise definition**:
- Plan defines the triple as `(n_tracks, dist_std_bucket, gain_std_bucket)` (line 402, 464, 509).
- Threshold: "≥ 3 to rule out memorization-mode-collapse" (closure template line 464).
- The **bucket definition** is referenced via open question (line 617): "Should output-diversity-triple bucketing for dist_std / gain_std use fixed bins (e.g., [0, 0.05, 0.10, 0.20, ∞]) or quantile bins? Default: fixed (more interpretable); revisit if degenerate."
- **Concern**: this leaves bucketing as executor-discretion. With ≥3 triples as the bar and only 20 R1' outputs, the metric is sensitive to bucket choice — e.g., 3 fixed bins on dist_std × 3 on gain_std × 2 on n_tracks = 18 cells, and "3 unique triples" out of 18 possible is a weak bar. **However** this is a *closure-doc* attribute (post-hoc, executor-side), not a plan-side soundness defect. Acceptable for APPROVE as long as Critic flags that the executor must commit to the bucket definition *before* generating the eval (else post-hoc bucket choice is p-hacking).

### F3 — Audit snippet schema mismatch

**Claimed iteration-2 fix**: snippet rewritten with `"text"` key + top-level list + `assert len(r1_texts) == 20` guard.

**Architect re-verification** (read `tests/fixtures/ood_prompts_r1_expansion.json` lines 1–25):
- Top-level structure: Python list (verified `type=list`, `len=20`).
- Each dict has keys `{id, category, text, expected_mode, direction, min_keyframes, max_keyframes}`.
- The prompt content is in the `"text"` field — verified by inspection (line 2: `"text": "moonlight pooling silently on the windowsill"`).
- All 20 `text` values unique (set cardinality = 20).
- **Plan §4 Q5 snippet (lines 231–250) uses the correct keys**: `r1 = json.load(...)`, `isinstance(r1, list)` assertion, `r1_texts = set(p['text'] for p in r1)`, `assert len(r1_texts) == 20`, and iterates `v9` records' `messages` extracting `role=user` content. This matches the verified schema exactly.
- Non-empty audit set assertion present (line 239: `assert len(r1_texts) == 20, ...`) — defends against silent-PASS-on-empty-set (the F3 failure mode).

**Note**: iteration-1 review proposed `p['prompt']` based on `eval/run_phase6.py:148` shorthand. Iteration-2 corrected to `p['text']` after directly reading the fixture. **Iteration-2's correction is the right one.** Plan §14 verification 3 (line 666) documents this exactly: "**Prompt text is in `\"text\"` (NOT `\"prompt\"` as iteration 1 plan assumed, NOT `\"id\"` as Architect §3.5 suggested — both Architect and iteration 1 had partial schema knowledge; iteration 2 uses the verified `\"text\"` key)**."

**Verdict on F3**: **VERIFIED RESOLVED**. Iteration 2 actually *corrected* Architect's iteration-1 partial-schema knowledge.

### F4 — `run_r1prime_run9.sh` doesn't forward decoding flags

**Claimed iteration-2 fix**: Phase 6 spec promoted to direct `eval/run_phase6.py` invocation with explicit `--temperature 0.3 --top-p 0.95 --repetition-penalty 1.1 --do-sample`.

**Architect re-verification** (read `eval/run_r1prime_run9.sh` lines 1–43):
- Line 21: `TAG="${1:-run9}"` — accepts only one positional arg (tag).
- Lines 34–41: invokes `eval/run_phase6.py` with flags `--adapter-path, --base-model, --max-new-tokens, --fixture-path, --out, --summary-out`. **No `--temperature, --top-p, --repetition-penalty, --do-sample` flags forwarded.** Iteration-1 finding confirmed.
- Plan §5 Phase 6 (lines 371–391) uses **direct `eval/run_phase6.py` invocation** with full flag set (primary T=0.3 P=0.95 R=1.1 do-sample, secondary T=0.0 greedy). Wrapper script not used.
- Plan §1.3 (line 103) explicitly states: "Driver: `eval/run_r1prime_run9.sh run12-c9` (tag-parameterized, exists, but **DOES NOT forward decoding flags** — F4 verified via `eval/run_r1prime_run9.sh:34-41`). Phase 6 invokes `eval/run_phase6.py` directly with C8-winning flags (per Edit-4)."
- AC-9 (line 502) explicit: "produced by direct `eval/run_phase6.py` invocation with `--temperature 0.3 --top-p 0.95 --repetition-penalty 1.1 --do-sample`."

**Verdict on F4**: **VERIFIED RESOLVED**.

### F5 — n=20 PASS gate statistically thin

**Claimed iteration-2 fix**: Edit-5b adopted — n=20 labeled PASS-provisional; n=100 BLOCKING gate; commit format `<PASS-provisional|PARTIAL|FAIL>`; AC-17 NEW.

**Architect re-verification**:
- Plan §4 Q7 (lines 265–286) explicitly: "n=20 verdict labeled PROVISIONAL; n=100 re-validation is the BLOCKING gate before downstream routing claims."
- Plan §5 Phase 7 gate table (lines 408–413) routes PASS-provisional → "Opens C9.0 (n=100 re-validation) as next blocking action; **no routing claim until n=100 lands**."
- Plan §3.2 "Must NOT Have" (line 144): "No downstream routing claim ('DPO deprioritized', 'C9.1 ablation opens') from n=20 alone; n=100 is the blocking gate (per Edit-5b)."
- Plan §5 Phase 8 commit message (line 435): `feat(v2.1): C9 — diversity-weighted SFT, <PASS-provisional|PARTIAL|FAIL>` — matches required format.
- AC-14 (line 507) cites this exact format.
- AC-15 (line 508): "PASS-provisional explicitly labeled as such (not bare PASS) in closure header + commit message + ADR row."
- AC-17 NEW (line 510): "Closure doc §6 pre-registers n=100 re-validation as the blocking gate before any downstream routing claim. If verdict is PASS-provisional, the ADR row update cites C9.0 as the next blocking ralplan, not as a soft follow-up."

**Verdict on F5**: **VERIFIED RESOLVED**. The provisional-label + blocking-n=100 structure is implemented consistently across §4 Q7, §3.2, §5 Phase 7, §5 Phase 8, AC-14/15/17, §8 R6, §9 Scenario 3, §11 ADR Consequences/Follow-ups.

### Edit-6 — Beam-on-run12-c9 pre-register

**Claimed iteration-2 fix**: C8.2 added in §11 ADR Follow-ups + closure template §7 + AC-18 NEW.

**Architect re-verification**:
- §4 Q6 (line 263): "**Iteration 2 addition (Edit-6)**: pre-register beam-on-run12-c9 as a post-C9 follow-up... Tag: **C8.2 (beam-on-run12-c9, post-C9-PASS or post-C9-PARTIAL)**. Predicate: C9 closes with non-FAIL status."
- §6 closure template (line 472): "## 7. C8.2 pre-registration: beam-on-run12-c9 (per iteration 2 Edit-6)" — section present.
- AC-18 NEW (line 511): "Closure doc §7 pre-registers C8.2 (beam-on-run12-c9) as a post-C9-non-FAIL follow-up."
- §11 ADR Follow-ups (line 600): "**C8.2 (beam search on run12-c9) — pre-registered post-C9-non-FAIL (new in iteration 2 Edit-6).**"

**Verdict on Edit-6**: **VERIFIED RESOLVED**.

---

## 2. Additional architect verifications (from review brief)

### 2.1 Scenario 2′ NEW (LoRA-capacity bottleneck) — concrete or hand-wave?

Plan §9 Scenario 2′ (lines 545–550):
- *Signature*: "pass_rate at C8-winning drops to 0.65, multi_track_ratio stays flat at ~0.05, train loss endpoint stays at ~1.6 (similar to run9, no collapse), output-diversity-triple count is moderate (~2 distinct triples on the few multi-track outputs)."
- *Detection*: "train loss endpoint flat (NOT memorization signature); R1' multi-track outputs malformed or low-quality (rule-judge fails them); single-track prompts also showing degradation."
- *Disambiguation*: "Closure doc §8 must explicitly enumerate both readings and pre-commit to the interpretation that has lower a priori support given run11 already falsified r=32. If unclear, route to C9.r (LoRA rank ablation at fixed v9 corpus) as a separate ralplan before claiming hypothesis falsification."

**Verdict**: Concrete enough to be actionable. The "flat-train-loss + low-mtr" signature is a real signal (distinguishes from Scenario 1 memorization where train loss collapses). The escape hatch (open C9.r ralplan if ambiguous) avoids forcing a premature falsification claim. **Acceptable.** Mild nit: "lower a priori support" is left to the closure-doc author to define — Critic could push for a quantitative posterior prior, but this is post-hoc adjudication, not plan-soundness.

### 2.2 R9 NEW — trigger condition and mitigation

Plan §8 R9 NEW (line 527):
- *Trigger*: "FAIL misread as 'data lever doesn't work' when real cause is bottleneck"
- *Mitigation*: "Closure doc §8 (NEW per iteration 2 §0 tradeoff 3) addresses both readings. If R1' shows multi-track at greedy (weights moved) but pass_rate regression, the bottleneck reading is more likely. If both stay flat, the lever reading is more likely. Treat as interpretive risk, not blocker."

**Verdict**: Trigger and mitigation both present. Mitigation is *interpretive* (closure-doc adjudication), not *operational* (no abort condition). Defensible because R9 is an interpretation risk, not a procedural risk. **Acceptable.**

### 2.3 AC-3 bound [2100, 2250] tight enough?

Math:
- Expected v9 size = 1250 + 3×310 = 2180.
- Bound = [2100, 2250]; window width = 150; tolerance = ±70 around 2180 (±3.2%).
- "4× upsample" interpretation: 1 original copy + 3 extra copies = 4 total copies of each multi-track record. Net adds = 3×310 = 930. v9 = 1250 + 930 = 2180. ✓
- **Tight enough** to catch off-by-one bugs (e.g., 5× would give 2490, far outside; 3× would give 1870, far below). ✓

The review brief noted: "1250 + 3×310 = 2180 if '4× upsample' means 'include the original + 3 extra copies.' If '4× upsample' means '4 total copies of each minority', that's 1250 - 310 + 4×310 = 2180." Both interpretations converge on 2180 — they're the same arithmetic. The plan is consistent (§4 Q1 line 170: "v9 size = 1250 + 3×310 = **2180** records"; Phase 2 module: "v6 ∪ {3 verbatim copies of each record in S}"). ✓

**Verdict**: AC-3 bound is well-sized. The plan's math is internally consistent.

### 2.4 Output-diversity-triple as memorization detector — precise enough?

Plan defines:
- Triple = `(n_tracks, dist_std_bucket, gain_std_bucket)` on R1' outputs (line 402).
- Bar = "≥ 3 unique triples to rule out memorization-mode-collapse" (line 464).
- Bucket definition: **deferred to open question** (line 617).

**Concern**: With ≥3 triples as the bar and only 20 R1' outputs, the metric is sensitive to bucket choice. If executor uses `[0, ∞]` (one bucket each on std), the entire space is `2 × 1 × 1 = 2` cells, and "≥ 3" is unreachable. If executor uses `[0, 0.05, 0.10, 0.20, ∞]` (4 bins each on std × 2 n_tracks values), the space is `2 × 4 × 4 = 32` cells, and 3 unique triples on 20 outputs is statistically expected even under uniform random sampling.

**Mitigation present in plan**: §12 open question (line 617) commits to "fixed bins" default as more interpretable. **However the bin edges are not yet pre-specified.** Combined with the novelty-fingerprint check (line 403–404) — which is a *binary* memorization signal independent of bucket choice — the detector is acceptable for APPROVE but the bin edges should be locked before executor runs (else post-hoc bucket choice is p-hacking).

**Nit for Critic / executor**: lock the bin edges in the closure-doc template *before* eval, not after. Architect proposes default: `n_tracks ∈ {1, 2, 3+}`, `dist_std ∈ [0, 0.05, 0.10, 0.20, ∞]`, `gain_std ∈ [0, 0.05, 0.10, 0.20, ∞]` → 3 × 4 × 4 = 48 cell space; 3 unique triples on 20 outputs is a meaningful bar (random-uniform expectation per cell = 0.42; 3 unique cells = clustering signal).

**Verdict**: Acceptable for APPROVE; flag to Critic that executor should pre-register bin edges to avoid post-hoc adjudication.

### 2.5 AC-8 wall-time scaled from 6h → 4.5h — math error?

**Review brief concern**: "v9 is 2180 records vs v6 1250 records — about 1.7× more steps at same batch/grad-accum. Same hyperparams. Should be ~10h, not 4.5h. Did the planner make a math error here?"

**Architect re-verification**:
- Documented run9 wall-time on 1250 records: **not found** in any closure doc or `.omc/state/`. The run9 closure (`docs/v2_phase4_section5_step1_run9_closure.md:27`) reports "Total steps: 468" but no wall-time. Plan claim "run9 ratio of 6h/1250 records scaled" (line 172) is **textually imprecise** — there is no documented "6h on run9."
- ADR row C9 (`docs/v2.1_capacity_track_adr.md:111`) budgets "**~6 GPU-h, ~0.5d dev**" for C9. This budget was **sized for ~3000 records** (the ADR's "~3000 records" claim).
- Recomputing: `6h × 2180/3000 = 4.36h ≈ 4.5h`. ✓ The math is *numerically* defensible — the "4.5h" is the **ADR budget scaled to the actual v9=2180 record count**, NOT a scaling of run9's measured wall-time.
- **Alternative scaling against run9** (if run9 actually took 6h on 1250 records, which is undocumented): `6h × 2180/1250 = 10.46h`. That would *exceed* the 6h budget but stay under the 12h hard abort.

**Verdict on AC-8 math**: **Numerically defensible** (ADR budget × records ratio = 4.36h), but the plan's wording **"run9 ratio of 6h/1250 records scaled"** is **misleading** — there is no documented run9 6h figure. The correct phrasing is "ADR budget (6h sized for ~3000 records) scaled to v9=2180 records → ~4.4h."

**This is a MINOR textual nit, NOT a blocker.** The 12h hard abort (line 148, 362) provides operational safety regardless: if wall-time actually runs ~10h (the "run9 scaling" interpretation), the run completes within abort; if it runs ~4.5h (the ADR-budget scaling), the run completes well within budget. The 6h budget header is *preserved* for safety margin (line 26, 98, 148) and the 2× hard abort (12h) is preserved (line 148). The "actual 4.5h" is a *prediction*; the plan does not bind execution to that prediction.

**Recommendation to planner (post-APPROVE, not iteration-blocking)**: clarify in §1.2 wall-time line that the 4.5h is "budget scaled to corpus size," not "run9 wall-time scaled." Or, ideally, look up the actual run9 wall-time from W&B (`paik402/claude-text2traj/runs/ky3ke84o`) and substitute. This is a 1-line edit, not worth re-iterating.

### 2.6 §14 Changelog completeness

Plan §14 (lines 641–711) maps each F-blocker to a fix table (lines 680–690) with explicit plan-section citations. Spot-checked:
- F1/F6 → §0 Options, §1.1, §1.2 wall-time, §2.1, §3, §4 Q1, §4 Q2, §5 Phase 2 module API, §5 Phase 3 verify, §7 AC-3/AC-5, §11 ADR, §14 verification 1. ✓
- F2 → §0 Principles 4, §3, §4 Q3, §5 Phase 5, §7 AC-16, §8 R2, §9 Scenario 1, §10 observability, §11 ADR Why, §12, §14 verification 2. ✓
- F3 → §0 Principles 5, §4 Q5, §5 Phase 2/3, §7 AC-4, §10, §14 verification 3. ✓
- F4 → §1.3, §2 obj 4, §5 Phase 6, §7 AC-9, §8 R8, §14 verification 4. ✓
- F5 → §0 Drivers 3, §2 obj 5, §3, §4 Q7, §5 Phase 7/8, §7 AC-14/15/17, §8 R6, §9 Scenario 3, §11 ADR. ✓
- Edit-6 → §4 Q6, §6 closure §7, §7 AC-18, §11 ADR Follow-ups. ✓

Verifications cited as performed against repo artifacts in §14 lines 645–677 (audit numbers, distill.py, fixture, wrapper script). Each cited file:line was independently re-verified by Architect.

**Verdict**: §14 changelog is **complete and accurate**.

### 2.7 No new architectural problems introduced

Re-scanned iteration-2 plan for scope creep / new principle violations / new soundness gaps:

- **Scope creep**: NONE. The iteration tightens scope (4-axis union → multi-track-only) and removes one diagnostic (val-loss). Net LOC delta of plan-implied code is *smaller* than iteration 1, not larger.
- **New principle violations**: NONE. Principle 4 (no trainer patch) is now strictly held; iteration 1's implicit violation is closed.
- **New soundness gaps**:
  - (minor) Output-diversity-triple bin edges deferred to open question (§2.4 above). Mitigated by novelty-fingerprint binary check.
  - (minor) AC-8 wall-time wording imprecise (§2.5 above). Operationally safe due to 12h hard abort.
- **New ADR Follow-ups added**: C8.2 (beam-on-run12-c9 post-C9), C9.r (LoRA rank ablation if Scenario 2′ triggers), continuous-weight upsample. All conditionally-triggered, none consume budget pre-emptively.

---

## 3. New issues found in iteration 2

### Nit-1 (NON-BLOCKING) — Union-count numeric drift

Iteration-1 review reported union count = 1066 (85.3%); Architect re-audit reports 1083 (86.6%). Difference ~17 records / ~1.3pp. Likely cause: population-stdev (`numpy.std(ddof=0)`) vs sample-stdev (`statistics.stdev(ddof=1)`). At keyframe-array lengths of 2–4, this matters.

**Why non-blocking**: Iteration 2 *rejected* the union as primary, so the exact union count is now diagnostic only. The load-bearing multi-track count (310) reproduces exactly.

**Recommendation**: Planner should re-run audit at execution time with a documented std formula choice; the executor's upsampler implementation should pick one and stick. Open question §12 should add a row for std formula.

### Nit-2 (NON-BLOCKING) — AC-8 wall-time provenance wording

§1.2 (line 172) says "SFT wall-time ≈ 4.5 GPU-h (run9 ratio of 6h/1250 records scaled)". The "6h/1250" is **not a documented run9 measurement** — it's the ADR row C9 budget scaled to corpus size. The textually-correct provenance is "ADR §3 row C9 budget (6 GPU-h, sized for ~3000 records) scaled to v9=2180 records → ~4.4h."

**Why non-blocking**: The 12h hard abort (line 148, 362) provides operational safety regardless of which scaling is intended. The 6h header budget is preserved.

**Recommendation**: 1-line edit clarifying the scaling basis. Not worth a re-iteration cycle.

### Nit-3 (NON-BLOCKING) — Output-diversity-triple bin edges deferred

Plan defers `(dist_std_bucket, gain_std_bucket)` bin edges to open question §12 line 617. With ≥3 triples on 20 outputs as the bar, the metric is sensitive to bucket choice. The novelty-fingerprint binary check (line 403–404) mitigates.

**Why non-blocking**: Closure-doc-side concern, not plan-soundness concern. The plan's commitment to "fixed bins (more interpretable)" + binary novelty check is sufficient as long as executor locks bin edges *before* eval.

**Recommendation**: Critic should require executor to pre-register bin edges in the closure-doc template before Phase 6 eval runs.

---

## 4. Synthesis — additional iteration-3 edits needed?

**None required for soundness.**

The three nits above are *post-APPROVE* improvements, not iteration-blockers. If Planner wants to fold them into iteration 3 unilaterally, the changes are:
1. Replace §1.2 line 172 wall-time wording with explicit ADR-budget-scaling provenance.
2. Add std-formula choice to §12 open questions.
3. Pre-specify output-diversity-triple bin edges in §6 closure template (instead of deferring to open question).

But Architect does NOT require these for APPROVE. Recommend Planner address as quality polish in the same commit as plan-promotion, OR defer to executor-side adjudication during Phase 6/7.

---

## 5. Steelman antithesis — scope rename?

**Review-brief question**: "The multi-track-only switch is itself a meaningful narrowing. The original 'diversity-weighted SFT' was a multi-axis intervention. Now it's 'multi-track-rebalance SFT.' Is this still C9 (as named in v2.1 ADR §3), or has the scope shifted enough that the closure should rename the experiment?"

**Architect analysis**:
- ADR §3 row C9 (`docs/v2.1_capacity_track_adr.md:111`): "Diversity-weighted SFT — upsample multi-track + dist/gain-varying examples 4× → ~3000 records, same r=16 q,v recipe."
- The ADR spec literally names **two** axes: "multi-track" AND "dist/gain-varying." Iteration 2 narrows to multi-track only. The dist/gain/el axes become diagnostics, not selection criteria.

**Is this a rename-worthy scope shift?**

**Arguments FOR rename** (e.g., to "C9 — Multi-track Rebalance SFT"):
- The hypothesis under test is now sharper: "is the multi-track attractor specifically class-imbalance-driven?" — not the broader "is mode collapse data-distribution-driven across all 4 attractors?"
- Future ralplans (C9.dx, C9.gx, C9.ex named in §11 ADR Follow-ups) imply the broader "diversity-weighted" concept is now distributed across multiple C9.* siblings, with C9 itself being the multi-track-axis sibling.
- A FAIL on this C9 falsifies "multi-track is class-imbalance-driven" — it does NOT falsify "mode collapse is data-distribution-driven on dist/gain/el axes." Closure-doc reasoning should not over-claim.

**Arguments AGAINST rename**:
- The ADR row name is the *predicate label* (C9), not the *hypothesis-specific name*. Renaming would create a discontinuity with v2.1 ADR §3.
- The C8 closure already named multi-track as the specific gate-blocker; "diversity-weighted SFT targeting the gate-blocker" is a defensible reading of the ADR row.
- The plan §1.1 already sharpens the hypothesis text to "re-balance the training distribution so the **multi-track minority class** appears at majority parity" (line 79) — the body-level naming is already adjusted; only the row-header name is unchanged.

**Architect judgment**: **No rename required**. The C9 *identifier* should stay; the *hypothesis statement* (in plan §1.1, in the closure doc §2 verdict) should be precise about the multi-track-axis scope. The future C9.dx/gx/ex follow-ups are named consistently — they are children of C9, not separate experiments. ADR continuity preserved.

**Recommendation to Critic**: ratify the multi-track-only sharpening as the *iteration-2 implementation* of ADR §3 row C9, with the closure-doc hypothesis statement (not the identifier) carrying the scope-narrowing language.

---

## 6. Principle violations (DELIBERATE mode review) — Iteration 2

| Principle | Iteration 1 status | Iteration 2 status | Notes |
|---|---|---|---|
| Single-variable invariant (data only changes) | HOLD | **HOLD** | Adapter recipe still frozen at run9 values. Decoding-at-both-policies preserves greedy isolation. |
| Brownfield discipline (reuse existing modules) | **VIOLATED (implicit, F2)** | **HOLD** | Edit-2b dropped the val-loss diagnostic; no trainer patch required. F2 resolved. |
| v2.1 ADR §4 no-spend until ralplan'd | HOLD | **HOLD** | This ralplan IS the signoff. Plan correctly defers Phase 5 (GPU spend) behind Phases 1–4 (zero spend). |
| pytest -m 'not live' ≥ 288 before commit | HOLD | **HOLD** | AC-13 unchanged. |
| Contamination preserved by construction + audit gate | **PARTIAL (F3)** | **HOLD** | Audit snippet schema corrected (F3 resolved); non-empty audit-set assertion added. |
| Single A-style closure commit | HOLD | **HOLD** | AC-14 updated to PASS-provisional format; structure unchanged. |

**Verdict**: All six principles HOLD in iteration 2. Iteration 1's two violated/partial principles (brownfield F2, contamination F3) are now resolved.

---

## 7. Architect verdict

**APPROVE.**

All six iteration-1 blockers (F1/F2/F3/F4/F5/F6 + Edit-6) are **VERIFIED RESOLVED** by mechanical re-audit against the repo. The load-bearing claims (multi-track count 310, v9 size 2180, post-upsample MT share 56.9%, AC-3 bound [2100, 2250], no trainer patch, fixture `"text"` key, direct `run_phase6.py` invocation, PASS-provisional + n=100 blocking, C8.2 pre-registration) all reproduce exactly.

Three non-blocking nits (Nit-1 union-count drift, Nit-2 AC-8 wall-time wording, Nit-3 output-diversity bin edges) are documented for Critic and executor awareness but do **not** require iteration 3:

- Nit-1: numeric drift is in a now-diagnostic-only metric; does not affect any plan decision.
- Nit-2: operationally safe due to 12h hard abort; 1-line wording fix at quality-polish stage.
- Nit-3: closure-doc-side concern; can be locked at executor pre-registration time.

No new architectural problems, no new principle violations, no scope creep. The multi-track-only narrowing is a sharpening of ADR §3 row C9, not a scope rename — Architect ratifies the identifier-preserving, hypothesis-sharpening approach.

**Recommendation to Critic**: APPROVE for handoff to executor. Optionally flag the three nits as executor-side polish items in the Critic review.

---

## 8. References (file:line) — Iteration 2 verifications

- `/home/seung/mmhoa/claude_text2traj/.omc/plans/c9-diversity-sft-plan.md` — iteration-2 plan, 711 lines
- `/home/seung/mmhoa/claude_text2traj/.omc/plans/c9-architect-review.md` — iteration-1 review
- `/home/seung/mmhoa/claude_text2traj/eval/train_data_v6.jsonl` — 1250 records; re-audit confirms 310 multi-track, 1083 union (vs plan's 1066 — Nit-1)
- `/home/seung/mmhoa/claude_text2traj/train/distill.py:18-330` — full trainer; no train/val split mechanism (F2 confirmed)
- `/home/seung/mmhoa/claude_text2traj/train/distill.py:253-291` — `_build_parser`, no `--val-data` flag
- `/home/seung/mmhoa/claude_text2traj/tests/fixtures/ood_prompts_r1_expansion.json` — 20 dicts, `"text"` key confirmed (F3)
- `/home/seung/mmhoa/claude_text2traj/eval/run_r1prime_run9.sh:21,34-41` — TAG only, no decoding flags forwarded (F4 confirmed)
- `/home/seung/mmhoa/claude_text2traj/eval/run_phase6.py` — direct invocation target for Phase 6
- `/home/seung/mmhoa/claude_text2traj/docs/v2.1_capacity_track_adr.md:110-112` — C9 ADR row (predicate label preserved)
- `/home/seung/mmhoa/claude_text2traj/docs/v2_phase4_section5_step1_run9_closure.md:27` — run9 SFT total steps 468, final train/loss 1.63; **no wall-time documented** (Nit-2 context)
- `/home/seung/mmhoa/claude_text2traj/docs/v2.1_c8_decoding_sweep_closure.md` — C8 PARTIAL precedent for verdict semantics (F5)

