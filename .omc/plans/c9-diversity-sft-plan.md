# C9 — Diversity-Weighted SFT (Planner Pass, RALPLAN consensus, **ITERATION 3 / READY FOR EXECUTION**)

**Status**: **READY FOR EXECUTION (iteration 3, all Critic findings resolved inline)**
**Plan ID**: `c9-diversity-sft-plan`
**Mode**: RALPLAN consensus, **DELIBERATE** (pre-mortem + expanded test plan included; high-risk because this is the first weights-side falsification of the mode-collapse hypothesis and gates the §1.2 DPO branch)
**Author lane**: Planner (Architect re-review APPROVE iter-2 → Critic ITERATE iter-2 → Planner iter-3 in-flight precision corrections, no further re-review per Critic authorization)
**Iteration**: 3 (final; responds to Critic findings A1/A2/A3/A4/A5 with mechanical inline corrections; Architect-approved structure unmodified)
**Predicate**: v2.1 ADR §3 row C9 — "C8 FAIL/PARTIAL" → MET (C8 closed PARTIAL at commit `a462740`; `docs/v2.1_c8_decoding_sweep_closure.md`)
**Base commit**: `d538d6d` (main, clean)
**ADR row to update**: v2.1 ADR §3 row **C9**

---

## 0. RALPLAN-DR Summary (Architect/Critic alignment)

### Principles (5)

1. **Single-variable change**: data distribution only — adapter recipe, hyperparams, decoder remain run9-identical. (Decoding is reported at both greedy and C8-winning policy; the *primary* gate uses C8-winning for raw best-effort signal but the run9-vs-run12 isolation is preserved at greedy.)
2. **Falsify the mode-collapse hypothesis, not just "move the number"**: a numeric pass_rate ≥ 0.75 is necessary but not sufficient; we also require `multi_track_ratio ≥ 0.15`. A PASS that hits 0.75 with 0 multi-track is *not* a hypothesis confirmation — it is recategorized as PARTIAL.
3. **No-spend until ralplan'd** (v2.1 ADR §4): GPU budget capped at 6 GPU-h with explicit 2× abort trigger; preflight gates training start.
4. **Reuse, don't invent**: `train/distill.py`, `eval/run_phase6.py`, `eval/run_r1prime_run9.sh` (driver — *invoked by reference, decoding flags must be passed via direct `run_phase6.py` call per F4*), `train/run11_launch.sh` (template), `tests/fixtures/ood_prompts_r1_expansion.json`. The only new code is the upsampler and the launcher wrapper. **No `train/distill.py` patch** (per F2/Edit-2b — val-loss diagnostic dropped; output-diversity check on R1' is the memorization detector).
5. **Contamination is non-negotiable**: 0/20 R1' carry-over must be preserved in `train_data_v9.jsonl`; verified by Phase 4 §1 audit pattern before training. Audit reads the **real** fixture schema (top-level list of dicts with `"text"` key — verified, F3).

### Decision Drivers (top 3)

1. **Hypothesis isolation**: Did the model leave the multi-track attractor? Primary signal = `multi_track_ratio` on R1' n=20. C8 confirmed multi-track is the **specific** stuck attractor C9 must break. Iteration 2 sharpens selection to **multi-track-only** (per Edit-1) so the lever directly targets the gate metric. dist/gain/el std reported as *diagnostics*, not as selection criteria.
2. **Cost ceiling**: 6 GPU-h SFT + ~0.5d dev. Hard 2× abort (12 GPU-h) ⇒ diagnostic commit + ralplan revision. Inference eval is <1 GPU-h total at both decoding policies. (Iteration 2: corpus shrinks from 4448 → 2180 records, so wall-time drops to ~4.5 GPU-h; budget unchanged for safety margin.)
3. **Future routing**: C9 result gates the §1.2 (DPO) branch. PASS-at-n=100 → no DPO yet (cheaper lever worked); PASS-at-n=20-only → provisional (downstream blocked until n=100 re-validates, per Edit-5b/F5); PARTIAL → C10 (procedural synthesizer); FAIL → DPO || backbone (C3/C4/C5) becomes the next ralplan.

### Viable Options (≥2 with bounded pros/cons) — **ITERATION 2: thresholds re-derived against empirical |S|**

**Option A — 4× upsample of multi-track-only records (RECOMMENDED, baseline) — Iteration 2 default**
*Spec*: select records where `n_tracks ≥ 2` from v6; replicate 4× verbatim (1× original + 3× copies); concat with the v6 corpus. |S| empirical = **310**, v9 size = 1250 + 3×310 = **2180** records. Multi-track share post-upsample = (4×310)/2180 = **56.9%** — cleanly crosses parity. dist/gain/el std reported in audit JSON as diagnostics only.

- Pros: minimum-deviation falsification — answers "does class re-balancing on the *named stuck attractor* (multi-track) flip the model's output behavior?" with one bit. Single hyperparameter (upsample factor 4×). Inherits v6's 0/20 R1' contamination property (subset of v6). C8 already confirmed multi-track is the specific gate-blocker; this option targets that gate directly. Lower memorization surface than 4-axis union (2180 records vs 4448).
- Cons: identity replication (no augmentation) risks the SFT memorizing the multi-track cohort verbatim rather than learning the underlying distribution; held-out generalization unproven (mitigation: R1' n=20 output-diversity check per Edit-2b). dist/gain/el axes get no remediation — if those attractors are also weights-driven and C9 PASSes on multi-track but fails on dist/gain/el, the closure attribution will be "multi-track lever worked but dist/gain need separate intervention" rather than "single broad re-balance fixed everything."

**Option A′ — 4× upsample of 4-axis union (PREVIOUS Iteration 1 baseline; REJECTED in iteration 2)**
*Spec*: select records meeting ≥1 of {≥2 tracks, dist_std ≥ 0.10, gain_std ≥ 0.10, el_std ≥ 0.10}; replicate 4×. |S| empirical = **1066 (85.3%)**, v9 size = **4448**. Multi-track share post-upsample = **27.9%** — only marginally above 24.8% baseline.

- Pros: addresses all 4 named stuck attractors simultaneously.
- **Why rejected (F1/F6/Edit-1)**: the named hypothesis "rebalance minority to majority parity on multi-track" is **not delivered** at |S|=1066 — multi-track share rises only 24.8% → 27.9%, which does not cross parity. The "minority cohort" framing collapses when 85% of v6 qualifies as the "diversity cohort." AC-3 corpus bound `[2500, 3500]` from iteration 1 would have FAILED at actual ≈4448. Diffuses the C9 lever across axes when C8 specifically named multi-track as the gate-blocker.

**Option B — 4× upsample of multi-track records with augmentation (label permutation + numeric jitter)**
*Spec*: same selection as A, but each replicated record gets one of: track-label permutation (shuffle source order), small numeric jitter (±2% on `dist`/`gain`, ±0.05 rad on `az`), or both, with the original kept.

- Pros: less memorization risk; minority manifests as a *region* of the output space rather than 4 exact points.
- Cons: two-variable change (data + augmentation policy). Loses isolation: if PASS, ambiguous between "re-balancing worked" and "augmentation worked."

**Option C — 2× upsample of multi-track records (smaller, conservative)**
*Spec*: same selection as A but 2× replication; corpus size = 1250 + 310 = 1560. Multi-track share post-upsample = (2×310)/1560 = 39.7% — does not cross parity.

- Pros: lower memorization risk; ~3 GPU-h.
- Cons: signal weaker — if PARTIAL, ambiguous between "needed more upsample" and "needed different lever."

**Decision**: **Option A (4× upsample of multi-track-only records)**. Rationale: iteration 1's union selection failed to deliver its own hypothesis (post-upsample multi-track share 27.9% ≠ parity). Multi-track-only selection (|S|=310) cleanly crosses parity at 4× (56.9%), targets the specific C8-confirmed stuck attractor, and reduces memorization surface. If Option A PASSes, Option B becomes a follow-up to test augmentation effect. If Option A FAILs, mode-collapse-on-multi-track is partially falsified and routing moves to C10 (procedural synthesizer). Option C is dominated by A on signal strength at marginal cost reduction.

### Tradeoff tensions acknowledged (Architect §2)

1. **Upsampling = duplication, not augmentation**: token-CE on duplicated records is informationally equivalent to constant sample-weighting (no new gradient direction beyond the first epoch). We defend duplication on simplicity + composability grounds: it reuses the existing trainer with zero code surface, the v2.1 ADR §3 row C9 spec literally names "upsample 4×," and Option B is pre-registered as the augmentation follow-up if memorization-PARTIAL emerges (pre-mortem Scenario 1). Disclosed in §9.
2. **Thresholded selection cliff**: in iteration 1's union proposal, records just below dist_std=0.10 would get 0× upsample, just above get 4× — a 40× weighting cliff across a 2% threshold gap. Iteration 2 sidesteps the issue for dist/gain/el (those axes are no longer selection criteria), but the multi-track selection has the same shape: `n_tracks=1` records get 1×, `n_tracks=2` records get 4×. Acknowledged; continuous weighting (e.g., `weight ∝ 1 + 3 × min(1, n_tracks/2)`) is reserved as future work, named in §11 ADR Follow-ups.
3. **Frozen LoRA recipe vs. effective task diversity (interpretive risk)**: post-upsample, multi-track records become ~57% of training mass. With `lora_r=16, q,v` (~9.4M trainable params), the effective fit budget is fixed. If a FAIL emerges, the cause could be (a) "data re-balancing does not flip the attractor" or (b) "r=16/q,v cannot fit two roughly-equal-mass output modes." These two readings have similar loss-curve signatures. **The closure doc §4 must address both readings before claiming hypothesis falsification.** Captured in §9 pre-mortem Scenario 2′ (NEW).

---

## 1. Context

### 1.1 Why C9 exists

C8 (decoding sweep on run9, 24-cell grid over T × P × R) closed PARTIAL:
- Best pass_rate cell: **T=0.3, P=0.95, R=1.1 → pass_rate = 0.800** (≥ 0.75 gate MET)
- Best multi_track_ratio cell: **T=1.0, P=0.9, R=1.1 → mtr = 0.100** (< 0.15 gate NOT MET)
- **No single cell met both gates** → decoding alone can recover ~10pp of aggregate pass_rate but **cannot break the multi-track attractor**.

Reading (per `docs/v2.1_c8_decoding_sweep_closure.md` + `docs/v2_mode_collapse_diagnostic.md`):
- Multi-track collapse is in the **weights**, not the decoder.
- v6 training corpus has 24.8% multi-track records (310 of 1250) but the trained model emits 0/20 multi-track on R1'.
- Token-CE loss provides no gradient pressure away from the majority class (single-track, dist=0.5, gain=0.8, el=0, single-kf).

C9 hypothesis (iteration 2, sharpened): **re-balance the training distribution so the multi-track minority class appears at majority parity (≥50%) in the SFT corpus**. If the model now emits multi-track on R1' n=20 (mtr ≥ 0.15) without losing pass_rate (≥ 0.75 at C8-winning), the mode-collapse-on-multi-track is data-distribution-driven and DPO is not needed for this axis. If it does not, the collapse is loss-function-driven and DPO/backbone become the next ralplans. The 3 secondary axes (dist/gain/el) are reported as diagnostics; if they also move, that is bonus signal; if they don't, multi-track-axis C9.1 is a separate follow-up.

### 1.2 Adapter recipe (frozen, run9-identical per v2.1 ADR §3)

| Param | Value | Rationale |
|---|---|---|
| Base model | `Qwen/Qwen2.5-3B-Instruct` | run9 baseline |
| `lora_r` | **16** | run11 falsified r=32 (deepened collapse) |
| `target_modules` | **q_proj,v_proj** | run11 falsified all-linear |
| `lora_alpha` | 32 | run9 |
| `batch_size` | 1 | run9 |
| `grad_accum` | 8 | run9 |
| `max_length` | 2048 | run9 |
| `lr_warmup` / `lr_main` | 5e-5 / 1e-4 | run9 |
| `epochs` | 3 | run9 |
| `seed` | 42 | run9 |
| Quantization | 4-bit QLoRA | run9 |
| GPU | RTX 2080 Ti (GPU0) | v2.1 ADR R5 |

Trainable params expected: ~9.4M (same as run9).

SFT wall-time estimate: ~2.6 GPU-h on 2180 records × 3 epochs (run9 took 92 min
on 1250 records at r=16/q,v recipe — measured from wandb run-20260506_161407
start to train/adapters/run9/final_epoch3 mtime 17:46:04; data-linear scaling
to 2180 gives 1.53h × 2180/1250 = 2.67h). Budget retained at 6 GPU-h for
safety margin (~2.3× expected); hard abort at 12 GPU-h (~4.6× expected).

### 1.3 Eval protocol (frozen)

- Fixture: `tests/fixtures/ood_prompts_r1_expansion.json` (R1' n=20, **verified schema: top-level list of 20 dicts, prompt text in `"text"` key, NOT `"prompt"` or `"id"`**, F3).
- Driver: `eval/run_r1prime_run9.sh run12-c9` (tag-parameterized, exists, but **DOES NOT forward decoding flags** — F4 verified via `eval/run_r1prime_run9.sh:34-41`). Phase 6 invokes `eval/run_phase6.py` directly with C8-winning flags (per Edit-4).
- Evaluator: `eval/run_phase6.py` with `--temperature`, `--top-p`, `--repetition-penalty`, `--do-sample` flags (added in commit `a462740`).
- **Primary** decoding: C8-winning policy `T=0.3 P=0.95 R=1.1 do_sample=true` (this is the C9 PASS gate at n=20).
- **Secondary** decoding: greedy (`T=0.0`, `do_sample=false`) — back-compat with run9/run11 closures for apples-to-apples weight comparison.
- Metrics reported at both: `pass_rate`, `multi_track_ratio`, `kf_count` distribution, `dist`/`gain`/`el` distribution (unique counts + std), **output-diversity check** = number of unique (n_tracks, dist_std, gain_std) triples on R1' outputs at C8-winning (used as the memorization detector per Edit-2b).

---

## 2. Work Objectives

1. Build `eval/diversity_upsample_v9.py` that produces `eval/train_data_v9.jsonl` from v6 via 4× upsample of **multi-track-only records** (`n_tracks ≥ 2`), with audit JSON. Audit reports diagnostic stats for dist_std / gain_std / el_std (not used as selection criteria).
2. Verify `train_data_v9.jsonl` preserves the 0/20 R1' contamination property (Phase 4 §1 audit pattern, **fixture schema-correct** per Edit-3).
3. Train run12-c9 SFT adapter at run9-identical recipe on `train_data_v9.jsonl`, single GPU, ~4.5 GPU-h actual (6 GPU-h budget).
4. Evaluate the adapter on R1' n=20 at **both** C8-winning and greedy decoding, invoking `eval/run_phase6.py` directly with the full flag set (per Edit-4).
5. Decide PASS-provisional / PARTIAL / FAIL per gate; write closure doc. PASS-provisional triggers n=100 re-validation as the blocking gate before downstream routing claims (per Edit-5b).
6. Update v2.1 ADR §3 row C9 + status header; single A-style commit; `pytest -m 'not live'` green.

---

## 3. Guardrails

### 3.1 Must Have

- `pytest -m 'not live'` ≥ 288 passing before commit (preserved through C8 baseline).
- 0/20 R1' carry-over in `train_data_v9.jsonl` (audit script gate before training).
- GPU0 only (`CUDA_VISIBLE_DEVICES=0`).
- Single A-style closure commit (per v2.1 ADR §4).
- Both decoding policies evaluated and reported in closure doc.
- W&B run name: `run12-c9-diversity-weighted`, project `claude-text2traj`.
- Memorization detector: output-diversity check on R1' (unique (n_tracks, dist_std, gain_std) triples) reported in closure (per Edit-2b).
- n=20 verdict explicitly labeled **PROVISIONAL** in closure doc; n=100 re-validation gates downstream routing (per Edit-5b).

### 3.2 Must NOT Have

- No change to adapter recipe (r=16, q,v; all other run9 hyperparams identical).
- No augmentation (label permutation, jitter) in baseline run — that is Option B, deferred.
- No silent dedup post-upsample (the duplicates ARE the re-weighting signal).
- No abort silently on OOM — must produce diagnostic commit if SFT pathology blocks closure.
- No closure commit unless **both** decoding policies reported.
- No carry-over of any of the 20 R1' prompts into training set.
- **No `train/distill.py` patch** (per Edit-2b — val-loss diagnostic dropped; Principle 4 preserved).
- No downstream routing claim ("DPO deprioritized", "C9.1 ablation opens") from n=20 alone; n=100 is the blocking gate (per Edit-5b).

### 3.3 Cost ceiling

- **~2.6 GPU-h expected; 6 GPU-h budget; 12 GPU-h hard abort.** SFT budget retained at 6 GPU-h for safety margin (~2.3× expected, measured run9 wall-time scaled to 2180 records). **Hard abort at 12 GPU-h** (~4.6× expected) ⇒ diagnostic commit `feat(v2.1): C9 — diversity-weighted SFT, BUDGET-ABORT` with W&B trace, partial loss curve, and ralplan-revise.
- ~0.5d developer time. Eval inference: <1 GPU-h total.

---

## 4. Pressure-test answers (Q1–Q7) — Iteration 2 corrections

### Q1. Upsample factor (4× vs 2× vs 8×) — math (CORRECTED per F1/F6/Edit-1)

**Empirical |S| audited** (parsed `eval/train_data_v6.jsonl`, 1250 records; multi-track = `len(assistant_array) ≥ 2`; per-track-0 keyframe std for dist/gain/el):

| Axis | v6 share |
|---|---|
| multi-track (≥2) | 24.8% (310/1250) |
| dist_std ≥ 0.10 (track 0) | 62.6% (783/1250) |
| gain_std ≥ 0.10 (track 0) | 73.3% (916/1250) |
| el_std ≥ 0.10 (track 0) | 37.4% (468/1250) |
| **Union (≥1 of 4)** | **85.3% (1066/1250)** |

**Selection chosen (Iteration 2)**: `S = {records with n_tracks ≥ 2}`; |S| = **310**.

**Math for 4×**:
- v9 size = 1250 + 3×310 = **2180** records.
- Multi-track share post-upsample = (4×310) / 2180 = **56.9%** — cleanly crosses majority parity (matches the hypothesis named in §1.1).
- SFT wall-time ≈ 2.6 GPU-h expected (run9 measured at 92 min on 1250 records; data-linear scaling to 2180 = 2.67h); 6 GPU-h budget for safety margin (~2.3× expected); 12 GPU-h hard abort (~4.6× expected).

**Why 4× and not 2× or 8×**:
- 2× → multi-track share = (2×310)/1560 = 39.7% (still minority) — risk of insufficient signal.
- **4× → multi-track share = 56.9% (parity crossed) — sweet spot for falsification.**
- 8× → multi-track share = (8×310)/3420 = 72.5% (over-parity) + risks majority-class regression on simple single-track prompts (pre-mortem Scenario 2).

**Decision**: 4× is the principled choice — first integer factor that pushes the multi-track minority to majority parity given the audited share. Consistent with v2.1 ADR §3 row C9 spec ("upsample 4×").

**Diagnostic on the 3 unselected axes** (dist/gain/el std): audit JSON reports `before` and `after` distributions for these axes as well. Post-upsample, dist_std distribution will shift only insofar as multi-track records have higher dist/gain/el variance than single-track records (likely yes by construction, but not by design). Closure doc §4 attributes whether those axes also moved in R1' output — if yes, "multi-track upsample carried collateral diversity gains"; if no, "those axes remain weights-stuck and need separate C9.x intervention."

### Q2. Diversity axes — multi-track only vs. all 4 (REVISED per F6/Edit-1)

**Decision (Iteration 2): multi-track ONLY** as selection criterion.

Rationale:
- C8 closure §3 specifically named multi-track as the gate-blocking attractor (no cell crossed mtr ≥ 0.15).
- v6 is record-level minority **only** on multi-track (24.8%); dist/gain/el variance are **per-keyframe-level** properties inside otherwise-diverse records, and v6 is *already majority* on each (62.6% / 73.3% / 37.4% have std ≥ 0.10).
- Upsampling all-4-axes union diffuses the lever — at empirical |S|=1066, multi-track post-upsample share rises only from 24.8% → 27.9%, far from parity (F1/F6 falsification of iteration 1's hypothesis claim).
- Multi-track-only at 4× pushes 24.8% → 56.9% (parity crossed) and targets the C8-confirmed stuck axis.

**Trade-off accepted**: dist/gain/el axes get no direct remediation in C9. If C9 PASSes on multi-track but R1' outputs still concentrate at dist=0.5 / gain=0.8 / el=0, that signals those attractors are independent and need separate intervention (C9.dx, C9.gx, C9.ex — named in §11 ADR Follow-ups). If C9 FAILs on multi-track, the all-axes union experiment is moot (the mechanism is wrong, not the breadth).

**Diagnostic value preserved**: audit JSON reports per-axis before/after distributions; closure doc reports per-axis R1' output distribution. Multi-track-only as *selection* does not preclude multi-axis as *measurement*.

### Q3. Overfitting risk — REVISED per F2/Edit-2b

**Risk**: 2180 records of which ~930 are 3× verbatim duplicates of the same 310 originals (1× original is part of the v6 base; 3× extra copies are the upsample). SFT may memorize verbatim, hurting held-out generalization.

**Detection plan (REVISED — val-loss diagnostic dropped, F2/Edit-2b)**:
1. **Train loss endpoint heuristic**: report final train loss in closure doc. Run9 train loss was ~1.63; if run12-c9 train loss collapses substantially below 1.0 with R1' n=20 pass_rate still failing the gate, that is the memorization signature.
2. **Output-diversity check on R1' (PRIMARY memorization detector, per Edit-2b)**: closure doc §4 reports unique `(n_tracks, dist_std_bucket, gain_std_bucket)` triples across R1' outputs at C8-winning decoding. If the model emits multi-track outputs but always with the *same* track-count + same dist_std + same gain_std as the upsampled training records (e.g., always exactly `n_tracks=3`, `dist_std=0.15`), that is memorization-as-mode-collapse and the closure doc must report it as PARTIAL with memorization signature even if `mtr ≥ 0.15` numerically.
3. **Output novelty check**: for any R1' output emitted as multi-track, verify it is not a verbatim copy of an upsampled training record. (Closure step: load all 310 multi-track v6 records, compute label+keyframe-tuple fingerprint, check zero overlap with R1' output fingerprints.)
4. **Per-prompt diff vs. run9 at greedy**: report which R1' prompts changed verdict (run9-fail → run12-c9-pass and vice versa). Net regression on previously-solved single-track prompts is the over-correction signature (Scenario 2).

**Disclosed weakness (per Architect §3.3)**: dropping val-loss diagnostic means we lose the canonical train-val-gap memorization detector. The R1' output-diversity check is a *post-training* signal and only fires if the model actually emits multi-track outputs (a memorization that emits zero multi-track is indistinguishable from non-memorization by this check). Mitigation: combined with train-loss-endpoint heuristic + per-prompt diff, the detection envelope is narrower than train+val loss together, but no trainer patch is required (Principle 4 preserved). If iteration-3 Critic raises this as insufficient, we revisit Edit-2a (explicit trainer patch, +~100 LOC + tests, scope creep).

**Mitigation if detected**: fall back to Option B (augmented upsample) as C9.2 — a separate ralplan.

### Q4. Eval decoding policy — primary vs. secondary

**Comparison hierarchy** (explicit, unchanged from iteration 1):

| Comparison | Decoding | Purpose |
|---|---|---|
| **run9 vs run12-c9 (weights-isolation)** | greedy (both) | Did data re-balancing change the weights' single-greedy-trajectory behavior? |
| **C9 PASS gate (raw best-effort)** | C8-winning (T=0.3, P=0.95, R=1.1) | Is the *combined* system (re-balanced data + best decoder) above the gate? |
| **run9 vs run12-c9 (apples-to-apples best)** | C8-winning (both) | What did C9 add on top of the C8 decoding lift? (run9 at C8-winning = pass 0.800, mtr 0.05; run12-c9 must beat this to claim C9 added value beyond decoding alone.) |

**Decision**: primary = C8-winning (matches ADR row C9 gate definition). Secondary = greedy. **Both** reported in closure doc. Closure doc states explicitly "the C9 raw lift over C8 baseline is `(run12-c9 @ C8-winning) − (run9 @ C8-winning)`" so the planner does not double-count the decoding lift.

**Invocation path (per F4/Edit-4)**: `eval/run_r1prime_run9.sh` does **not** forward decoding flags (verified `eval/run_r1prime_run9.sh:34-41` — invokes `run_phase6.py` with only `--adapter-path`, `--base-model`, `--max-new-tokens`, `--fixture-path`, `--out`, `--summary-out`; no T/P/R flags). Phase 6 must invoke `eval/run_phase6.py` **directly** with the full flag set (spec in §5 Phase 6).

### Q5. Contamination preservation (REVISED per F3/Edit-3 — fixture schema corrected)

**Verified fixture schema**: `tests/fixtures/ood_prompts_r1_expansion.json` is a top-level **list** of 20 dicts; each dict has keys `{id, category, text, expected_mode, direction, min_keyframes, max_keyframes}`. **The prompt text is in `"text"`, NOT `"prompt"` or `"id"`.** Verified via reading lines 1–25 of the fixture in iteration 2.

**Verification step** (mandatory, gate before training):

```python
PYTHONPATH=. /home/seung/miniforge3/bin/python3 -c "
import json
v9 = [json.loads(l) for l in open('eval/train_data_v9.jsonl')]
r1 = json.load(open('tests/fixtures/ood_prompts_r1_expansion.json'))
# Fixture is top-level list of dicts; prompt text is in the 'text' field.
assert isinstance(r1, list), f'fixture must be top-level list, got {type(r1).__name__}'
r1_texts = set(p['text'] for p in r1)
assert len(r1_texts) == 20, f'expected 20 R1\\' prompts, got {len(r1_texts)}'
# Extract user-turn content from each v9 record (chat-format schema verified in iteration 2).
v9_user_texts = set()
for rec in v9:
    for m in rec.get('messages', []):
        if m.get('role') == 'user':
            v9_user_texts.add(m.get('content', ''))
overlap = r1_texts & v9_user_texts
assert len(overlap) == 0, f'CONTAMINATION: {len(overlap)} R1\\' prompts in v9: {overlap}'
print(f'CONTAMINATION CHECK PASS: 0/{len(r1_texts)} R1\\' prompts in v9 (audit set non-empty: assert passed)')
"
```

**Why this is sufficient**: (a) explicit non-empty assertion on `r1_texts` (defends against silent-PASS-on-empty-set, the F3 failure mode); (b) uses correct fixture key `"text"`; (c) uses correct v6/v9 record schema (`messages` list with role=user content), verified by reading v6 record 0 in iteration 2; (d) v6 has 0/20 R1' carry-over (per v2 §1 audit); v9 = upsample of v6 (subset replicated 4×) → contamination-free by set algebra; the audit gate is a belt-and-suspenders sanity check against script bugs.

**Gate**: if either assertion fires, abort before SFT; treat as a script bug.

### Q6. C8.1 (beam search) parallelism + post-C9 beam-on-run12-c9 (REVISED per Edit-6)

**Iteration 1 decision retained**: C8.1 (beam on run9) stays as a **separate** ralplan. Rationale unchanged:
- C8.1 tests "is the multi-track attractor breakable by *decoder structure* (beam) alone on the *unchanged* run9 weights?" — orthogonal to C9.
- Absorbing C8.1 into C9 confounds two variables (weights + decoder).
- C8.1 = inference only on the existing run9 adapter; no GPU contention.

**Iteration 2 addition (Edit-6)**: **pre-register beam-on-run12-c9 as a post-C9 follow-up** in §11 ADR Follow-ups. Rationale: beam search on the new C9 adapter is cheap (inference only, ~30 min wall-time), sits adjacent to C8.1 in the design space, and pre-registration means the closure doc cites a defined follow-up rather than opening yet another ralplan. Tag: **C8.2 (beam-on-run12-c9, post-C9-PASS or post-C9-PARTIAL)**. Predicate: C9 closes with non-FAIL status.

### Q7. n=20 verdict + n=100 re-validation (REVISED per F5/Edit-5b)

**Iteration 1 problem (F5)**: PASS gate used point-estimate `pass_rate ≥ 0.75` at n=20, but Wilson LCB at n=20 is ±0.10 (k=15/20 → LCB=0.528; k=14/20 → LCB=0.481). PASS at exactly 15/20 is statistically thin and indistinguishable from 13/20.

**Iteration 2 decision (Edit-5b)**: **n=20 verdict labeled PROVISIONAL; n=100 re-validation is the BLOCKING gate before downstream routing claims.**

- n=20 verdict semantics:
  - **PASS-provisional**: `pass_rate ≥ 0.75` AND `multi_track_ratio ≥ 0.15` at C8-winning policy. Closure doc reports this verdict but **EXPLICITLY** labels it provisional and lists n=100 re-validation as the next-step blocking gate.
  - **PARTIAL**: one of the two metrics met but not both. Closure doc reports PARTIAL; n=100 may still be useful diagnostic but is not a blocking gate (no PASS claim to validate).
  - **FAIL**: neither metric met. Closure doc reports FAIL; no n=100 (cheaper to route to C10 / DPO).

- **Blocking gate (Edit-5b)**: any downstream routing claim ("DPO branch §1.2 deprioritized", "C9.1 multi-track-axis-only ablation opens" — actually moot in iteration 2 since C9 already is multi-track-only) requires n=100 PASS. n=100 PASS = `pass_rate ≥ 0.75` AND `multi_track_ratio ≥ 0.15` at C8-winning, plus Wilson LCB ≥ 0.65 on pass_rate (k ≥ 75 of 100 satisfies LCB ≥ 0.65).

- **C8 closure precedent**: C8 was called PARTIAL even though one cell hit 0.800 point, because no cell *also* hit the mtr bar. The composite-gate discipline holds; the n=20 noise envelope is a separate concern, addressed by Edit-5b's "provisional + n=100 blocking" structure.

- **Pre-registration commitment** (closure doc §6): if C9 closes PASS-provisional, open C9.0 ralplan (n=100 re-validation) within 1 week; commit message of C9 closure cites C9.0 as the next blocking action.

**On Edit-5a (Wilson LCB gate at n=20) — rejected**: would require k ≥ 17 of 20 (LCB ≥ 0.55), tightening the gate at n=20 only. Architect mild preference for 5b; Critic may prefer 5a. We chose 5b because:
  (a) it matches C8 closure §3.3 Position B precedent (point-gate, disclose LCB, real gate downstream);
  (b) at n=20 the LCB envelope itself is too wide to be a precise gate (a true 0.65 mean could read 0.5 at n=20 with ~3% probability);
  (c) n=100 was already pre-registered in iteration 1 as a follow-up; promoting it from "follow-up on PASS" to "blocking gate before downstream commit" requires no new artifacts beyond closure-doc wording.

---

## 5. Task Flow (executor-actionable, top-down) — Iteration 2 revisions in **bold**

### Phase 1 — Pre-flight & audit (0.5h, $0)

1. `git checkout -b feat/c9-diversity-sft` (or stay on main per project convention).
2. Confirm `git status` clean, `pytest -m 'not live'` baseline ≥ 288 passing.
3. Run audit on v6: parse `eval/train_data_v6.jsonl`, compute per-record `(n_tracks, dist_std, gain_std, el_std)`. Write to `eval/v6_diversity_audit.json` (one-off scratch; can be a `--dry-run` of the upsampler).
4. Print expected |S| and projected v9 corpus size; **expect |S|=310 (multi-track-only), v9=2180** (per iteration 2 audit).

### Phase 2 — Build `eval/diversity_upsample_v9.py` (2h)

Module API (iteration 2: dist/gain/el std flags retained for **diagnostic** mode only; selection is multi-track-only by default):

```
python -m eval.diversity_upsample_v9 \
  --input eval/train_data_v6.jsonl \
  --output eval/train_data_v9.jsonl \
  --audit eval/upsample_v9_audit.json \
  --r1-fixture tests/fixtures/ood_prompts_r1_expansion.json \
  --upsample-factor 4 \
  --min-tracks 2 \
  --dedup none \
  --seed 42
```

Behavior:
- Load v6, parse each `messages[role=assistant].content` as JSON array of `{label, keyframes:[{t,az,el,dist,gain}, ...]}`.
- For each record, compute `n_tracks` (array length) and **diagnostic** stats: `dist_std`, `gain_std`, `el_std` (across all keyframes in track 0).
- std formula: `numpy.std(values, ddof=0)`  # population std (matches Planner audit; locked for C9.x sibling reproducibility)
- **Selection (iteration 2)**: `S = {records where n_tracks >= 2}`. Default selection is multi-track-only.
- Output = v6 ∪ {3 verbatim copies of each record in S}; total = |v6| + 3×|S| = 1250 + 3×310 = **2180** expected.
- **No augmentation, no dedup** (default).
- **Contamination check (Edit-3, correct schema)**: assert `len(r1_texts) == 20`; compute `r1_texts ∩ v9_user_texts`; assert overlap is empty.
- Write audit JSON with: |v6|, |S|, |v9|, multi-track counts before/after, **diagnostic** distributions for dist_std / gain_std / el_std before/after (selection-criteria flag = False for these axes), contamination check result + r1_texts cardinality, seed.

Unit tests (add to `tests/test_diversity_upsample.py`, marked `not live`):
- Test selection criterion correctness on synthetic input (3 records: 1 multi-track, 1 single-track high-dist-std, 1 default single-track; expect only the multi-track record selected).
- Test upsample-factor math: |output| = |input| + 3×|selected| for factor=4.
- Test contamination assertion fires on a planted R1' prompt (using actual fixture `text` field).
- Test contamination check asserts non-empty audit set (defends against silent-PASS-on-empty-fixture, F3 fix).
- Test dedup=none preserves duplicates; dedup=hash collapses them (parameterized).

### Phase 3 — Run upsampler + verify (0.5h, $0)

1. Execute: `PYTHONPATH=. /home/seung/miniforge3/bin/python3 -m eval.diversity_upsample_v9 ...`
2. Verify `wc -l eval/train_data_v9.jsonl` ∈ **[2100, 2250]** (iteration 2: tight bound around 2180 expected).
3. Read `eval/upsample_v9_audit.json`; confirm:
   - `contamination_check.r1_prompt_overlap == 0`
   - `contamination_check.r1_texts_count == 20` (non-empty assertion)
   - `before.multi_track_ratio` ≈ 0.248
   - `after.multi_track_ratio` ≥ **0.55** (target 0.569 per §4 Q1 math)
4. Spot-check 3 records: 1 from `S` (multi-track; should appear 4× in output), 1 not in `S` (single-track; 1× only), 1 with the highest dist_std but single-track (should be 1×, since dist_std is no longer a selection criterion).

### Phase 4 — Launcher (0.5h)

Create `train/run12_launch.sh` by adapting `train/run11_launch.sh`:
- `TAG="run12-c9"`
- `DATA="eval/train_data_v9.jsonl"`
- `OUTPUT_DIR="train/adapters/${TAG}"`
- `WANDB_RUN="${TAG}-diversity-weighted"`
- Hard-code `lora_r=16`, `target_modules=q_proj,v_proj` (run9, not run11).
- Preflight: refuse below 10000 MiB free unless `RUN12_FORCE=1`.
- Canary support: `RUN12_LIMIT=8` → epochs=1, save_steps=999.
- All other run11 launcher logic carries over.
- **No val-data flag** (Edit-2b — `train/distill.py` has no val mechanism, Principle 4 preserved).

Run canary first: `CUDA_VISIBLE_DEVICES=0 RUN12_LIMIT=8 bash train/run12_launch.sh` (~10 min). Confirm fits, no OOM, loss decreases.

### Phase 5 — Train (~2.6 GPU-h expected; 6 GPU-h budget; 12 GPU-h hard abort; background)

`CUDA_VISIBLE_DEVICES=0 bash train/run12_launch.sh` (run in background; W&B logging).

Monitor (REVISED per Edit-2b — val-loss row dropped):
- Train loss endpoint target: 1.5–1.8 (run9 was ~1.63; substantially lower (< 1.0) **combined with** R1' n=20 FAIL would suggest memorization).
- Wall-time: ~2.6 GPU-h expected (2180 records × 3 epochs at run9 measured ratio 92min/1250 records = 1.53h/1250 records, scaling linearly → 2.67h at 2180). 6 GPU-h budget; **abort at 12h** (~4.6× expected) with diagnostic commit. Acceptance band: 1.3h–6.75h is NOT anomalous — executor must not flag fast finish in this range.
- Gradient norm (W&B trace; should not exceed run9's max by > 2×).
- Learning rate schedule (run9-identical sanity check).
- GPU memory peak (should fit RTX 2080 Ti 11.5 GiB with margin).

### Phase 6 — Eval at both decoding policies (~1 GPU-h) — REVISED per F4/Edit-4

**Direct `run_phase6.py` invocation** (wrapper script does not forward decoding flags, F4 verified):

```bash
# Primary: C8-winning policy
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /home/seung/miniforge3/bin/python3 eval/run_phase6.py \
  --adapter-path train/adapters/run12-c9/final_epoch3 \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --max-new-tokens 1536 \
  --fixture-path tests/fixtures/ood_prompts_r1_expansion.json \
  --temperature 0.3 --top-p 0.95 --repetition-penalty 1.1 --do-sample \
  --out eval/results_phase6_run12-c9_r1exp.json \
  --summary-out eval/results_phase6_run12-c9_r1exp.summary.md

# Secondary: greedy (omit --do-sample; T/P irrelevant in greedy mode; --repetition-penalty 1.0 set explicitly to match run9 baseline (HF applies repetition_penalty in greedy too))
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /home/seung/miniforge3/bin/python3 eval/run_phase6.py \
  --adapter-path train/adapters/run12-c9/final_epoch3 \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --max-new-tokens 1536 \
  --fixture-path tests/fixtures/ood_prompts_r1_expansion.json \
  --temperature 0.0 --repetition-penalty 1.0 \
  --out eval/results_phase6_run12-c9_greedy_r1exp.json \
  --summary-out eval/results_phase6_run12-c9_greedy_r1exp.summary.md
```

(Alternative: extend `eval/run_r1prime_run9.sh` with `${@:2}` forwarding — ~3 LOC patch. Architect mild preference for direct invocation; Iteration 2 adopts direct invocation to keep code surface zero.)

Extract from each result:
- `pass_rate` (rule-judge aggregate)
- `multi_track_ratio` = count(R1' outputs with ≥2 tracks) / 20
- `kf_count` distribution (mean, single-kf rate)
- `dist` distribution: unique values across all output keyframes, fraction at 0.5
- `gain` distribution: unique values, fraction at 0.8
- `el` distribution: unique values, fraction at 0
- **Output-diversity check (memorization detector, Edit-2b)**: unique `(n_tracks, dist_std_bucket, gain_std_bucket)` triples on R1' outputs
- **Novelty check**: for each multi-track R1' output, verify track-label + keyframe-tuple fingerprint is not present in the 310 upsampled v6 multi-track records

### Phase 6.5 — Output-diversity bucket definition (pre-registered, Critic-A2)

For the memorization-signature gate at §5 Phase 7, the "(n_tracks, dist_std_bucket, gain_std_bucket)" triple uses these LOCKED bin edges (no executor adjustment):

- n_tracks: {1, 2, 3+}  (3 bins)
- dist_std: [0, 0.05), [0.05, 0.10), [0.10, 0.20), [0.20, ∞)  (4 bins)
- gain_std: [0, 0.05), [0.05, 0.10), [0.10, 0.20), [0.20, ∞)  (4 bins)

Total cell space: 3 × 4 × 4 = 48 cells.

Baseline (run9 R1' n=20 at greedy, from eval/results_phase6_run9_r1exp.json):
EXECUTOR computes this in Phase 6.5 by reading the existing run9 JSON and bucketing each output. This produces RUN9_TRIPLE_COUNT (a single integer in [1, 20]).

Gate definition (replaces §5 Phase 7 line 415 "<3 unique triples" wording):
  if run12-c9 triple count > RUN9_TRIPLE_COUNT: diversity improved → no recategorization
  if run12-c9 triple count ≤ RUN9_TRIPLE_COUNT: diversity collapsed/flat → recategorize PASS-provisional → PARTIAL-with-memorization-signature

### Phase 7 — Decision + closure doc (1h) — REVISED per Edit-5b + Critic-A2

Apply gate (n=20):

| Result | Condition | Downstream effect |
|---|---|---|
| **PASS-provisional** | `pass_rate ≥ 0.75` AND `multi_track_ratio ≥ 0.15` (at C8-winning policy) | Opens C9.0 (n=100 re-validation) as next blocking action; no routing claim until n=100 lands |
| **PARTIAL** | One but not both | Routes to C9.2 (Option B augmented upsample) if memorization signature, else to C10 (procedural synthesizer) |
| **FAIL** | Neither | Mode-collapse-on-multi-track partially falsified; routes to C10, then C3/C4/C5 (DPO || backbone) |

Memorization adjudication (Edit-2b + Critic-A2): even on numerical PASS-provisional, if `run12-c9 triple count ≤ RUN9_TRIPLE_COUNT` (per Phase 6.5 bin edges and baseline), recategorize as PARTIAL-with-memorization-signature. (Diversity must strictly improve over run9 baseline; flat or collapsed diversity is a memorization signature.)

Write `docs/v2.1_c9_diversity_sft_closure.md` (template in §6).

Update v2.1 ADR (`docs/v2.1_capacity_track_adr.md`):
- Status header: add C9 closure entry (status = PASS-provisional / PARTIAL / FAIL).
- §3 table row C9: replace ⭐ with ✅/⚠/❌ + 1-line summary + closure cite.

Update `.omc/plans/open-questions.md` with any open items.

### Phase 8 — Commit (15 min)

```bash
pytest -m 'not live'  # confirm ≥ 288 passing
git add eval/diversity_upsample_v9.py eval/train_data_v9.jsonl eval/upsample_v9_audit.json \
        train/run12_launch.sh tests/test_diversity_upsample.py \
        eval/results_phase6_run12-c9_r1exp.json eval/results_phase6_run12-c9_r1exp.summary.md \
        eval/results_phase6_run12-c9_greedy_r1exp.json eval/results_phase6_run12-c9_greedy_r1exp.summary.md \
        docs/v2.1_c9_diversity_sft_closure.md docs/v2.1_capacity_track_adr.md
# NOTE: train/adapters/run12-c9/ is git-ignored per convention; check .gitignore. Cite W&B link.
git commit -m "feat(v2.1): C9 — diversity-weighted SFT, <PASS-provisional|PARTIAL|FAIL>"
```

---

## 6. Closure doc template (docs/v2.1_c9_diversity_sft_closure.md)

```
# v2.1 — C9 Diversity-Weighted SFT Closure

**Date**: <YYYY-MM-DD>
**Status (n=20)**: <PASS-provisional | PARTIAL | FAIL>
**Predicate**: v2.1 ADR §3 row C9 (C8 PARTIAL → C9 enabled)
**Adapter**: train/adapters/run12-c9/final_epoch3
**Data**: eval/train_data_v9.jsonl (2180 records, 4× upsample of v6 multi-track-only set, |S|=310)
**Recipe**: lora_r=16, q,v, run9-identical hyperparams
**W&B**: <link>

## 1. Result table (primary = C8-winning)
| Metric | run9 (greedy) | run9 (C8-winning) | run12-c9 (greedy) | run12-c9 (C8-winning) | C9 gate |
|---|---|---|---|---|---|
| pass_rate | ... | 0.800 | ... | <X> | ≥ 0.75 |
| multi_track_ratio | 0.000 | 0.050 (best cell 0.100) | <X> | <X> | ≥ 0.15 |
| kf_count mean | ... | ... | ... | ... | — |
| single-kf rate | 0.40 | ... | ... | ... | — |
| dist unique | ~3 | ~3 | <X> | <X> | — |
| dist=0.5 fraction | 0.95+ | ... | ... | ... | — |
| gain unique | ~3 | ... | ... | ... | — |
| gain=0.8 fraction | 0.95+ | ... | ... | ... | — |
| **unique (n_tracks, dist_std_bucket, gain_std_bucket) triples on R1' outputs** | — | — | <X> | <X> | ≥ 3 to rule out memorization-mode-collapse |
| **multi-track outputs vs. upsampled training fingerprints (novelty)** | — | — | <X>/<Y> novel | <X>/<Y> novel | ≥ 50% novel to rule out verbatim memorization |

## 2. Verdict + reasoning (n=20)
## 3. Train loss curve + memorization analysis (output-diversity check is the primary detector per iteration 2 Edit-2b)
## 4. Hypothesis falsification: did the multi-track attractor break? Did dist/gain/el move as collateral?
## 5. C9 raw lift over C8 baseline (subtract decoding contribution)
## 6. PASS-provisional branch: n=100 re-validation pre-registration (BLOCKING gate per iteration 2 Edit-5b)
## 7. C8.2 pre-registration: beam-on-run12-c9 (per iteration 2 Edit-6)
## 8. LoRA-capacity vs. data-rebalance interpretation (per iteration 2 §0 tradeoff tension 3) — if FAIL, both readings consistent; closure must address.
## 9. Open questions
## 10. ADR row update diff

## 11. ADR (Decision Record)
| Field | Value |
|---|---|
| Decision | <what was decided> |
| Drivers | hypothesis isolation; cost ceiling; future routing |
| Alternatives considered | Option A′ (4-axis union, REJECTED iteration 2 per F1/F6); Option B (augmented upsample); Option C (2× upsample); C8.1 absorption |
| Why chosen | <rationale, including the iteration-2 sharpening to multi-track-only> |
| Consequences | <what unlocks/blocks next>; routing to C10 (FAIL) / C9.0 n=100 re-validation (PASS-provisional, BLOCKING) / C9.2 augmentation (PARTIAL-memorization) |
| Follow-ups | C8.1 separate ralplan; C8.2 (beam-on-run12-c9, post-C9-non-FAIL); C9.0 (n=100 re-validation) on PASS-provisional; C9.2 (augmented upsample) on PARTIAL-memorization; C10 (procedural synthesizer) on FAIL or PARTIAL-without-memorization |
```

---

## 7. Acceptance Criteria (testable BEFORE code is written) — Iteration 2 corrections in **bold**

| AC | Test |
|---|---|
| **AC-1** | `eval/diversity_upsample_v9.py` exists; `python -m eval.diversity_upsample_v9 --help` returns 0. |
| **AC-2** | `tests/test_diversity_upsample.py` has ≥ **5** tests (added non-empty-audit-set test per F3); `pytest tests/test_diversity_upsample.py -m 'not live'` all pass. **AC-2 sub-test (Critic-A3)**: the upsampler's audit JSON (`eval/upsample_v9_audit.json`) MUST include a top-level field `"std_formula": "numpy.std(ddof=0)"` to lock the std formula for C9.x sibling reproducibility; unit test asserts this field's presence and value. |
| **AC-3** | Running the upsampler produces `eval/train_data_v9.jsonl` with `wc -l` ∈ **[2100, 2250]** (iteration 2: tight bound around 2180 expected for multi-track-only selection at 4×). |
| **AC-4** | `eval/upsample_v9_audit.json` shows `contamination_check.r1_prompt_overlap == 0` AND `contamination_check.r1_texts_count == 20` (non-empty audit set, F3 fix). |
| **AC-5** | `eval/upsample_v9_audit.json` shows `after.multi_track_ratio ≥ 0.55` (iteration 2: target 0.569 per §4 Q1 math, replaces iteration 1's ≥0.40 target that depended on the falsified union math). |
| **AC-6** | `train/run12_launch.sh` exists; preflight gate fires when GPU0 free < 10000 MiB unless `RUN12_FORCE=1`. |
| **AC-7** | `train/run12_launch.sh` canary mode (`RUN12_LIMIT=8`) completes in < 15 min, no OOM. |
| **AC-8** | Full SFT completes in **~2.6 GPU-h expected; 6 GPU-h budget; 12 GPU-h hard abort**. Acceptance band **1.3h–6.75h** (executor must not flag fast finish as anomalous within this range); `train/adapters/run12-c9/final_epoch3/` exists. |
| **AC-9** | `eval/results_phase6_run12-c9_r1exp.json` exists with valid Phase 6 schema (rule + LLM judge + kr_en sections), produced by direct `eval/run_phase6.py` invocation with `--temperature 0.3 --top-p 0.95 --repetition-penalty 1.1 --do-sample` (per F4/Edit-4). |
| **AC-10** | `eval/results_phase6_run12-c9_greedy_r1exp.json` exists with valid schema (greedy invocation per F4/Edit-4). |
| **AC-11** | `docs/v2.1_c9_diversity_sft_closure.md` exists, ≥ **11** sections per template (§6), reports both decoding policies + output-diversity check + novelty check + LoRA-capacity interpretation note. |
| **AC-12** | v2.1 ADR (`docs/v2.1_capacity_track_adr.md`) §3 row C9 updated with status + closure cite. |
| **AC-13** | `pytest -m 'not live'` ≥ 288 passing post-commit. |
| **AC-14** | Single A-style commit: `feat(v2.1): C9 — diversity-weighted SFT, <PASS-provisional|PARTIAL|FAIL>`. |
| **AC-15 (verdict gate)** | Verdict assigned per §5 Phase 7 gate (PASS-provisional / PARTIAL / FAIL) and matches reported metrics. PASS-provisional explicitly labeled as such (not bare PASS) in closure header + commit message + ADR row. |
| **AC-16 (NEW per Edit-2b + Critic-A2)** | Closure doc §3 reports memorization analysis: train loss endpoint + output-diversity-triple-count (using Phase 6.5 LOCKED bin edges: n_tracks {1,2,3+}; dist_std/gain_std bins [0,0.05)/[0.05,0.10)/[0.10,0.20)/[0.20,∞)) + RUN9_TRIPLE_COUNT baseline + novelty-fingerprint ratio. Gate is RELATIVE: run12-c9 triple count must be `> RUN9_TRIPLE_COUNT` to avoid recategorization to PARTIAL-with-memorization-signature. No closure-claim "no memorization" is permitted without these four signals reported. |
| **AC-17 (NEW per Edit-5b)** | Closure doc §6 pre-registers n=100 re-validation as the blocking gate before any downstream routing claim (DPO deprioritized, etc.). If verdict is PASS-provisional, the ADR row update cites C9.0 as the next blocking ralplan, not as a soft follow-up. |
| **AC-18 (NEW per Edit-6)** | Closure doc §7 pre-registers C8.2 (beam-on-run12-c9) as a post-C9-non-FAIL follow-up. |

---

## 8. Risks & Mitigations — Iteration 2 revisions

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | 4× upsample insufficient to flip multi-track behavior | HIGH | PARTIAL outcome (likely) | Pre-mortem accepts PARTIAL as a useful falsification; routes to C10 |
| R2 | Memorization: train loss collapses on the 310 multi-track records, output diversity is low at R1' | MEDIUM | FAIL with misleading aggregate, OR numerical PASS-provisional with memorization signature | **REVISED**: Output-diversity check on R1' (Edit-2b) + novelty fingerprint check + train-loss-endpoint heuristic. No val-loss diagnostic (Edit-2b — would require trainer patch violating Principle 4). Disclosed weakness: narrower detection envelope. |
| R3 | Upsample script bug (wrong cohort selected) | LOW–MED | Wrong experiment | Unit tests (AC-2, ≥5 tests including non-empty-audit-set) + audit JSON spot-check + 3-record manual verification |
| R4 | GPU0 contention during SFT | LOW | Wall-time blowout | Preflight gate (10000 MiB) + W&B trace + 12h hard abort |
| R5 | Loss spike / gradient explosion | LOW | SFT aborts mid-training | Save every 50 steps (run9 default); on abort, ralplan-revise with partial-adapter eval |
| R6 | n=20 statistical fluke fakes a PASS | MEDIUM | False downstream routing | **REVISED per Edit-5b**: n=20 PASS labeled provisional; n=100 re-validation is the blocking gate before any downstream commitment |
| R7 | Closure doc reports only one decoding policy | LOW | Hides decoding-vs-weights attribution | Must-have guardrail §3.2; AC-11 enforces both |
| R8 | Phase 6 invoked via wrapper without decoding flags forwarded | LOW (was MEDIUM in iteration 1) | C8-winning policy silently dropped → run9-equivalent eval, wasted SFT lift | **REVISED per F4/Edit-4**: Direct `eval/run_phase6.py` invocation with explicit `--temperature/--top-p/--repetition-penalty/--do-sample` flags. Wrapper not used for Phase 6. |
| R9 (NEW) | LoRA capacity (r=16, q,v) cannot fit two roughly-equal-mass output modes after upsample | MEDIUM | FAIL misread as "data lever doesn't work" when real cause is bottleneck | Closure doc §8 (NEW per iteration 2 §0 tradeoff 3) addresses both readings. If R1' shows multi-track at greedy (weights moved) but pass_rate regression, the bottleneck reading is more likely. If both stay flat, the lever reading is more likely. Treat as interpretive risk, not blocker. |

---

## 9. Pre-mortem (3 failure scenarios + 1 NEW interpretive risk) — Iteration 2

**Scenario 1 — Memorization PARTIAL (most likely)**
- *What happens*: After ~4.5h SFT, train loss is 1.0 (well below run9's 1.63), R1' pass_rate at C8-winning is 0.85, multi_track_ratio is 0.10 (still below gate). Output-diversity-triple count on R1' multi-track outputs (if any emitted) is 1 — model always emits the same `n_tracks=2, dist_std=0.15` triple.
- *Why*: The model memorized the 4× duplicated multi-track cohort but did not learn to generate *novel* multi-track outputs at R1' inference. Token-CE on duplicates is a near-zero gradient signal beyond the first epoch (Architect §2.1).
- *Detection (Edit-2b)*: train loss endpoint < 1.0 + output-diversity-triple count < 3 + novelty-fingerprint ratio low. No val-loss signal available (Principle 4 preservation).
- *Response*: PARTIAL closure with memorization signature; open C9.2 ralplan = Option B (augmented upsample).

**Scenario 2 — Aggregate FAIL with regression on previously-solved prompts**
- *What happens*: pass_rate at C8-winning is 0.60 (below run9's 0.80), multi_track_ratio is 0.20 (above gate). Some previously-solved single-track prompts (e.g., meta-01, meta-03) now fail.
- *Why*: Upsample pushed the model toward minority-class (multi-track) output structure at the expense of majority-class correctness on simple prompts. Class-imbalance overcorrected (57% multi-track post-upsample crossed parity).
- *Detection*: per-prompt diff between run9 and run12-c9 at greedy.
- *Response*: FAIL closure; open C9.3 ralplan = 2× upsample (Option C) as a less-aggressive intervention OR jump to C10 (procedural synthesizer).

**Scenario 2′ NEW — LoRA-capacity bottleneck masquerades as data-lever FAIL (interpretive risk, iteration 2)**
- *What happens*: pass_rate at C8-winning drops to 0.65, multi_track_ratio stays flat at ~0.05, train loss endpoint stays at ~1.6 (similar to run9, no collapse), output-diversity-triple count is moderate (~2 distinct triples on the few multi-track outputs).
- *Why*: With minority cohort now 57% of training mass, r=16/q,v cannot simultaneously fit two output modes. The optimization settles on a compromise that emits neither the original single-track high-accuracy mode nor a coherent multi-track mode.
- *Detection*: train loss endpoint flat (NOT memorization signature); R1' multi-track outputs malformed or low-quality (rule-judge fails them); single-track prompts also showing degradation.
- *Reading ambiguity (Architect §2.3)*: this signature is *consistent with* both "data-rebalance doesn't help" (the hypothesis we are testing) and "r=16 q,v is too small for two-mode fit." Closure doc §8 must explicitly enumerate both readings.

Scenario 2′ adjudication (data-lever FAIL vs LoRA-capacity bottleneck) — numeric decision rule (Critic-A4):
- If multi_track_ratio @ greedy ≥ 0.10 (moved from run9's 0.00) AND single-track-prompt pass_rate regression ≥ 10pp:
   → LoRA-capacity bottleneck reading favored; route to C9.r (capacity probe)
- If multi_track_ratio @ greedy ≤ 0.05 (flat) AND single-track regression ≤ 5pp:
   → data-lever-exhausted reading favored; route to C10
- Otherwise (intermediate signature):
   → closure-doc author adjudicates explicitly with reasoning, no auto-route

This converts the interpretive rule to a decision rule.
- *Response*: FAIL closure with "interpretation pending" tag; open C9.r ralplan to disambiguate; do NOT claim mode-collapse hypothesis falsified.

**Scenario 3 — Clean PASS-provisional** (least likely but desired)
- *What happens*: pass_rate ≥ 0.75 AND multi_track_ratio ≥ 0.15 at C8-winning; greedy comparison shows weights-level improvement (multi_track_ratio at greedy ≥ 0.10, up from 0.00); output-diversity-triple count ≥ 3 (rules out verbatim memorization); novelty-fingerprint ratio ≥ 50%.
- *Why*: Class re-balancing alone, with no loss-function change, was sufficient to break the attractor. Mode-collapse hypothesis confirmed on multi-track axis; DPO branch (§1.2) deprioritization is a *candidate* claim awaiting n=100 confirmation.
- *Response*: PASS-provisional closure; pre-register n=100 re-validation (§4 Q7, Edit-5b) as the blocking gate; pre-register C8.2 (beam-on-run12-c9) as parallel follow-up (Edit-6); do NOT yet commit "DPO deprioritized" in any ADR row — that commitment lands only after n=100 PASS.

---

## 10. Expanded Test Plan (DELIBERATE mode) — Iteration 2 revisions

### Unit (offline, `pytest -m 'not live'`)
- `tests/test_diversity_upsample.py` (≥ 5 tests, AC-2):
  - Selection criterion on synthetic input (multi-track-only).
  - Upsample math (output cardinality = |input| + 3×|selected|).
  - Contamination assertion fires when planted (uses real fixture `text` schema).
  - Contamination assertion fires when r1_texts is empty (non-empty audit set guard, F3 fix).
  - Dedup mode parameterization.

### Integration (offline)
- `tests/test_upsample_audit_schema.py` (≥ 2 tests):
  - Audit JSON contains all required fields including `r1_texts_count` and diagnostic dist/gain/el distributions.
  - `before` and `after` distributions are computed (multi_track_ratio, dist_std, gain_std, el_std — diagnostic only post-iteration-2).

### E2E (live, 1 GPU)
- Run on the produced `run12-c9` adapter:
  - Phase 6 evaluator at C8-winning policy (primary) — direct `run_phase6.py` invocation per F4/Edit-4.
  - Phase 6 evaluator at greedy (secondary).
  - Both produce summary.md + json.

### Observability (REVISED per Edit-2b — val-loss row dropped)
- W&B `run12-c9-diversity-weighted` traces:
  - train loss curve (target endpoint 1.5–1.8)
  - **(REMOVED iteration 2: val loss curve — trainer has no val mechanism; output-diversity-on-R1' is the post-hoc memorization detector instead)**
  - gradient norm (should not exceed run9's max by > 2×)
  - learning rate schedule (run9-identical)
  - GPU memory peak (should fit RTX 2080 Ti 11.5 GiB with margin)
- Closure doc §3 includes loss-curve PNG export from W&B + output-diversity-triple count + novelty-fingerprint ratio.

---

## 11. ADR (Decision Record) — Iteration 2

| Field | Value |
|---|---|
| **Decision** | Implement C9 as Option A iteration 2 (4× verbatim upsample of v6 **multi-track-only** records, |S|=310, v9=2180; run9-identical LoRA recipe; eval at both C8-winning and greedy decoding via direct `run_phase6.py` invocation; n=20 PASS-provisional gate = `pass_rate ≥ 0.75` AND `multi_track_ratio ≥ 0.15` at C8-winning, n=100 re-validation is the blocking gate before downstream routing claims). |
| **Drivers** | (1) Hypothesis isolation — falsify mode-collapse-on-multi-track with single-variable change targeting the C8-confirmed stuck axis; (2) Cost ceiling — ~4.5 GPU-h actual, 6 GPU-h budget, 2× abort trigger; (3) Future routing — gates §1.2 DPO branch (via n=100 confirmation only) and C10 procedural synthesizer. |
| **Alternatives considered** | Option A′ (4× upsample on 4-axis union, |S|=1066, v9=4448) — **REJECTED iteration 2 per F1/F6**: empirical audit showed union selection at 4× delivers multi-track post-upsample share 27.9%, not the claimed parity ~45%; the named hypothesis "rebalance minority to majority" is not delivered by the union mechanism. Option B (augmented upsample with label permutation + jitter) — rejected as two-variable change, loses isolation; deferred to C9.2 if Option A shows memorization. Option C (2× upsample) — rejected as insufficient signal per Q1 math (39.7% multi-track share, still minority). C8.1 absorption (eval beam search on run12-c9) — rejected; kept as separate ralplan (C8.1 = beam on run9) AND pre-registered as new follow-up C8.2 = beam on run12-c9 post-non-FAIL (per iteration 2 Edit-6). All-4-axes selection — rejected as primary; per-axis output diagnostics retained as measurement (not as selection criteria). Edit-2a explicit trainer patch for train/val split — rejected (scope creep, +~100 LOC, violates Principle 4); Edit-2b (drop val-loss diagnostic, use output-diversity check) adopted. Edit-5a Wilson LCB gate at n=20 — rejected (the LCB envelope at n=20 is too wide to be precise); Edit-5b (provisional + n=100 blocking) adopted. |
| **Why chosen** | Iteration 2: Option A multi-track-only is the minimum-deviation falsification of the v2.1 §1.0 mode-collapse hypothesis *as constrained by* C8's empirical finding that multi-track is the specific gate-blocker. The 4× factor is derived from the audited 24.8% multi-track share in v6 (Q1 math: 4× pushes to 56.9% parity). dist/gain/el axes are reported as diagnostics, not as selection criteria — because v6 is already majority on those (62.6/73.3/37.4% have std ≥ 0.10) and upsampling already-majority axes does not deliver "rebalance minority to majority." Decoding at C8-winning is required by the ADR gate; greedy added for weights-isolation. Contamination is preserved by construction (upsample of v6, which has 0/20 R1' overlap) and verified by audit gate with the correct fixture schema (Edit-3). Memorization detection uses output-diversity + novelty fingerprint (Edit-2b) instead of train/val split (would require trainer patch). n=20 verdict is provisional; n=100 is the real gate (Edit-5b matches C8 §3.3 precedent). Beam-on-run12-c9 pre-registered as post-C9 follow-up (Edit-6). |
| **Consequences** | (a) On PASS-provisional — C9.0 (n=100 re-validation) becomes BLOCKING gate before any DPO deprioritization claim; C8.2 (beam-on-run12-c9) opens as parallel follow-up. (b) On PARTIAL with memorization signature — routes to C9.2 (Option B augmented upsample). (c) On PARTIAL without memorization — routes to C9.r (LoRA rank ablation) or C10 (procedural synthesizer) depending on Scenario 2′ adjudication. (d) On FAIL — mode-collapse-from-data hypothesis partially falsified on multi-track axis; routing to C10 (data scale) or directly to C3 (DPO infra) || C4/C5 (backbone). (e) Cost — ~4.5 GPU-h actual + 0.5d dev consumed; v2.1 budget unchanged. (f) Code surface — +~200 LOC (upsampler + tests + launcher); zero changes to existing trainer/eval modules (Principle 4 preserved by Edit-2b). |
| **Follow-ups** | C8.1 (beam search on run9) — separate ralplan, may run in parallel. **C8.2 (beam search on run12-c9) — pre-registered post-C9-non-FAIL (new in iteration 2 Edit-6).** C9.0 (n=100 re-validation) — BLOCKING gate on PASS-provisional (Edit-5b). C9.2 (augmented upsample, Option B) — open on C9 PARTIAL with memorization signature. C9.r (LoRA rank ablation at fixed v9 corpus) — open on C9 FAIL with Scenario 2′ ambiguity. C9.x / C9.dx / C9.gx / C9.ex (single-axis upsample on dist/gain/el respectively) — open as targeted C9.x follow-ups if multi-track PASSes but R1' outputs remain stuck on dist=0.5 / gain=0.8 / el=0. **Continuous-weight upsample (no threshold cliff) — future work (iteration 2 §0 tradeoff 2).** C10 (procedural synthesizer) — open on C9 FAIL or PARTIAL-without-memorization. Open questions appended to `.omc/plans/open-questions.md`. |

---

## 12. Open Questions

Append to `.omc/plans/open-questions.md`:

```
## C9 Diversity-Weighted SFT (Iteration 2) - 2026-05-11
- [x] What is the empirical |S| on v6? — RESOLVED iteration 2 audit: |S|=310 for multi-track-only; 1066 for 4-axis union (latter rejected).
- [x] Is `eval/run_r1prime_run9.sh` accepting decoding flags directly? — RESOLVED iteration 2: NO (verified `eval/run_r1prime_run9.sh:34-41`). Phase 6 invokes `run_phase6.py` directly.
- [x] What is the R1' fixture schema? — RESOLVED iteration 2: top-level list of 20 dicts, prompt text in `"text"` key (verified by reading lines 1-25).
- [x] Does `train/distill.py` support train/val split? — RESOLVED iteration 2: NO (verified full file 18-330). Val-loss diagnostic dropped per Edit-2b.
- [ ] If train loss collapses below 1.0 mid-training, do we abort early or run to completion for diagnostic? — Decision: run to completion (3 epochs) so the loss curve + output-diversity check are both available; that is cheap signal.
- [ ] If C9 PASS-provisional, what is the elicitation source for the n=80 R1'' expansion (to reach n=100)? Defer to C9.0 ralplan.
- [ ] If Scenario 2′ (LoRA-capacity bottleneck) triggers, is the C9.r ralplan executor-authored or planner-authored? Default: planner-authored, opens new ralplan from closure doc cite.
- [x] Should output-diversity-triple bucketing for dist_std / gain_std use fixed bins (e.g., [0, 0.05, 0.10, 0.20, ∞]) or quantile bins? — RESOLVED iteration 3 (Critic-A2): LOCKED to fixed bins. n_tracks: {1, 2, 3+}; dist_std: [0, 0.05), [0.05, 0.10), [0.10, 0.20), [0.20, ∞); gain_std: same as dist_std. Pre-registered in §5 Phase 6.5 to prevent p-hacking via post-hoc bin selection.
```

---

## 13. Final Checklist (Planner self-audit, iteration 2)

- [x] RALPLAN-DR summary at top (Principles 5, Drivers 3, Options ≥ 2 with bounded pros/cons; tradeoff tensions acknowledged per Architect §2)
- [x] ADR at end (Decision / Drivers / Alternatives / Why / Consequences / Follow-ups; updated for iteration 2)
- [x] Acceptance criteria testable BEFORE code (AC-1 to AC-18, of which AC-1 to AC-7 are pre-training-side; AC-16/17/18 NEW for iteration 2 edits)
- [x] Task flow top-down, executor-actionable (Phases 1–8; Phase 6 promoted to direct `run_phase6.py` invocation per Edit-4)
- [x] All 7 pressure-test points answered (Q1–Q7; Q1/Q2/Q3/Q5/Q7 substantially revised in iteration 2)
- [x] All 9 risks flagged with mitigations (R1–R9; R9 NEW for LoRA-capacity interpretive risk)
- [x] DELIBERATE mode: pre-mortem (3 scenarios + 1 NEW interpretive Scenario 2′) + expanded test plan (unit/integration/e2e/observability; val-loss dropped per Edit-2b)
- [x] Contamination check is a gate with correct fixture schema (Edit-3) + non-empty audit set assertion
- [x] Cost ceiling explicit with 2× abort trigger
- [x] Single A-style commit specified with PASS-provisional verdict label
- [x] Open questions captured for `.omc/plans/open-questions.md` (4 resolved, 4 deferred)
- [x] Plan saved to `.omc/plans/c9-diversity-sft-plan.md` for Architect re-review + Critic read
- [x] No implementation begun — plan-only
- [x] **Iteration 2 changelog appended at §14 below**

---

## 14. Iteration 2 Changelog

This iteration responds to Architect verdict ITERATE in `.omc/plans/c9-architect-review.md`. All 6 HIGH/MEDIUM blockers + 1 attribution improvement addressed. Empirical audit numbers verified by Planner before plan rewrite.

### Verifications performed (cited inline in plan body)

1. **|S| empirical audit (F1/F6)** — Verified by running `python3` audit on `eval/train_data_v6.jsonl` (1250 records). Confirmed Architect's numbers exactly:
   - multi-track (n≥2): **310 (24.8%)** ✓
   - dist_std ≥ 0.10 (track 0): **783 (62.6%)** ✓
   - gain_std ≥ 0.10 (track 0): **916 (73.3%)** ✓
   - el_std ≥ 0.10 (track 0): **468 (37.4%)** ✓
   - Union (≥1 of 4): **1066 (85.3%)** ✓
   - v9 size at 4× union: 1250 + 3×1066 = **4448** ✓
   - v9 size at 4× multi-track-only: 1250 + 3×310 = **2180** ✓
   - Post-upsample multi-track share (union): **27.9%** ✓
   - Post-upsample multi-track share (multi-track-only): **56.9%** ✓
   - **Verified by reading `eval/train_data_v6.jsonl` schema (record 0 has `messages` list with role=user/assistant content; assistant content is JSON-encoded array of track dicts).**

2. **`train/distill.py` train/val split (F2)** — **Verified by reading `train/distill.py` lines 1–330 in full.** Confirmed:
   - `build_model_and_tokenizer` (lines 18–84): no val signature.
   - `train` function (lines 87–250): single DataLoader from `load_jsonl(data_path)` (line 125, 175–181); no second DataLoader, no eval loop, no per-step val loss logging, no `--val-data` CLI flag.
   - `_build_parser` (lines 253–291): no `--val-data` or `--val-frequency-steps` flag.
   - The CLI flags exposed are `--data, --model-id, --output-dir, --lora-r, --lora-alpha, --target-modules, --max-length, --batch-size, --grad-accum, --lr-warmup, --lr-main, --epochs, --save-steps, --limit, --seed, --resume-adapter, --start-epoch, --resume-step, --wandb-project, --wandb-run-name` — none of these provide train/val split.
   - **Confirms Architect F2**: any val-loss diagnostic would require trainer patch ~+100 LOC, contradicting Principle 4. Iteration 2 adopts Edit-2b (drop val-loss, use output-diversity check).

3. **Fixture schema (F3)** — **Verified by reading `tests/fixtures/ood_prompts_r1_expansion.json` lines 1–25 (full file).** Confirmed:
   - Top-level: Python list (not dict).
   - Length: 20 dicts.
   - Each dict has keys `{id, category, text, expected_mode, direction, min_keyframes, max_keyframes}`.
   - **Prompt text is in `"text"` (NOT `"prompt"` as iteration 1 plan assumed, NOT `"id"` as Architect §3.5 suggested — both Architect and iteration 1 had partial schema knowledge; iteration 2 uses the verified `"text"` key).**
   - All 20 `text` values are unique.

4. **`run_r1prime_run9.sh` decoding flag forwarding (F4)** — **Verified by reading `eval/run_r1prime_run9.sh` lines 1–43 (full file).** Confirmed:
   - Line 21: accepts `${1:-run9}` as TAG.
   - Lines 34–41: invokes `eval/run_phase6.py` with `--adapter-path, --base-model, --max-new-tokens, --fixture-path, --out, --summary-out` — **NO `--temperature, --top-p, --repetition-penalty, --do-sample` flags forwarded**.
   - **Confirms Architect F4**: iteration 1's `bash eval/run_r1prime_run9.sh run12-c9 --temperature 0.3 ...` would silently drop the decoding flags. Iteration 2 adopts Edit-4 (direct `run_phase6.py` invocation).

### Fixes applied by F-number and Edit-number

| Blocker | Architect recommendation | Iteration 2 fix | Plan sections updated |
|---|---|---|---|
| **F1/F6 — Upsample math wrong by ~2×, hypothesis not delivered** | Edit-1: switch to multi-track-only selection | Applied. Selection rule changed from 4-axis union to multi-track-only. \|S\| = 310, v9 = 2180, post-upsample MT share = 56.9% (parity crossed). dist/gain/el reported as diagnostics. | §0 Options (A vs A′), §1.1, §1.2 wall-time, §2 work objectives 1, §3 guardrails, §4 Q1 (math redone), §4 Q2 (axes decision flipped), §5 Phase 2 module API, §5 Phase 3 verify, §7 AC-3/AC-5 bounds tightened, §11 ADR Decision/Why/Alternatives, §14 verification 1 |
| **F2 — Val-loss diagnostic infeasible** | Edit-2b: drop val-loss diagnostic, lean on output-diversity check | Applied. Val-loss removed from Phase 5 monitor, observability table, Q3 detection. Output-diversity-triple count + novelty-fingerprint ratio added as memorization detectors. AC-16 NEW requires both in closure doc. Disclosed weakness: narrower detection envelope; Edit-2a (trainer patch) explicitly rejected. | §0 Principles 4, §3 Must Have/Must NOT Have, §4 Q3 (entire section revised), §5 Phase 5 monitor, §7 AC-16 NEW, §8 R2 revised, §9 Scenario 1 detection, §10 observability val-loss row removed, §11 ADR Why, §12 open question resolved, §14 verification 2 |
| **F3 — Audit snippet schema wrong** | Edit-3: re-read fixture, fix snippet, add non-empty audit set assertion | Applied. Audit snippet rewritten using verified `"text"` key + top-level list iteration + explicit `assert len(r1_texts) == 20` + correct v6/v9 record schema (`messages` list with role=user content). | §0 Principles 5, §4 Q5 (snippet rewritten), §5 Phase 2 unit tests, §5 Phase 3 verify, §7 AC-4 expanded, §10 unit tests, §14 verification 3 |
| **F4 — Wrapper doesn't forward decoding flags** | Edit-4: invoke `run_phase6.py` directly | Applied. Phase 6 spec now uses direct `eval/run_phase6.py` invocation with explicit `--temperature 0.3 --top-p 0.95 --repetition-penalty 1.1 --do-sample` flags. Wrapper not used for Phase 6. Alternative (extending wrapper) noted but not chosen. | §1.3, §2 work objectives 4, §5 Phase 6 (entire section rewritten with full CLI), §7 AC-9 expanded, §8 R8 revised, §14 verification 4 |
| **F5 — n=20 gate statistically thin** | Edit-5b: n=20 provisional, n=100 blocking | Applied. n=20 verdict labeled PASS-provisional. n=100 re-validation promoted from §11 follow-up to BLOCKING gate before downstream routing. Commit message format updated to `PASS-provisional|PARTIAL|FAIL`. Edit-5a (Wilson LCB at n=20) explicitly rejected with rationale. | §0 Drivers 3, §2 work objectives 5, §3 Must Have/Must NOT Have, §4 Q7 (entire section revised), §5 Phase 7 gate table, §5 Phase 8 commit, §7 AC-14/AC-15/AC-17 NEW, §8 R6 revised, §9 Scenario 3 response, §11 ADR all fields, §14 verification (F5 is policy-only, no code verification needed) |
| **Edit-6 — beam-on-run12-c9 follow-up** | Pre-register C8.2 as post-C9 follow-up | Applied. C8.2 (beam-on-run12-c9, post-C9-non-FAIL) added to closure template §7, ADR Follow-ups, AC-18 NEW. | §4 Q6 (addition), §6 closure template, §7 AC-18 NEW, §11 ADR Follow-ups |
| **§0 Tradeoff 1 (duplication vs. sample-weight)** | Acknowledge | Disclosed in §0 tradeoff tensions; defended on simplicity + composability grounds; Option B pre-registered as augmentation follow-up. | §0 tradeoff tensions list |
| **§0 Tradeoff 2 (threshold cliff)** | Acknowledge | Disclosed; continuous-weight upsample named as future work in §11 ADR Follow-ups. | §0 tradeoff tensions list, §11 ADR Follow-ups |
| **§0 Tradeoff 3 (LoRA capacity vs. effective task diversity)** | Add as interpretive risk in §9 pre-mortem | Applied. Scenario 2′ NEW added: LoRA-capacity bottleneck masquerading as data-lever FAIL. R9 NEW added. Closure template §8 NEW: LoRA-capacity-vs-data-rebalance interpretation note. AC-11 expanded to require this section. C9.r (LoRA rank ablation) named as conditional follow-up. | §0 tradeoff tensions list, §6 closure template §8, §7 AC-11 expanded, §8 R9 NEW, §9 Scenario 2′ NEW, §11 ADR Consequences/Follow-ups |

### What did NOT change

- Adapter recipe (r=16, q,v, all other run9 hyperparams) — frozen per v2.1 ADR §3.
- Decoding policy hierarchy (greedy + C8-winning, both reported) — Q4 verdict was CONFIRM in Architect §3.4.
- Contamination preservation logic (upsample-of-contamination-free = contamination-free by construction) — Q5 logic was CONFIRM; only the audit snippet schema was wrong (F3, fixed).
- C8.1 (beam on run9) separation — Q6 verdict was CONFIRM in Architect §3.6.
- Cost ceiling structure (6 GPU-h budget, 12 GPU-h hard abort) — unchanged; actual wall-time drops from 6h → 4.5h due to smaller corpus.
- Single A-style commit + `pytest -m 'not live'` ≥ 288 gate — unchanged.

### Predicate for Architect re-approval

- **F1/F6**: empirical |S| reconciled to 310 (multi-track-only); v9 = 2180 sized; post-upsample MT share = 56.9% (parity crossed). AC-3 bound tightened to [2100, 2250]. AC-5 bound raised to ≥ 0.55. Iteration 1's union math falsification documented.
- **F2**: val-loss path decided (Edit-2b — drop diagnostic, no trainer patch); Principle 4 preserved; output-diversity check + novelty fingerprint are the new memorization detectors; disclosed-weakness note included.
- **F3**: audit snippet schema corrected against verified `"text"` key; non-empty audit set assertion (`assert len(r1_texts) == 20`) added; unit test for empty-fixture case added.
- **F4**: Phase 6 command spec-promoted to direct `eval/run_phase6.py` invocation with full flag set; wrapper script not used for Phase 6.
- **F5**: n=20 verdict semantics resolved (provisional + n=100 blocking, Edit-5b); commit message format updated; AC-17 NEW.
- **Edit-6**: C8.2 (beam-on-run12-c9) pre-registered as post-C9 follow-up.
- **Tradeoff tensions**: §0 documents all three Architect-flagged tensions; §9 Scenario 2′ NEW + R9 NEW + closure §8 NEW address the LoRA-capacity interpretive risk; closure must adjudicate both readings before claiming falsification.

**Estimated effort to next iteration (if Architect re-review escalates)**: <30 minutes for any single F-blocker fix; iteration 2 is intended as the final pre-Critic plan.

---

## 15. Iteration 3 Changelog (FINAL — Critic in-flight precision corrections)

This iteration responds to Critic verdict ITERATE in `.omc/plans/c9-critic-review.md`. Architect v2 returned APPROVE. Critic explicitly authorized inline corrections during plan-promotion: "No Planner re-pass required after this iteration; treat as in-flight precision corrections during plan-promotion. After your edits, executor takes over directly."

All 5 Critic findings (2 MAJOR + 3 MINOR) resolved inline. Architect-approved structure unmodified. After this output, executor takes over directly.

### Critic finding → location/text fix mapping

| Critic-A# | Severity | Issue | Fix location(s) | Edit applied |
|---|---|---|---|---|
| **A1** | MAJOR | AC-8 wall-time provenance fabricated (claimed "6h on 1250 records"; actual measured run9 = 92 min = 1.5 GPU-h via wandb run-20260506_161407 start → train/adapters/run9/final_epoch3 mtime 17:46:04; data-linear scaling to 2180 = 2.67 GPU-h) | §1.2 (line 98 + ~line 172 Q1 math), §3.3 cost ceiling, §5 Phase 5 header + monitor, AC-8 | Replaced wall-time with measured provenance: "~2.6 GPU-h expected; 6 GPU-h budget; 12 GPU-h hard abort"; AC-8 acceptance band widened to 1.3h–6.75h so executor doesn't flag a fast finish as anomalous; full provenance text in §1.2 |
| **A2** | MAJOR | Output-diversity-triple bin edges define the gate but were deferred to executor (§12 open question) → post-hoc bin selection enables p-hacking | NEW §5 Phase 6.5 (pre-registered bin edges + run9 baseline + relative gate); §5 Phase 7 gate language replaced (was "<3 unique triples"); AC-16 updated to reference Phase 6.5 baseline + relative gate; §12 open question moved to RESOLVED | Locked bin edges in plan body: n_tracks {1,2,3+}; dist_std/gain_std bins [0,0.05)/[0.05,0.10)/[0.10,0.20)/[0.20,∞); 3×4×4=48 cells. Executor computes RUN9_TRIPLE_COUNT from run9 JSON; gate is RELATIVE (run12-c9 triple count > RUN9_TRIPLE_COUNT for no recategorization) |
| **A3** | MINOR | std formula not specified (ambiguity between numpy ddof=0 vs ddof=1 across C9.x siblings) | §5 Phase 2 module API behavior list; AC-2 (sub-test added) | Added "std formula: numpy.std(values, ddof=0)  # population std (matches Planner audit; locked for C9.x sibling reproducibility)" to Phase 2; AC-2 sub-test asserts audit JSON includes "std_formula": "numpy.std(ddof=0)" field |
| **A4** | MINOR | Scenario 2′ disambiguation hand-wavy ("lower a priori support" language) | §9 Scenario 2′ adjudication paragraph | Replaced with numeric decision rule: (a) mtr@greedy ≥ 0.10 AND single-track regression ≥ 10pp → C9.r capacity probe; (b) mtr@greedy ≤ 0.05 AND single-track regression ≤ 5pp → C10; (c) otherwise → closure-doc author adjudicates explicitly with reasoning, no auto-route |
| **A5** | MINOR | Greedy eval missing --repetition-penalty 1.0 (HF generate() applies repetition_penalty in greedy mode too via logits modification before argmax; default of 1.0 matters for reproducibility) | §5 Phase 6 greedy invocation block | Added `--repetition-penalty 1.0` flag; updated parenthetical from "default T/P/R don't matter when do_sample is false" to "T/P irrelevant in greedy mode; --repetition-penalty 1.0 set explicitly to match run9 baseline (HF applies repetition_penalty in greedy too)" |

### Verifications performed for iteration 3

- **A1 wall-time provenance**: cited Critic's measured filesystem evidence (`wandb/run-20260506_161407-ky3ke84o` start tag 16:14:07; `train/adapters/run9/final_epoch3/adapter_config.json` mtime 2026-05-06 17:46:04 → 92 min = 1.5 GPU-h on 1250 records; data-linear scaling to 2180 = 1.53h × 2180/1250 = 2.67h). Budget retained at 6h for safety margin (2.3× expected); hard abort at 12h (4.6× expected). AC-8 acceptance band 1.3h–6.75h covers ~0.5×–2.5× of expected so executor never flags a fast finish in this range.
- **A2 bin edges + relative gate**: locked bins are uniform 0.05 increments to 0.10, then doubling to 0.20, then open-ended; 48-cell space is small enough to make "≥ RUN9_TRIPLE_COUNT" a meaningful comparison at n=20. Executor computes RUN9_TRIPLE_COUNT once from `eval/results_phase6_run9_r1exp.json` (already exists); no additional inference required. Gate is RELATIVE (improve over run9) not absolute (≥3), per Critic prescription.
- **A3 std formula**: numpy.std default is ddof=0 (population std). Planner audit script used numpy default; locking to ddof=0 matches the audit and prevents any future C9.x sibling from silently using pandas default (ddof=1 sample std). Audit JSON field is plain string "numpy.std(ddof=0)".
- **A4 numeric thresholds**: 0.10/0.05 mtr thresholds + 10pp/5pp regression thresholds were chosen to bracket "clear" signals (≥0.10 mtr improvement and ≥10pp single-track regression are both unambiguous shifts at n=20) versus "flat" signals (≤0.05 mtr and ≤5pp regression are within n=20 noise envelope). Intermediate signature explicitly delegates to closure-doc author for manual adjudication with reasoning (no auto-route).
- **A5 repetition_penalty in greedy**: Critic's note confirmed by HF transformers docs — `generate()` applies `repetition_penalty` via `RepetitionPenaltyLogitsProcessor` which modifies logits before argmax even when `do_sample=False`. Default 1.0 is a no-op but explicit flag is the reproducibility-safe choice. Run9 baseline used default 1.0 (was not explicit either), so `--repetition-penalty 1.0` matches.

### What did NOT change in iteration 3

- Architect-approved structure: section ordering, RALPLAN-DR summary, ADR fields, pre-mortem scenarios, expanded test plan — all unmodified per Critic instruction "DO NOT re-architect. DO NOT modify Architect-approved structure. Mechanical edits ONLY."
- Iteration 2 fixes (F1/F2/F3/F4/F5/F6 + Edits 1/2b/3/4/5b/6) — all preserved.
- Adapter recipe (r=16, q,v, all other run9 hyperparams) — frozen.
- Multi-track-only selection (|S|=310, v9=2180, 4× upsample, post-upsample MT share 56.9%) — preserved.
- Decoding policy hierarchy (greedy + C8-winning, both reported) — preserved; greedy command gained explicit `--repetition-penalty 1.0`.
- Contamination preservation logic — preserved.
- Single A-style commit + `pytest -m 'not live'` ≥ 288 gate — preserved.

### Promotion-ready predicate

- [x] §1.2 wall-time text matches Critic-A1 prescription exactly (provenance citation with wandb timestamp + mtime + linear scaling math)
- [x] §5 Phase 6.5 new sub-section present with LOCKED bin edges (Critic-A2)
- [x] §5 Phase 2 has `numpy.std(ddof=0)` spec (Critic-A3)
- [x] §9 Scenario 2′ has numeric decision rule with explicit thresholds (Critic-A4)
- [x] §5 Phase 6 greedy invocation includes `--repetition-penalty 1.0` (Critic-A5)
- [x] AC-8 updated (Critic-A1); AC-16 updated (Critic-A2); AC-2 sub-test added (Critic-A3)
- [x] §12 open-question on bin edges moved to RESOLVED
- [x] Status header updated to "READY FOR EXECUTION (iteration 3, all Critic findings resolved inline)"
- [x] Architect-approved structure unmodified

**READY FOR EXECUTION.** Executor takes over directly.
