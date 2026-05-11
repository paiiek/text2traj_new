# C9 Diversity-Weighted SFT — Architect Review (RALPLAN consensus)

**Plan**: `.omc/plans/c9-diversity-sft-plan.md` (571 lines, DELIBERATE mode)
**Base commit**: `d538d6d` (main, clean)
**Reviewer lane**: Architect (read-only)
**Verdict**: **ITERATE** — plan is structurally sound and the predicate is correct, but three load-bearing claims fail mechanical verification against the repo. Critic must not approve until Planner produces iteration 2 fixing these.

---

## 1. Antithesis (steelman counter-position)

**The strongest argument against running C9 as specified, even at zero implementation defects:**

> *Verbatim 4× upsampling on token-CE loss is mathematically near-isomorphic to a constant class-weight on the minority cohort — and the Planner has already cited the diagnostic claim that **"token-CE on duplicates is a near-zero gradient signal beyond the first epoch"** (plan §9 Scenario 1). The Planner accepts this in the pre-mortem (Scenario 1 = "most likely") but still picks Option A.*
>
> *If the most-likely outcome of the experiment is "memorization PARTIAL with the same multi-track gap," and the recovery path is **already pre-named** as C9.2 (Option B, augmented upsample) — then the Bayes-optimal plan is to **run Option B as the baseline** and let Option A be the falsification target. Running A first burns 6 GPU-h to confirm what the Planner has effectively already conceded: identity replication is the **lower-information** experiment.*
>
> *The "single-variable purity" defense (plan §0 Option A pros) does not actually buy isolation: at the start of training the model has never seen R1', so "did data re-balancing change weights" is **always** what is being tested — augmentation does not change the variable being changed (the data distribution); it changes the *quality* of the data perturbation. The Planner is confusing **single-knob** with **single-axis-of-information**.*

The Critic should put this antithesis to the Planner and force an explicit rebuttal (or a swap to Option B as baseline).

---

## 2. Tradeoff tensions under-emphasized

### 2.1 Upsampling = duplication ≠ augmentation (informational content)
- The plan treats verbatim re-inclusion as "teaching importance" (plan §3, §4 Q1).
- Mechanically: token-CE on duplicated records reduces the per-step loss on those samples without injecting any new gradient direction. After ~1 epoch, the loss on the duplicated cohort is near floor; gradients are noise.
- **Sample weights** (a `loss_weight` field per record consumed by the loss reduction) are informationally equivalent to upsample but cost ~0 GPU-h overhead. The plan does not consider this alternative.
- Counter from Planner could be: "the v2.1 ADR §3 row C9 spec literally says 'upsample 4×'." Verified — `docs/v2.1_capacity_track_adr.md:111` says "upsample multi-track + dist/gain-varying examples 4× → ~3000 records." But the ADR was written *before* the plan; revising the ADR to permit sample-weighting is a minor edit.

### 2.2 Cliff at the diversity threshold
- The selection criteria (≥2 tracks ∨ dist_std ≥ 0.10 ∨ gain_std ≥ 0.10 ∨ el_std ≥ 0.10) are **thresholded**: a record with dist_std = 0.099 gets 1× weight; a record with dist_std = 0.101 gets 4× weight. **40× weighting ratio across a 2% threshold gap.**
- Continuous alternative: `weight(record) = 1 + 3 × min(1, dist_std/0.10) × ... ` or similar. Same single-knob discipline, no cliff.
- The plan's Q2 answer ("all 4 axes") does not address this orthogonal concern.

### 2.3 Frozen LoRA recipe vs. effective task size
- Planner correctly refuses to scale capacity (plan §1.2). But upsampling makes the minority cohort ~45% of training (plan §4 Q1 estimate — see §4.1 of this review for empirical correction).
- With r=16 and q,v only, the effective fit budget is fixed. If the task becomes "fit two roughly-equal-mass modes" instead of "fit majority mode with minority tail," the same ~9.4M trainable params now serve a harder optimization. A FAIL could be misread as "data re-balancing doesn't help" when the real failure is "r=16 q,v cannot fit both modes."
- This is a genuine confound. The plan's Q3 detection plan (loss curves) is necessary but not sufficient — *both* memorization and capacity-bottleneck can show the same train-low/val-high signature.

### 2.4 C8.1 absorption vs. parallel
- Planner's Q6 answer (keep separate) is sound *for attribution* but ignores wall-time arithmetic.
- C8.1 = beam search on **run9** is the cited variant. Architect concurs: beam-on-run9 is decoder-axis-on-fixed-weights, completely orthogonal to C9. Absorbing it (running beam on **run12-c9**) would confound and is correctly rejected.
- **However**: Planner should note that *after* C9 closes, beam-on-run12-c9 becomes a follow-up worth running. The plan does not pre-register this.

---

## 3. Per-question verdicts (Q1–Q7)

### Q1 — Upsample factor 4× — **REFINE (math is wrong)**
- **Plan claim** (§4 Q1): "|S| ≈ 500 (rough estimate); corpus = 1250 + 3×500 = 2750."
- **Architect verification** (parsed `eval/train_data_v6.jsonl` 1250 records, computed n_tracks per record + per-track-0 keyframe std for dist/gain/el):

| Metric | Plan estimate | Empirical |
|---|---|---|
| multi-track (≥2) | 24.8% (310) | **24.8% (310)** ✓ |
| dist_std ≥ 0.10 (track 0) | (not specified) | **62.6% (783)** |
| gain_std ≥ 0.10 (track 0) | (not specified) | **73.3% (916)** |
| el_std ≥ 0.10 (track 0) | (not specified) | **37.4% (468)** |
| **\|S\| (union, ≥1 of 4 axes)** | **~500 (rough)** | **1066 (85.3%)** |
| Projected v9 size at 4× | **~2750** | **4448** |

- The selection criteria are **so permissive** that 85.3% of v6 qualifies — far from a "minority cohort." The plan's "minimum-deviation falsification" framing collapses: at |S|=1066, you are upsampling almost the entire corpus, with a fixed 14.7% NOT upsampled. The "4× the minority" intuition no longer applies.
- **AC-3 fails as written**: bound is `[2500, 3500]`; empirical projection is 4448.
- **Impact on §4 Q1 math**: "Multi-track share after upsample (assuming \|S\| ⊃ all 310 multi-track records) = (4×310 + others) / 2750 = ~45%" — recomputing with empirical |S|: multi-track share after upsample = (4×310) / 4448 = **27.9%**, only marginally above the 24.8% baseline. **The hypothesis "push multi-track to parity" is not achieved at 4× under the current selection criteria.**
- **Required iteration**: Planner must either (a) tighten thresholds (e.g., dist_std ≥ 0.20, multi-track-only) so |S| is genuinely a minority, or (b) keep the broad selection but raise the multi-track-specific weight (e.g., ×8 for multi-track records, ×2 for others), or (c) acknowledge that the experiment is "upsample everything diverse" rather than "rebalance minority to majority" and rewrite the hypothesis. **Currently the plan's math does not deliver what its hypothesis claims.**

### Q2 — All 4 axes vs. multi-track only — **REJECT as currently posed**
- Compounds the Q1 problem: doing all 4 axes is precisely why |S|=1066 (85%). Multi-track-only would give |S|=310, projected v9 = 1250 + 3×310 = 2180, multi-track share = (4×310)/2180 = **56.9%** — actually crosses majority parity as the §4 Q1 math intends.
- The "ADR §3 row C9 spec already names multi-track + dist/gain-varying" defense is weak: the ADR row is the *predicate*, not a frozen wire spec. It can be refined in the ralplan signoff (ADR §4 explicitly allows that — this *is* the signoff).
- **Synthesis proposal** (see §5 below): multi-track-only as primary; report multi-axis as a diagnostic on what *would* have changed.

### Q3 — Overfitting detection — **REJECT (mechanically infeasible as specified)**
- **Plan claim** (§4 Q3): "hold out 10% of v6 (125 records, *not* upsampled, *not* contaminating R1') as a validation set. Compute loss every 50 steps on val."
- **Architect verification**: read `train/distill.py` end to end. The only `split` reference in the training pipeline is `train/data.py:107` (prompt/completion token boundary for label masking). There is **no train/val split mechanism**, no val dataloader, no eval loop, no `--val-data` flag, no per-step val loss logging.
- This means Phase 5's "Monitor: Val loss endpoint (10% v6 held-out subset): should remain < 1.9" is **unimplementable without a code patch** to `train/distill.py`.
- The plan §0 Principle 4 ("Reuse, don't invent") says "The only new code is the upsampler and the launcher wrapper." That is **inconsistent with** the val-loss diagnostic. The plan is silently asking the executor to patch the trainer.
- **Required iteration**: either (a) spec the trainer patch explicitly (new file? new CLI flags? new dataloader? eval frequency?) — this is non-trivial scope creep, ~+100 LOC + tests, or (b) drop val-loss diagnostic and rely solely on R1' n=20 + train-loss-endpoint heuristic — but then the memorization risk (R2, MEDIUM impact) has no detection beyond "output diversity check" (§4 Q3 item 4), which is a *post-training* signal.
- This is the **single biggest blocker** for Critic approval.

### Q4 — Decoding policy primary vs. secondary — **CONFIRM**
- Verified: `eval/run_phase6.py:120-123` accepts `--temperature`, `--top-p`, `--repetition-penalty`, `--do-sample`. Both decoding policies are mechanically runnable.
- Verified: `docs/v2.1_c8_decoding_sweep_closure.md:81-83` confirms best pass_rate cell = T=0.3, P=0.95, R=1.1 → pass_rate=0.800. C8-winning policy claim is correct.
- The Planner's hierarchy (greedy for weights-isolation, C8-winning for PASS gate, both reported) is the right answer.
- **Minor caveat**: `eval/run_r1prime_run9.sh` does NOT forward decoding flags — it only accepts `${1:-run9}` as TAG (line 21) and invokes `run_phase6.py` with no decoding flags (lines 34–41). The plan §5 Phase 6 command `bash eval/run_r1prime_run9.sh run12-c9 --temperature 0.3 ...` **silently drops the flags** (bash positional arg model). Plan §5 Phase 6 already acknowledges this in a parenthetical: "Exact CLI may need adjustment...if not, invoke `eval/run_phase6.py` directly." Good — but this should be promoted from parenthetical to a definite spec: invoke `run_phase6.py` directly. The wrapper script is **not** decoding-flag-aware.

### Q5 — Contamination preservation — **CONFIRM**
- Logic is sound: v6 has 0/20 R1' overlap (cited in plan, traceable through v2 Phase 4 §1); upsample = duplication of a contamination-free set is contamination-free by set algebra.
- The audit gate (§4 Q5) is a belt-and-suspenders check; correctly framed as a script-bug catch.
- **One caveat**: the audit code in §4 Q5 references `r1['prompts']` as a list of dicts with a `'prompt'` field. The actual fixture (`tests/fixtures/ood_prompts_r1_expansion.json`, 25 lines, list-of-dicts at top level per `eval/run_phase6.py:148`) uses `p["id"]` not `p["prompt"]`. The audit snippet would silently produce empty `r1_prompts` set and falsely PASS. **Required iteration**: spec the audit against the real fixture schema (verified path: top-level list, each item `{"id": ..., "prompt": ..., ...}`).

### Q6 — C8.1 separate vs. absorbed — **CONFIRM**
- The Planner's attribution logic is correct: beam-on-run9 tests decoder-on-fixed-weights; absorbing into C9 would test data-changed + decoder-changed = confound.
- No GPU contention since C8.1 is inference-only on the existing run9 adapter.
- See §2.4 above for the under-emphasized follow-up: beam-on-run12-c9 should be pre-registered as a post-C9 follow-up.

### Q7 — n=100 re-validation on PASS — **REFINE**
- The pre-registration in closure §6 is a sound *commitment device* but not a *statistical defense* against the n=20 fluke.
- **Wilson LCB math sanity check at n=20**: pass_rate=0.75 with k=15 → Wilson LCB 95% ≈ 0.53. Plan's open-question §11 acknowledges "Wilson LCB envelope ±0.10." The plan's PASS gate is point-estimate (`pass_rate ≥ 0.75`), not LCB-based.
- **Risk**: a PASS that lands at exactly 15/20 (point=0.75, LCB=0.53) is statistically indistinguishable from 13/20 (point=0.65, LCB=0.43). Pre-registering n=100 is correct, but the **point-estimate verdict** at n=20 is fragile.
- **Required iteration**: either (a) raise the n=20 verdict threshold to a Wilson-LCB-based gate (e.g., LCB ≥ 0.55 corresponds to ~17/20 point), or (b) explicitly accept that PASS at n=20 is **provisional** and n=100 re-validation is the *real* gate (gate-deferred routing). The current plan implies (a) operationally (PASS routes to "DPO deprioritized") but uses (b)-style soft commitments. Pick one.
- This matches the C8 closure's own treatment: C8 PARTIAL was called even though one cell hit 0.800 point, because no cell *also* hit the mtr bar. The composite-gate discipline is correct; the n=20 noise envelope is a separate concern.

---

## 4. Soundness flags (blocking Critic approval)

| # | Flag | Severity | Reference |
|---|---|---|---|
| **F1** | Q1 math wrong: empirical \|S\|=1066 (85.3%), not ~500. AC-3 bound [2500,3500] would FAIL (actual ≈ 4448). The "minimum-deviation falsification" framing collapses. | **HIGH** | plan §4 Q1; Architect §3.1 above |
| **F2** | Train/val split is required by Q3 detection plan but DOES NOT EXIST in `train/distill.py`. Plan §0 Principle 4 says "only new code is upsampler + launcher" — inconsistent. Either spec the trainer patch (scope creep) or drop val-loss diagnostic (R2 mitigation weakens). | **HIGH** | plan §4 Q3, §5 Phase 5; `train/distill.py:18-330` (full file, no split logic); Architect §3.3 above |
| **F3** | Contamination audit snippet uses wrong fixture schema (`p['prompt']` vs actual `p['id'] / p['prompt']` top-level list). Would silently PASS empty-set check. | MEDIUM | plan §4 Q5; fixture is list-of-dicts, verified via `eval/run_phase6.py:148` |
| **F4** | Phase 6 command `bash eval/run_r1prime_run9.sh run12-c9 --temperature 0.3 ...` silently drops flags. Wrapper script (line 21, line 34-41) does NOT forward decoding flags. Plan acknowledges in parenthetical but doesn't promote to spec. | MEDIUM | plan §5 Phase 6; `eval/run_r1prime_run9.sh:21,34-41` |
| **F5** | PASS gate at n=20 uses point-estimate `pass_rate ≥ 0.75`. Wilson LCB at n=20 is ±0.10, so PASS at exactly 15/20 is statistically thin. Pick: LCB-gate OR explicit "n=20 is provisional, n=100 is real gate." | MEDIUM | plan §4 Q7, §5 Phase 7; C8 closure §3.3 Position B precedent |
| **F6** | The 4-axis selection at empirical |S|=1066 only raises multi-track share from 24.8% → 27.9% post-upsample (not the "~45% parity" claimed). The named hypothesis ("rebalance minority to majority on the multi-track axis") is not delivered by the proposed mechanism. | **HIGH** | plan §4 Q1 math vs Architect §3.1 empirical |

**F1, F2, F6 are HIGH and individually sufficient to block.** F3, F4, F5 are MEDIUM and should be batched into the same iteration.

---

## 5. Synthesis proposals (concrete edits for Planner iteration 2)

### Edit-1 (resolves F1, F6 — Q1 math)
Replace §4 Q1 and §0 Option A spec with: **multi-track-only selection as the primary**.

- Selection rule: `S = {records with n_tracks ≥ 2}`; |S| empirical = 310.
- v9 size at 4× = 1250 + 3×310 = **2180 records**. AC-3 bound updates to `[2000, 2500]`. SFT wall-time drops to ~4.5 GPU-h.
- Multi-track share post-upsample = (4×310) / 2180 = **56.9%** → cleanly crosses parity, matches the §4 Q1 narrative.
- Other 3 axes (dist/gain/el std) **reported as diagnostics** in `eval/upsample_v9_audit.json` (no upsample applied), so the closure doc can attribute "did the un-upsampled axes also move?" as a side-channel signal.
- Trade-off: loses the "all 4 axes simultaneously" diagnostic value. Defended: see Q2 verdict — multi-track is the only axis where v6 is record-level minority; dist/gain/el are *keyframe-level* defaults inside otherwise-diverse records. Upsampling on dist_std is not what fixes "model outputs dist=0.5" — it adds duplicates of records that already vary, which is uninformative.

### Edit-2 (resolves F2 — train/val split)
Pick exactly one of:
- **2a**: Spec a `train/distill.py` patch in plan §5 Phase 2.5 (new phase): add `--val-data PATH`, `--val-frequency-steps N` flags; build a second DataLoader from a held-out 10% pre-upsample v6 split (seed=42); compute val loss inside the existing epoch loop (~40 LOC + 2 unit tests). Add AC-2.5 covering the patch. Update Principle 4 to include the trainer patch.
- **2b**: Drop val-loss diagnostic from Phase 5 monitor list and from §4 Q3 item 2. Strengthen §4 Q3 item 4 (output-diversity-on-R1' as memorization detector) and §4 Q3 item 1 (train-loss endpoint as the *only* loss-side signal). Update R2 mitigation in §8 to acknowledge the weaker detection envelope.

Architect recommends **2b** — keeps the brownfield discipline and the 6 GPU-h budget. Memorization detection is genuinely weaker, but the closure §5 output-diversity check (R1' multi-track outputs that repeat upsampled labels verbatim) is the operationally informative signal anyway.

### Edit-3 (resolves F3 — contamination audit)
Replace the §4 Q5 snippet with one that reads the real fixture schema:

```python
fixture = json.loads(open('tests/fixtures/ood_prompts_r1_expansion.json').read())
r1_prompts = set(p['prompt'] for p in fixture)  # top-level list of dicts
```

Note: a one-line `assert len(r1_prompts) == 20` belt-check defends against a future schema change.

### Edit-4 (resolves F4 — Phase 6 command)
Promote the parenthetical to spec. §5 Phase 6 becomes:

```bash
# Primary: C8-winning (invoke run_phase6.py directly; wrapper does not forward decoding flags)
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /home/seung/miniforge3/bin/python3 eval/run_phase6.py \
  --adapter-path train/adapters/run12-c9/final_epoch3 \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --max-new-tokens 1536 \
  --fixture-path tests/fixtures/ood_prompts_r1_expansion.json \
  --temperature 0.3 --top-p 0.95 --repetition-penalty 1.1 --do-sample \
  --out eval/results_phase6_run12-c9_r1exp.json \
  --summary-out eval/results_phase6_run12-c9_r1exp.summary.md

# Secondary: greedy (omit --do-sample; default T/P/R don't matter when do_sample=false)
... --temperature 0.0 --out eval/results_phase6_run12-c9_greedy_r1exp.json ...
```

Alternative: patch `eval/run_r1prime_run9.sh` to forward `${@:2}` to `run_phase6.py`. ~3 LOC, but expands the principle 4 "no new code" exemption. Architect mild preference: invoke directly; less code surface.

### Edit-5 (resolves F5 — n=20 verdict gate)
Pick one of:
- **5a**: Add Wilson LCB threshold to AC-15: `pass_rate ≥ 0.75 AND wilson_lcb_95(pass_rate) ≥ 0.55 AND multi_track_ratio ≥ 0.15`. This requires k ≥ 17 / 20 for PASS, not k ≥ 15.
- **5b**: Re-label the n=20 verdict as **provisional**; make the n=100 re-validation (currently §6 of closure template) a *blocking* follow-up before any downstream routing claim (DPO deprioritized, C9.1 ablation opens). Update plan §5 Phase 7 routing table accordingly.

Architect recommends **5b** for cost reasons (no extra Wilson cell required; matches C8 closure §3.3 Position B precedent of "point-gate, then disclose LCB"). But Critic may prefer 5a for crisper closure semantics.

### Edit-6 (no-blocker, attribution improvement)
Pre-register beam-on-run12-c9 as a *post-C9* follow-up in plan §11 ADR Follow-ups. This is the C8.1-after-C9 experiment named in §2.4 of this review — it is cheap (inference only), it sits adjacent to C8.1 (beam-on-run9) in the design space, and registering it now means the closure doc can cite a defined follow-up rather than opening yet another ralplan.

---

## 6. Mechanical verification log

| Claim | Source | Verified file:line |
|---|---|---|
| v6 has 1250 records | plan §1.1, §4 Q1 | `wc -l eval/train_data_v6.jsonl` → 1250 ✓ |
| v6 multi-track ratio = 24.8% | plan §1.1, §4 Q1 | parsed 1250/1250 records, n_tracks≥2 count=310, 310/1250=0.248 ✓ |
| v6 |S| (4-axis) = ~500 | plan §4 Q1 | parsed empirically: |S|=1066 (85.3%) ✗ |
| `train/distill.py` accepts `--target-modules q_proj,v_proj` | plan §1.2 | `train/distill.py:264-271` ✓ (also accepts "all-linear") |
| `train/distill.py` has train/val split | plan §4 Q3 (implied) | full file read; **only "split" reference is `train/data.py:107` for prompt/completion token boundary** ✗ |
| `eval/run_phase6.py` accepts `--temperature/--top-p/--repetition-penalty/--do-sample` | plan §1.3 | `eval/run_phase6.py:120-123` ✓ |
| C8 patch landed at commit `a462740` | plan §1.3 | `git show --stat a462740` confirms commit subject "feat(v2.1): C8 — decoding sweep on run9, PARTIAL" with `eval/run_phase6.py: +--repetition-penalty flag (additive)` ✓ |
| C8 winning cell = T=0.3, P=0.95, R=1.1 → 0.800 | plan §1.3 | `docs/v2.1_c8_decoding_sweep_closure.md:45,81-83` ✓ |
| `eval/run_r1prime_run9.sh` accepts a tag arg | plan §1.3 | `eval/run_r1prime_run9.sh:21` (`TAG="${1:-run9}"`) ✓ |
| `eval/run_r1prime_run9.sh` forwards decoding flags | plan §5 Phase 6 (assumed) | `eval/run_r1prime_run9.sh:34-41` — invokes `run_phase6.py` with NO decoding flags ✗ |
| `eval/dedup_train_data.py` exists | plan implicit (composability) | `head -1 eval/dedup_train_data.py` ✓ (v2 Phase 4 §1 surgery script) |
| `docs/v2_mode_collapse_diagnostic.md` defines 4 axes | plan §1.1, §4 Q2 | confirmed lines 23–27, 47–50; 5 attractors named (single-track, dist=0.5, gain=0.8, el=0, single-kf) ✓ |
| ADR §3 row C9 spec | plan §0, §4 Q2 | `docs/v2.1_capacity_track_adr.md:111` says "upsample multi-track + dist/gain-varying examples 4× → ~3000 records, same r=16 q,v recipe" — note: "multi-track + dist/gain-varying" is the spec, not "4 axes including el." Plan adds el_std as 4th axis without ADR cite. Architect flags this as minor scope drift. |
| Project pytest gate is 288 passed | plan §3.1, AC-13 | not re-verified in this review; cite is to plan precedent only |

---

## 7. Principle violations (DELIBERATE mode review)

| Principle | Status | Notes |
|---|---|---|
| Single-variable invariant (data only changes) | **HOLD** | Plan correctly freezes the adapter recipe at run9 values. Decoding-at-both-policies preserves greedy isolation. |
| Brownfield discipline (reuse existing modules) | **VIOLATED (implicit)** | Q3 detection plan requires a `train/distill.py` patch that contradicts Principle 4. Either explicit patch or drop the diagnostic. (Flag F2.) |
| v2.1 ADR §4 no-spend until ralplan'd | **HOLD** | This ralplan IS the signoff. Plan correctly defers Phase 5 (GPU spend) behind Phase 1-4 (zero spend). |
| pytest -m 'not live' ≥ 288 before commit | **HOLD** | AC-13 enforces. Plan §5 Phase 8 includes the check before `git commit`. |
| Contamination preserved by construction + audit gate | **PARTIALLY VIOLATED** | Logic is sound; audit snippet has wrong schema. (Flag F3 — easy fix.) |
| Single A-style closure commit | **HOLD** | AC-14 enforces. |

---

## 8. Architect verdict

**ITERATE**

The plan is structurally well-formed (RALPLAN-DR summary, ADR, pre-mortem, expanded test plan, AC-1..AC-15 all testable) and the predicate is correct (C8 PARTIAL → C9 enabled per ADR §3). However, three load-bearing mechanical claims fail verification:

1. **F1/F6**: the §4 Q1 upsample math is wrong by ~2×, and at the empirical |S|=1066 the named "rebalance multi-track to parity" mechanism delivers only 27.9% post-upsample share, not the claimed ~45%. The hypothesis is not delivered by the proposed mechanism.
2. **F2**: the val-loss memorization detector (Q3) requires a trainer patch that the plan does not spec and that contradicts the plan's own Principle 4. This is the largest single-iteration cost.
3. **F3/F4/F5**: audit-snippet schema bug, decoding-flag-forwarding miscall, and n=20 verdict-vs-LCB ambiguity — all medium severity, all fixable in <30 minutes.

**Iteration directive to Planner**: address F1/F6 by switching to multi-track-only primary (Edit-1) OR re-derive 4×/factor math against empirical |S|; address F2 by Edit-2b (drop val-loss diagnostic, lean on R1' output-diversity check) unless Critic prefers Edit-2a (explicit trainer patch); fold Edits 3/4/5 in. Re-submit for Architect re-review before Critic.

**Estimated iteration effort**: ~1 hour for plan rewrite; no code touched.

**Predicate for re-approval**: empirical |S| reconciled, val-loss path decided, audit snippet schema corrected, Phase 6 command spec-promoted, n=20 verdict semantics resolved.

---

## References (file:line)

- `/home/seung/mmhoa/claude_text2traj/.omc/plans/c9-diversity-sft-plan.md` — full plan, 571 lines
- `/home/seung/mmhoa/claude_text2traj/.omc/plans/open-questions.md:44-53` — C9 open questions appendix
- `/home/seung/mmhoa/claude_text2traj/train/distill.py:18-330` — full trainer; no train/val split mechanism (F2)
- `/home/seung/mmhoa/claude_text2traj/train/distill.py:264-271` — `--target-modules` flag (Q1 verification)
- `/home/seung/mmhoa/claude_text2traj/train/data.py:107` — only "split" reference (prompt/completion masking, NOT train/val)
- `/home/seung/mmhoa/claude_text2traj/eval/run_phase6.py:120-123` — decoding flags from C8 patch (Q4 verification)
- `/home/seung/mmhoa/claude_text2traj/eval/run_phase6.py:148` — fixture is top-level list (F3 verification)
- `/home/seung/mmhoa/claude_text2traj/eval/run_r1prime_run9.sh:21` — TAG arg accepted (Q4 verification)
- `/home/seung/mmhoa/claude_text2traj/eval/run_r1prime_run9.sh:34-41` — does NOT forward decoding flags (F4)
- `/home/seung/mmhoa/claude_text2traj/eval/train_data_v6.jsonl` — 1250 records (plan claim verified)
- `/home/seung/mmhoa/claude_text2traj/eval/dedup_train_data.py:1` — v2 Phase 4 §1 surgery script (composability claim partially verified — exists but is a filter script, not a generic upsampler dependency)
- `/home/seung/mmhoa/claude_text2traj/docs/v2.1_c8_decoding_sweep_closure.md:45,81-83` — C8 winning policy claim verified
- `/home/seung/mmhoa/claude_text2traj/docs/v2_mode_collapse_diagnostic.md:23-27,47-50` — diversity axes definitions (4 attractors + single-kf)
- `/home/seung/mmhoa/claude_text2traj/docs/v2.1_capacity_track_adr.md:111` — ADR §3 row C9 spec (note: spec says "multi-track + dist/gain-varying," 3 axes; plan adds el_std as 4th)
- `/home/seung/mmhoa/claude_text2traj/train/run11_launch.sh:25-99` — launcher template for run12_launch.sh (plan §5 Phase 4 source)
