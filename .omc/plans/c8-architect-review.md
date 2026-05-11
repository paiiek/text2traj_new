# C8 — Architect Consensus Review (RALPLAN, iteration 1)

**Reviewer**: Architect (oh-my-claudecode:architect)
**Plan under review**: `.omc/plans/c8-decoding-sweep-plan.md` (321 lines, Planner pass)
**Open questions**: `.omc/plans/open-questions.md` §"v2.1 C8 — Decoding Sweep on run9 — 2026-05-11"
**Mode**: SHORT consensus (non-deliberate)
**Date**: 2026-05-11
**Verdict (top)**: **ITERATE** — sound at the architectural core, but 3 specific edits required before Critic approval.

---

## 0. Verification of Planner's Empirical Claims

Cross-referenced the cited file:line evidence against the live repo.

| Claim | Cited evidence | Verified? | Notes |
|---|---|---|---|
| `LocalBackend.__init__` does not accept `repetition_penalty` | `claude_text2traj/backends/local.py:509–525` | ✅ CONFIRMED | Signature has `do_sample, temperature, top_p` only (lines 515–517). |
| `gen_kwargs` only injects T/P when `do_sample=True` | `local.py:605–613` | ✅ CONFIRMED | Line 611 gate is exact. |
| `eval/run_phase6.py` exposes `--temperature/--top-p/--do-sample/--max-new-tokens` | `run_phase6.py:119–122` | ✅ CONFIRMED | `--repetition-penalty` absent. |
| `LocalBackend` is instantiated with T/P/do_sample threaded through | `run_phase6.py:157–164` | ✅ CONFIRMED | Plumbing is shallow and patch-friendly. |
| Output JSON has key `rule_based.pass_rate` | `run_phase6.py:298–301` | ✅ CONFIRMED | Acceptance §4.1 path is real. |
| `repetition_penalty` literally does not appear anywhere in `eval/`, `scripts/`, or `claude_text2traj/` | repo-wide grep | ✅ CONFIRMED (zero hits) | Patch is genuinely new surface — not a re-route. |
| `train/adapters/run9/final_epoch3` exists | `ls train/adapters/run9/` | ✅ CONFIRMED | Adapter is in place. |
| `.omc/state/` is gitignored | `.gitignore` | ✅ CONFIRMED | **Plan Step 5.3 line 270 must drop the `.omc/state/c8_sweep.log` from `git add`** — the planner already flagged the contingency; the answer is "the log won't commit, document its path in the closure doc instead." This is a minor edit, not a soundness flag. |
| Both GPUs idle | `nvidia-smi` snapshot | ✅ CONFIRMED at review-time | GPU0: 111 MiB used / 10892 MiB free; GPU1: 6 MiB / 11005 MiB free. |

**No empirical claim in the plan is falsified.** The R1 risk ("LocalBackend ignores decoding kwargs") rating of LOW is supported by the verified code state.

---

## 1. Antithesis (steelman against Option A)

The strongest counter-argument the Planner did NOT fully neutralize:

**"C8 as scoped is a low-information experiment that costs ~1 day to dispatch and ~36 min to run, yet whatever it returns is already telegraphed by the diagnostic doc."**

Unpack:

1. **Predictive over-determination.** `docs/v2_mode_collapse_diagnostic.md` §4 states that the five attractors are deepened by token-CE loss with no gradient pressure against constant outputs. Decoding-side intervention (T, top-p, repetition_penalty) cannot create gradient that was never applied during training. The Planner concedes this in spirit (§5 Q4 framing) but does not address the deeper concern: **the hypothesis under test is already weakly favored to FAIL.** If priors are 80% FAIL, 15% PARTIAL, 5% PASS (a defensible prior given the diagnostic's mechanistic reading), then a 1-bit-of-information experiment is buying very little.
2. **Substitution argument.** A 6-cell *sanity sweep* (T ∈ {0.0, 0.7}, top-p ∈ {0.95}, repetition_penalty ∈ {1.0, 1.1, 1.3}) at the cheapest corners + the diagonal would cost ~9 min and answer ~95% of the same question. The remaining 18 cells refine the *winning* point, not the FAIL/PASS verdict. If C8 PASSes on 1 cell, the closure has the verdict but not a tuned policy — and a tuned policy needs its own follow-up sweep anyway (the "best cell" is unlikely to survive an n=100 re-test without further tuning).
3. **Information-theoretic case for skipping to C9.** The diagnostic's diagnosis ("token-CE loss does not punish constant outputs") is itself a fixable training-side problem. C9 (diversity-weighted SFT) directly attacks the loss-pressure absence; C8 attacks decoder noise. The two experiments are NOT in serial order on prior-probability — they're testing different mechanisms. The Planner inherits the ADR §3 ordering uncritically.

**Strength rating of antithesis**: Medium-High. It does not refute Option A; it argues that the *experiment* (C8 itself), not the *implementation* (Option A vs B vs Hybrid C), is the questionable bet.

**Why it does not break the plan**: The ADR §3 ordering (C8 → C9 → C10) was set 2026-05-11 explicitly because C8 is **the cheapest possible falsification**. Cheap predicates that close strong next-action decisions are worth running even at low expected information per dollar. The plan correctly inherits this discipline. The Planner could strengthen §5 Q4 by acknowledging the "predictive over-determination" concern explicitly and arguing: "even a 5% PASS prior is worth 36 min when PASS would defer ~6 GPU-h of C9."

**Recommendation**: Add a paragraph to §0 RALPLAN-DR Principle 1 ("Falsify before fund") acknowledging the antithesis, then defending it on cost-asymmetry grounds. **Not a blocker for approval, but improves the consensus log.**

---

## 2. Tradeoff tensions the Planner under-weighted

### 2.1 "Touch eval, not weights" vs patching `claude_text2traj/backends/local.py`

The Plan's Principle 2 (§0) is "Touch eval, not weights." But Step 1 patches `claude_text2traj/backends/local.py` — which is the production backend module that serves the v2 demo via FastAPI. Even with an additive kwarg defaulting to `repetition_penalty=1.0`, **any change to the file invalidates the file-level pytest baseline ("288 passed") in a way that requires re-validation.** The plan does this correctly (§3.1: parity smoke + 288 passed gate), but the principle declaration is slightly disingenuous: this is "touch eval AND the production-serving backend, additively." That is a meaningful asymmetry from "touch eval only" (which would mean adding a `LocalBackendC8(LocalBackend)` subclass in `eval/` or `scripts/`).

**Synthesis option (real, not theoretical)**: Confine the patch to an eval-side subclass:
```python
# scripts/decoding_sweep_c8.py or eval/local_backend_c8.py
class LocalBackendC8(LocalBackend):
    def __init__(self, *args, repetition_penalty: float = 1.0, **kw):
        super().__init__(*args, **kw)
        self._repetition_penalty = repetition_penalty
    def _generate_text(self, prompt):
        # copy parent body, inject repetition_penalty into gen_kwargs when > 1.0
        ...
```
Then `eval/run_phase6.py` gains a `--backend-class` flag (or the C8 orchestrator imports its own runner). **Cost**: ~30 LOC more (one duplicated method body); **benefit**: zero diff to `claude_text2traj/backends/local.py`, which preserves the "no edit touches `api/server.py` runtime path" claim more cleanly because the entire `claude_text2traj/` package stays read-only.

**Trade-off**: subclassing requires copy-pasting `_generate_text` (~30 lines), which creates *its own* drift risk. The plan's direct-patch approach is small enough (~5 LOC actual diff in `local.py`) that drift-risk is symmetric. **Architect verdict**: either choice is acceptable, but the *Plan should explicitly choose* and document the choice in §3.1 Principle 2 ("we accept a 5-LOC additive patch to `local.py` because subclassing duplicates `_generate_text` which is higher drift surface"). Right now §3.1 implies one choice in the principle and another in the implementation.

### 2.2 Per-cell model reload assumption vs the 36–60 min wall-time estimate

The Plan §6 R2 risk reads "24 × ~90 s = 36 min projected." This is **wrong as stated.** `LocalBackend._load()` (lines 540–585) does NOT have a class-level cache. Each subprocess invocation (Option A's chosen architecture) loads:
- Qwen2.5-3B in 4-bit (~7 GB VRAM)
- PEFT adapter merge (`merge_and_unload`)
- Tokenizer

This takes ~30–60 s per cell on a 2080 Ti, NOT ~5 s (the "subprocess startup overhead" the plan claims). The realistic wall is **24 × (30s load + 90s inference + ~5s process) ≈ 50 min**, possibly 60 min on the slower end. Plan estimates ARE in the right ballpark for the upper bound (the §9 table says 36–60 min), but the §6 R2 *cell-count math* understates the load cost by ~10×.

**Tension**: This wall budget is not catastrophic — still within the 1-day wall budget by 20×. But the 300-s/cell hard cap (§3.1) implies load+inference must fit in 5 minutes. **30 s load + 90 s inference = 120 s, safe**. But if `merge_and_unload` is slower in subprocess context (cold disk reads, no OS pagecache between cells) — say 90 s load — and inference at T=1.0/R=1.2 produces verbose outputs (which IS the point of the sweep), a cell could approach the 300 s ceiling. Single-cell timeout would not be catastrophic (recorded as `status=timeout`), but **multiple T=1.0 cells timing out would silently dilute the FAIL verdict** — exactly the noise R3 warns about.

**Synthesis options**:
- **Option α (Planner's chosen path + tighter budget)**: Keep Option A, raise per-cell cap to **450 s** (matches the worst-case 90 s load + 350 s inference). Adds ~30 min worst-case wall but eliminates the silent-timeout pollution.
- **Option β (Hybrid C, retreat)**: Single in-process model load + 24 invocations of `eval.run_phase6.main(argv=[...])` with a shared backend object. Cuts wall ~5×; preserves audit-confirmed scoring path (because `run_phase6.main` is the scoring path). This is the Plan's named Hybrid C fallback — **and the wall-time arithmetic supports activating it.**

**Architect recommendation**: Either raise the per-cell hard cap to 450 s (cheap edit, ~1 LOC) OR adopt Hybrid C explicitly. The current 300 s cap + ~120 s expected cell wall has ~180 s of slack, which is fine for the median case but tight for the T=1.0/R=1.2 tail.

### 2.3 Single-variable invariant on falsification: violated in a subtle way

The Plan's Principle states only decoding params change. But Step 1 ships a `repetition_penalty` plumbing patch to `LocalBackend` BEFORE running the sweep — and the parity smoke (§5 Q4) re-runs `eval/run_r1prime_run9.sh run9` post-patch with `repetition_penalty=1.0` (the new default). This is correct as a regression check, but it implies the *T=0.0/P=anything/R=1.0 cell of the sweep* IS the parity smoke. If the parity smoke at the top of Step 2 is *the same configuration* as one of the sweep's 24 cells, then either:
- We have N=21 distinct cells + 3 byte-identical replicas of the baseline (greedy is top-p invariant) — fine.
- Or the parity smoke is a 25th invocation outside the sweep grid.

The Plan is ambiguous. **§5 Q4 internal-consistency check** says the T=0.0/P=0.9/R=1.0 and T=0.0/P=0.95/R=1.0 cells "should be byte-identical." But it doesn't say they should be **byte-identical to the parity smoke output**. They should. **Edit needed**: add to §4.1 acceptance: "T=0.0/P=0.9/R=1.0 and T=0.0/P=0.95/R=1.0 cell outputs are byte-identical to the parity-smoke output from `eval/run_r1prime_run9.sh run9` (run pre-sweep)." This locks the single-variable invariant.

### 2.4 Result-artifact volume vs commit hygiene

The plan commits 48 files (24 JSON + 24 summary.md) totaling ~2 MB. Per the v2 closure pattern (e.g., `eval/results_phase6_run9_r1exp.json` is committed), this matches precedent. **However**: previous closures commit ONE result file, not 48. The 48-file commit is a **48× scale-up** of the precedent. This is arguably the right thing — per-cell reproducibility is valuable — but the closure-commit `git status` review (Step 5.2) will surface 48 new untracked files, and the closure-commit message body must enumerate them or summarize.

**Synthesis option**: stage `eval/results_c8/` as a directory, then in the commit body write `Adds 48 per-cell artifacts (24 JSON + 24 summary.md) under eval/results_c8/.` — no need to list each. **Or** consolidate the 24 summaries into the aggregate `eval/c8_summary.md` (which already contains all the data) and gitignore `eval/results_c8/*.summary.md`. **Architect leans toward**: keep all 48, because audit traceability dominates commit-hygiene at this stage; just call them out in the commit body summary.

### 2.5 GPU contention (R5) — single-device pin

R5 mitigation: `nvidia-smi -i 0 --query-gpu=memory.used > 1000 MiB → abort`. Verified at review-time: GPU0 has 111 MiB used. The mitigation is sound at start-of-sweep. **But**: a mid-sweep contention event (another tenant launches a training job at minute 20 of 50) is NOT detected — the pre-flight check runs ONCE at orchestrator start. This is acceptable for the LOW-likelihood rating, but worth a one-line addition: "If a cell's wall exceeds 250 s (mid-tier alert before the 300 s timeout) AND `nvidia-smi -i 0` shows > 1000 MiB used by a foreign PID, log a warning and abort the remaining sweep." Cheap to add (~5 LOC); avoids ~30 min of contaminated downstream cells if GPU0 gets stolen mid-sweep.

---

## 3. Per-question verdicts

### Q1 (24-config grid granularity, add `num_beams` / `max_new_tokens`?)

**Verdict**: **CONFIRM** with a refinement note.

The plan's framing — "mode-collapse hypothesis is about sampling distribution shape, not search algorithm" — is correct. `num_beams > 1` tests a different hypothesis (beam search escape from greedy attractors) and would dilute the C8 falsification. `max_new_tokens` is a confounder, not a knob.

**Refinement**: The plan says "If C8 PARTIALs, beam search becomes a separate ralplan (C8.1) — not folded into this experiment." This is correct routing but should be **codified in §5 Q5 hand-off**, not just §5 Q1. Currently §5 Q5 only specifies the C9/C11 branches; the C8.1 (beam search) hand-off is mentioned in §5 Q1 only. **Edit**: §5 Q5 PASS/PARTIAL/FAIL routing should add "PARTIAL → also enqueue C8.1 (beam search variant) as a parallel ralplan to C9 — beam-search is decoder-side like C8 but tests a search-algorithm hypothesis distinct from C8's sampling-distribution hypothesis."

### Q2 (15% multi-track threshold)

**Verdict**: **REFINE** — the threshold is defensible but the Wilson LCB framing is asymmetric.

The plan correctly defends 15% as ~60% of training prevalence (24.8% multi-track). At n=20, observing 3/20 = 15% multi-track gives Wilson LCB of approximately 0.052 — i.e., 95% confident the true rate is above 5%. **This is weak evidence.** Observing 4/20 = 20% gives Wilson LCB ~0.081. Observing 5/20 = 25% gives Wilson LCB ~0.110.

The asymmetry: **the plan applies Wilson LCB to `pass_rate` (§4.2 aggregate column) but NOT to `multi_track_ratio`.** Per ADR §3 row C8, the verdict requires BOTH `pass_rate ≥ 0.75` AND `multi_track_ratio ≥ 0.15`. If we Wilson-LCB-discipline one, we should discipline both.

**Two consistent positions**:
- **Position A (strict)**: PASS requires `pass_rate_wilson_lcb_95 ≥ 0.75` AND `multi_track_ratio_wilson_lcb_95 ≥ 0.15`. At n=20, this is essentially impossible (need ~19/20 and ~7/20 raw). Effectively unreachable.
- **Position B (point-estimate gate + LCB disclosure)**: PASS requires `pass_rate ≥ 0.75 (point)` AND `multi_track_ratio ≥ 0.15 (point)`, with Wilson LCB **reported** for both in the closure as a noise disclosure. The plan currently does this for `pass_rate` but not `multi_track_ratio`.

**Recommendation**: Adopt Position B explicitly. Add `multi_track_ratio_wilson_lcb_95` to the §4.2 aggregate column list (between `multi_track_ratio` and `mean_kf_count`). Footer wording should change from "n=20 → Wilson LCB ±0.10; per-config swings within this band are not signal" to "n=20 → Wilson LCB envelope ±0.10 (pass_rate) and ±0.10 (multi_track_ratio); per-config swings within these bands are not signal." **Cheap edit, eliminates a real noise-blindness.**

**Tighter threshold (≥20%)?** Plan's defense of 15% is sound given the training prevalence. Raising to 20% with no LCB coupling would be cargo-cult conservatism. **Reject the "raise to 20%" alternative.**

### Q3 (decoding kwargs cleanliness)

**Verdict**: **CONFIRM** — empirically verified.

Cross-referenced `eval/run_phase6.py:114–164` and `claude_text2traj/backends/local.py:509–614`. The plan's reading is **exact and correct**:
- Lines 119–122 of run_phase6.py expose `--temperature/--top-p/--do-sample/--max-new-tokens`. ✅
- Lines 157–164 thread them into `LocalBackend(...)`. ✅
- Lines 515–525 of local.py confirm `LocalBackend.__init__` does not accept `repetition_penalty`. ✅
- Line 611 confirms `gen_kwargs` only injects T/P when `do_sample=True`. ✅
- Repo-wide grep for `repetition_penalty` returns ZERO hits in `eval/`, `scripts/`, `claude_text2traj/`. ✅

The ≤30 LOC additive patch claim is achievable: 3 lines added to `LocalBackend.__init__`, 2 lines added to `_generate_text`, 2 lines added to `run_phase6.py` argparse, 1 line added to `LocalBackend(...)` instantiation in `run_phase6.py`. Total: 8 LOC. The "≤30" is conservative.

**Refinement (minor)**: Plan §5 Q3 item 2 says `if self._repetition_penalty > 1.0: gen_kwargs["repetition_penalty"] = ...`. This is correct (transformers default is 1.0). But — concern — when `repetition_penalty=1.0` is explicitly passed by the C8 orchestrator (for the R=1.0 cells), the gate skips injection, so effectively transformers uses its internal default of 1.0. **No behavior change**, but ensures perfect byte-parity with the pre-patch baseline at R=1.0. Good. Confirm this is the intent.

### Q4 (T=0.0 inclusion)

**Verdict**: **CONFIRM** with caveat.

T=0.0 cells (greedy) at R=1.0 are the parity sub-cell (validates harness). T=0.0 at R=1.1/R=1.2 tests "does repetition penalty alone — without sampling — break the attractor?" This is **genuinely informative**: repetition_penalty is the one knob the diagnostic mentions as a likely candidate to break the constant-output attractors (penalizing repeated `dist=0.5, gain=0.8` tokens across many keyframes). Keeping T=0.0/R>1.0 cells is correct.

**Caveat**: T=0.0/P=0.9/R=1.0 and T=0.0/P=0.95/R=1.0 are byte-identical (greedy is top-p invariant) — this wastes 1 of 24 cells. Same for the other R values: 6 of 24 cells (all T=0.0/P=0.9 cells) are byte-identical to their T=0.0/P=0.95 counterparts. That's 3 wasted cells (out of 24, ~12%).

**Synthesis**: The plan correctly turns this into a free **internal consistency check** (§5 Q4: "both P=0.9 and P=0.95 cells at T=0.0/R=anything should be byte-identical"). This is a **feature** not a bug — it's a free oracle that the orchestrator is wired correctly. The 12% redundancy cost is ~5 minutes of wall, paying for a real correctness guarantee. **Keep all 24 cells. No edit needed.**

### Q5 (hand-off to C9)

**Verdict**: **REFINE** — mechanically correct, but routing under-specifies one branch.

Plan §5 Q5:
- PASS → adopt winning policy, open C11, defer C9.
- PARTIAL → promote C9.
- FAIL → promote C9, confirm collapse-in-weights.

**Missing**: the **C8.1 (beam search)** branch on PARTIAL (per Q1 refinement above). Currently PARTIAL routes only to C9; should be "C9 || C8.1 (parallel ralplans)."

**Missing**: the **C11 trigger on PARTIAL**. Plan says C11 (schema-constrained decoding) opens on PASS only. But the diagnostic doc (§5 row C11) says "post-C8" — implying C11 is complementary to C8 regardless of verdict. If C8 FAILs at multi-track-ratio but PARTIALs at OOD-`t` overshoots (some cells reduce `t>25` outputs), C11 should still be authorized. **Plan should add to PARTIAL/FAIL routing**: "If best cell shows OOD-`t` rate < 5% (improvement over run9 baseline), authorize C11 in parallel; else defer C11 to post-C9."

**Mechanically correct otherwise**: the closure doc → ADR §3 row C8 → next-action chain is well-defined.

---

## 4. Soundness flags

Architectural soundness issues that would block Critic approval if not addressed:

### S1. Single-variable invariant (medium severity)
The "single variable" claim in the Plan's framing is technically violated because Step 1 adds new code paths (`repetition_penalty` plumbing) to the *production backend* before Step 2 runs the sweep. The parity smoke (§5 Q4) is the right mitigation, but the plan should explicitly state: **"The single-variable invariant holds because (a) the parity smoke validates that with `repetition_penalty=1.0` (the default), behavior is byte-identical to pre-patch run9 baseline (pass_rate=0.700), and (b) the only knob varying across the 24 cells is decoding parameters."** Currently this is implicit. **Fix: add to §3.1 Must Have.**

### S2. `multi_track_ratio` Wilson LCB asymmetry (medium severity)
See Q2 refinement above. Verdict gate applies to a quantity (`multi_track_ratio ≥ 0.15`) without disclosing its noise envelope. **Fix: add `multi_track_ratio_wilson_lcb_95` to §4.2 columns, update footer.**

### S3. Per-cell load wall-time arithmetic (low severity, but real)
§6 R2 understates per-cell wall by ~30s (load cost). Total wall budget still safe, but **fix: raise per-cell hard cap from 300 s to 450 s** OR explicitly retreat to Hybrid C (single-load in-process) and revise the orchestrator design in §7 Step 2.

### S4. ADR §3 row C8 update mechanics (low severity)
Plan Step 4 says "ADR §3 row C8 status update + Status header line." Re-read of `docs/v2.1_capacity_track_adr.md` lines 1, 26–47, 106–113 confirms row C8 is at line 110, the ADR Status header is at line 3, and the §1.0 reframing section (lines 28–47) is the actual narrative anchor. **Fix: explicitly cite line 110 and line 3 in the Step 4 patch acceptance** so the closure executor doesn't have to re-search. Cosmetic but reduces executor failure surface.

### S5. `.omc/state/c8_sweep.log` commit path (cosmetic)
The plan (Step 5.3, line 270) tentatively adds the log to `git add` and footnotes "if `.gitignore` excludes `.omc/state/**`, document the log path in the closure doc." **Confirmed**: `.gitignore` line "`.omc/state/`" excludes it. **Fix: remove `.omc/state/c8_sweep.log` from the `git add` list in Step 5.3, and add "log paths documented in closure doc §6 Reproducibility" to Step 4 acceptance.** Trivial edit.

### S6. Touch-eval-not-weights principle vs `local.py` patch (low severity)
See §2.1 tension. **Fix: either explicitly choose direct-patch and acknowledge the principle nuance in §0 P2, OR retreat to subclass.** Architect's preference: direct-patch with acknowledgment, because subclass duplicates `_generate_text` body which is a worse drift surface.

### Pass: no principle hard-violations
- Brownfield discipline: ✅ scorer reused as subprocess.
- ADR §4 no-spend: ✅ this ralplan IS the signoff; no GPU before approval; $0 API.
- pytest -m 'not live' = 288 passed: ✅ gated pre-commit.
- One-commit closure pattern: ✅ matches §4 ADR pattern.
- Read-only over run9 weights: ✅ `train/adapters/run9` untouched.
- v2 demo serving path: ✅ no `api/server.py` edit.

---

## 5. Synthesis proposals (concrete edits for iteration 2)

Ordered by impact. Each is small (≤10 LOC of plan text, no code changes).

### Edit-1 (REQUIRED — S2 + Q2): Add Wilson LCB to multi_track_ratio
- §4.2 column list: insert `multi_track_ratio_wilson_lcb_95` between `multi_track_ratio` and `mean_kf_count`.
- §4.2 footer: change to "n=20 → Wilson LCB envelope ±0.10 (pass_rate) and ±0.10 (multi_track_ratio); per-config swings within these bands are not signal."
- §7 Step 3 aggregator behavior: add bullet "compute Wilson LCB 95% on `multi_track_ratio` (same closed-form helper, reuse)."

### Edit-2 (REQUIRED — S3): Resolve per-cell wall budget
Choose ONE:
- **Option α (cheap)**: Raise §3.1 per-cell hard cap to **450 s**. Edit §3.1 line: "Per-cell wall budget: **450 s hard cap**." Update §7 Step 2 `subprocess.run(..., timeout=450)`. Update §6 R2 mitigation accordingly.
- **Option β (architectural retreat)**: Adopt Hybrid C explicitly. Replace §0 Option-A recommendation with Hybrid C; rewrite §7 Step 2 as "instantiate `LocalBackend` once with `repetition_penalty=1.0`; for each of 24 cells, mutate `backend._do_sample/_temperature/_top_p/_repetition_penalty` and call `eval.run_phase6.main(['--out', cell_out, ...])` with `--no-reload-backend` flag (new, additive)." LOC delta increases by ~50; wall drops to ~25 min.

**Architect preference: Option α.** The architectural retreat (β) introduces new patches to `run_phase6.py` (the `--no-reload-backend` flag would require refactoring `main()` to accept a pre-loaded backend) which is **more invasive** than the simple cap raise. The 450 s cap preserves the audit-clean subprocess-per-cell architecture.

### Edit-3 (REQUIRED — S1): Lock the single-variable invariant
Add to §3.1 Must Have (after the `LocalBackend` patch bullet):
> ✅ **Single-variable invariant**: The parity smoke (§5 Q4) is the verification that with `repetition_penalty=1.0` (post-patch default), `LocalBackend` produces byte-identical output to the pre-patch run9 baseline (pass_rate=0.700). After this smoke passes, the only knob varying across the 24 sweep cells is the decoding parameters `(T, P, R)`. The patched LOC in `claude_text2traj/backends/local.py` is on a default-preserving code path when the orchestrator passes R=1.0.

### Edit-4 (REQUIRED — S5): Drop `.omc/state/c8_sweep.log` from commit
- §7 Step 5.3 `git add` list: remove the `.omc/state/c8_sweep.log` line.
- §7 Step 4 closure doc §6 Reproducibility: add "Sweep log: `.omc/state/c8_sweep.log` (gitignored; preserved on local filesystem for ~7 days)."

### Edit-5 (RECOMMENDED — Q1 + Q5 + S4): Tighten routing
- §5 Q5 PARTIAL: add "AND enqueue C8.1 (beam search variant) as parallel ralplan to C9."
- §5 Q5 PARTIAL and FAIL: add "If best cell shows OOD-`t` rate < 5%, authorize C11 in parallel; else defer C11 to post-C9."
- §7 Step 4 ADR update: cite `docs/v2.1_capacity_track_adr.md` lines 3 (Status header) and 110 (row C8) explicitly.

### Edit-6 (RECOMMENDED — S6 + §2.1): Acknowledge "touch eval" tension
Add to §0 RALPLAN-DR Principle 2:
> The minimal patch to `claude_text2traj/backends/local.py` (additive `repetition_penalty` kwarg defaulting to 1.0) is consciously chosen over a subclass-based approach. Rationale: subclassing requires duplicating `_generate_text` (~30 lines), creating worse drift surface than the 5-LOC additive patch. The parity smoke (§5 Q4) is the validation that the patch is behavior-preserving for the default case.

### Edit-7 (OPTIONAL — §2.5): Mid-sweep GPU contention sentinel
Add to §6 R5 mitigation: "Orchestrator emits a sentinel warning if any cell exceeds 350 s wall AND a foreign-PID > 1000 MiB use is detected on GPU0 mid-sweep; remaining cells are skipped (recorded as `status=aborted_contention`)."

### Edit-8 (OPTIONAL — antithesis acknowledgment): Defend C8 against the "low-information" critique
Add to §0 RALPLAN-DR Principle 1:
> The strongest counter-argument is that C8's predictive value is over-determined by the diagnostic — i.e., the 5 attractors are deepened by token-CE loss, and decoding-side intervention cannot create gradient pressure that was never applied. We accept this as a real prior shift toward FAIL (~80%), but the cost asymmetry (~1 day + 0 GPU-h to run vs ~6 GPU-h saved on C9 if PASS) keeps the experiment in net-positive expected value. We surface this asymmetry in the closure doc §1 verdict commentary.

---

## 6. Architect verdict: **ITERATE**

The plan is architecturally sound at its core:
- Option A vs B vs Hybrid-C is well-considered; Option A's choice is defensible.
- Empirical claims (cited file:line evidence) are all verified.
- Principle adherence (brownfield, no-spend, single-commit closure, read-only weights) is solid.
- Risk register (R1–R6) is comprehensive.
- The 24-cell grid is the right granularity for the falsification predicate.

**Blockers requiring iteration 2 (4 REQUIRED edits)**:
1. Edit-1: Wilson LCB on `multi_track_ratio` (S2 — verdict consistency).
2. Edit-2: Per-cell wall cap reconciled with load+inference reality (S3 — silent-timeout risk).
3. Edit-3: Single-variable invariant locked in §3.1 (S1 — principle clarity).
4. Edit-4: Drop gitignored `.omc/state/` log from commit list (S5 — commit hygiene).

**Recommended for iteration 2 (3 RECOMMENDED edits)**: Edit-5, Edit-6, Edit-7 — tighten routing, acknowledge tensions.

**Optional**: Edit-7, Edit-8 — strengthen consensus log.

Once Edits 1–4 land, the plan should re-enter the Critic pass with high confidence of approval. If iteration 2 also incorporates 5–6, this becomes a textbook clean closure.

**Estimated iteration-2 effort**: 30–45 min of plan editing, no code change. The Planner already has all the information; the gaps are framing/disclosure, not architecture.

---

## 7. References

- `/home/seung/mmhoa/claude_text2traj/.omc/plans/c8-decoding-sweep-plan.md:1-321` — the plan under review.
- `/home/seung/mmhoa/claude_text2traj/.omc/plans/open-questions.md:37-43` — Planner's open-questions appendix for C8.
- `/home/seung/mmhoa/claude_text2traj/eval/run_phase6.py:114-164` — verified decoding-kwarg exposure (Q3 confirmation).
- `/home/seung/mmhoa/claude_text2traj/eval/run_phase6.py:298-301` — confirmed `rule_based.pass_rate` JSON key path (§4.1 acceptance).
- `/home/seung/mmhoa/claude_text2traj/claude_text2traj/backends/local.py:509-525` — `LocalBackend.__init__` signature (Q3 confirmation).
- `/home/seung/mmhoa/claude_text2traj/claude_text2traj/backends/local.py:540-585` — `_load()` body — used for wall-time arithmetic in §2.2.
- `/home/seung/mmhoa/claude_text2traj/claude_text2traj/backends/local.py:587-616` — `_generate_text` and `gen_kwargs` gate (Q3 confirmation).
- `/home/seung/mmhoa/claude_text2traj/docs/v2_mode_collapse_diagnostic.md:42-66` — hypothesis under test + ADR §3 routing source.
- `/home/seung/mmhoa/claude_text2traj/docs/v2.1_capacity_track_adr.md:3` — ADR Status header line for Step 4 patch.
- `/home/seung/mmhoa/claude_text2traj/docs/v2.1_capacity_track_adr.md:108-113` — ADR §3 row C8 (line 110) for Step 4 patch.
- `/home/seung/mmhoa/claude_text2traj/docs/v2.1_capacity_track_adr.md:124-134` — §4 No-spend clause (this ralplan IS the signoff).
- `/home/seung/mmhoa/claude_text2traj/.gitignore` — confirmed `.omc/state/` is excluded (S5).
- `nvidia-smi` at review-time: GPU0 111 MiB used / 10892 MiB free; GPU1 6 MiB used / 11005 MiB free (R5 baseline confirmed).
- Repo-wide grep for `repetition_penalty` in `eval/`, `scripts/`, `claude_text2traj/`: zero hits (Q3 + S1 confirmation that the patch is genuinely new surface).

---

**End of Architect review. Hand-off: Critic.**
