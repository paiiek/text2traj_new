# C8 — Critic Consensus Review (RALPLAN, iteration 1)

**Reviewer**: Critic (oh-my-claudecode:critic)
**Plan under review**: `.omc/plans/c8-decoding-sweep-plan.md` (321 lines)
**Architect review**: `.omc/plans/c8-architect-review.md` (296 lines)
**Mode**: SHORT consensus (non-deliberate). Critic operated in THOROUGH mode; did not escalate to ADVERSARIAL.
**Date**: 2026-05-11
**Verdict (top)**: **APPROVE — conditional on 6 REQUIRED edits applied verbatim. No re-review needed if applied as specified.**

---

## 0. Pre-commitment predictions vs actuals

| # | Prediction | Outcome |
|---|---|---|
| 1 | Grid coverage gaps (rep_penalty=1.0 baseline parity missing) | NOT FOUND — Plan §5 Q4 explicitly turns T=0.0/R=1.0 cells into the parity check. |
| 2 | Wilson LCB asymmetry (n=20 base, multi_track LCB missing) | **CONFIRMED** — Architect Edit-1. Critic concurs. |
| 3 | "Touch eval, not weights" vs `local.py` patch tension | **CONFIRMED** — Architect §2.1 and Edit-6. Critic concurs with direct-patch+ack stance. |
| 4 | Per-cell timeout undersizes load | **CONFIRMED** — Architect Edit-2. Critic concurs with Option α (450s). |
| 5 | Parity-smoke missing seed/RNG state requirement | **PARTIAL** — greedy is deterministic so seed is moot for parity smoke, BUT sampled cells (T>0) have no seed pin. Surfaces in reproducibility. Critic-A1 below. |

---

## 1. Cross-check results (verifying Architect's empirical claims)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | `LocalBackend.__init__` lacks `repetition_penalty` | **PASS** | `local.py:509–525`; signature has only `do_sample, temperature, top_p` (lines 515–517). |
| 2 | `eval/run_phase6.py:114–164` exposes T/P/do_sample but NOT repetition_penalty | **PASS** | Lines 119–122 (CLI flags) and 157–164 (`LocalBackend(...)` instantiation). No `--repetition-penalty` flag. |
| 3 | `.omc/state/` is gitignored | **PASS** | `.gitignore` line: `.omc/state/`. |
| 4 | `eval/run_r1prime_run9.sh` reuses `eval/run_phase6.py` (parity smoke meaningful) | **PASS** | Lines 34–41 invoke `eval/run_phase6.py` with identical flags. |
| 5 | T=0.0 cells correctly handled as `do_sample=False` | **PASS** | Plan §7 Step 2 + `local.py:611` gates T/P injection on `self._do_sample`. P=0.9 vs P=0.95 at T=0.0 produce byte-identical outputs. |
| 6 | "48-file scale-up" framing | **REFINE** | `0afe0fa` (run11): 6 files. `934f7a2` (run10): 8 files. ~6–8× over precedent, not 48×. Still material. |

**Additional Critic cross-checks**:

| # | Claim | Verdict |
|---|---|---|
| 7 | `eval/results_phase6_run9_r1exp.json` tracked in git (precedent) | **PASS** |
| 8 | `.gitignore` does NOT block `eval/results_c8/` | **PASS** |
| 9 | Prior in-repo "sweep" precedent: `eval/results_phase6_run6_sweep_greedy_n1536.json` is ONE aggregate file (not per-config) | **PASS** — relevant to Critic-A2 |
| 10 | `generate_sources` is actual call path (not `_generate_text` direct) | **PASS** — `run_phase6.py:186` → `local.py:619` → `_generate_text` at 630/649 |

---

## 2. Principle-consistency audit

| # | Principle | Verdict |
|---|---|---|
| P1 | Falsify before fund | UPHELD; antithesis ack (Edit-8) sharpens. |
| P2 | Touch eval, not weights | UPHELD WITH NUANCE — `local.py` patch is additive; Edit-6 disclosure required. |
| P3 | Reuse the existing evaluator | UPHELD — Option A subprocess fan-out preserves audit-confirmed path. |
| P4 | One commit, full story | UPHELD — ~6–8× scale-up acceptable; commit body summarizes en bloc. |
| P5 | Noise-aware verdicts | UPHELD ONLY AFTER EDIT-1 (LCB asymmetry on multi_track_ratio). |

---

## 3. Critic additions (NEW findings)

### Critic-A1 (MAJOR, REQUIRED)
**Finding**: §4.1/§4.2 specify per-cell artifacts but do not specify a random seed pin for sampled cells (T > 0). `LocalBackend._generate_text` calls `self._model.generate(...)` without `torch.manual_seed` or `Generator=` kwarg. Two runs of `(T=0.7, P=0.95, R=1.0)` produce different outputs.

**Evidence**: `local.py:587–616` — no seed pin. `eval/run_phase6.py:157–164` — no seed argument.

**Fix (preferred)**: Document the limitation in closure doc §6 Reproducibility AND Plan §3.1 Must Have: *"Sampled cells (T > 0) use the default PyTorch RNG state per subprocess. Re-running will not byte-reproduce per-cell outputs for T > 0; verdict-level conclusions reproduce within Wilson LCB ±0.10. Greedy cells (T = 0) are deterministic."*

### Critic-A2 (MINOR, PREFERENCE)
**Finding**: §7 Step 5.3 commits 48 files. The 24 per-cell `.summary.md` files are largely redundant with the aggregate `eval/c8_summary.md`. Prior sweep precedent (`eval/results_phase6_run6_sweep_greedy_n1536.json`) is one file.

**Fix (Planner's choice)**: Either commit all 48 (audit-traceability) or gitignore the 24 per-cell `.summary.md` (commit 25 files).

### Critic-A3 (MAJOR, REQUIRED)
**Finding**: R3 mitigation says "the closure doc explicitly distinguishes 'JSON-parse FAIL' from 'scored-but-low FAIL' by surfacing the per-cell error count from `results[*].status == 'error'`." But §7 Step 3 aggregator behavior omits this column.

**Evidence**: `run_phase6.py:222` sets `rec["status"] = "error"` on error path.

**Fix**: Add `n_errors` column to §4.2 aggregate table and §7 Step 3 aggregator: *"Compute `n_errors = sum(1 for r in results if r.get('status') == 'error')` per cell."* Adds 2 LOC and one column.

### Critic-ADD-3 (RECOMMENDED, not blocking)
**Finding**: §5 Q5 PASS branch says "Adopt the winning decoding policy as the served default." At n=20 with Wilson LCB ±0.10, this is too strong — a `pass_rate=0.80` cell has LCB ~0.60.

**Fix (RECOMMENDED)**: Replace PASS branch with: *"Open follow-up ralplan: re-validate winning (T,P,R) at n=100 on R1' before adopting as served default. Open C11 ralplan for residual `t > 25` overshoots."*

---

## 4. Architect edit verdicts

| Edit | Critic verdict |
|---|---|
| Edit-1 (multi_track LCB) | **RATIFY REQUIRED** |
| Edit-2 (450s cap) | **RATIFY REQUIRED** — Option α (cap raise) over β (Hybrid C retreat) |
| Edit-3 (single-variable invariant lock) | **RATIFY REQUIRED** — add "greedy parity smoke → byte-exact and pass_rate-exact converge" note |
| Edit-4 (drop log from `git add`) | **RATIFY REQUIRED** |
| Edit-5 (routing tightening) | **RATIFY RECOMMENDED** |
| Edit-6 (touch-eval tension ack in §0 P2) | **RATIFY RECOMMENDED** |
| Edit-7 (mid-sweep GPU sentinel) | **DO NOT REQUIRE** — feature creep on 1d experiment |
| Edit-8 (antithesis ack in §0 P1) | **RATIFY RECOMMENDED** |

---

## 5. Realist check (impact if edits missing)

| Edit | Realistic worst case | Detection time |
|---|---|---|
| Edit-1 | Closure claims PASS on a cell whose multi_track LCB is below threshold; verdict integrity compromised. | Reader/audit time. |
| Edit-2 | T=1.0 cells silently timeout, `pass_rate=null`, verdict shifts. | Visible in aggregate. |
| Edit-3 | Closure narrative claims principle adherence the plan doesn't formally support. | Reader/audit time. |
| Edit-4 | `git add .omc/state/c8_sweep.log` fails silently; closure references uncommitted file. | Commit time. |
| Critic-A1 | Future audit fails byte-reproduce sampled cells; verdict-level conclusions still hold. | Re-run/audit time. |
| Critic-A3 | R3 cells absorbed into FAIL bucket; cannot distinguish parse-fail from low-score. | Aggregate review time. |

No CRITICAL findings; no recalibration needed.

---

## 6. Final verdict

**APPROVE — conditional on 6 REQUIRED edits applied verbatim:**

1. **Edit-1**: Add `multi_track_ratio_wilson_lcb_95` to §4.2 columns + update footer wording.
2. **Edit-2**: Raise per-cell hard cap 300s → 450s. Update §3.1, §7 Step 2 timeout, §6 R2.
3. **Edit-3**: Lock single-variable invariant in §3.1 with explicit language. Add: "the parity smoke uses greedy decoding, so byte-exact and pass_rate-exact converge."
4. **Edit-4**: Remove `.omc/state/c8_sweep.log` from Step 5.3 `git add` list; document its path in closure doc §6 Reproducibility.
5. **Critic-ADD-1**: Add RNG/seed limitation disclosure to closure doc §6 Reproducibility AND Plan §3.1 Must Have.
6. **Critic-ADD-2**: Add `n_errors` column to §4.2 aggregate + §7 Step 3 aggregator behavior.

**RECOMMENDED (not blocking)**: Edit-5, Edit-6, Edit-8, Critic-ADD-3.

**Why APPROVE not ITERATE**: 10/10 empirical claims verified; principles upheld (P2/P5 strengthened by Edits 3 and 1); Option A correctly chosen; risk register comprehensive; AC mechanically testable. Remaining 2 Critic additions are small enough to apply mechanically. **If Planner applies the 6 REQUIRED edits verbatim, the plan is ready for executor hand-off without a second Critic review.**

---

## 7. Ralplan summary row

| Gate | Verdict |
|---|---|
| Principle/Option Consistency | Pass (conditional on Edits 3 + 6) |
| Alternatives Depth | Pass |
| Risk/Verification Rigor | Pass (conditional on Edits 1 + 2 + Critic-ADD-2) |
| Deliberate Additions | N/A (SHORT mode) |
