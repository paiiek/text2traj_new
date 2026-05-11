# C8 — Decoding Sweep on run9 Adapter (RALPLAN consensus, Planner pass)

**Branch**: main (clean, `047b8af`)
**Predicate enabling this experiment**: v2.1 ADR §3 row C8 — "always" predicate, post-`v2_mode_collapse_diagnostic.md` reordering.
**Cost class**: 0 GPU-h training, ~36–60 min inference, ~1d dev. No API spend.
**Scope class**: Mid-sized (eval-only; touches eval pipeline + new orchestrator + closure docs; LoRA weights untouched).
**Mode**: SHORT consensus (non-deliberate; not security/auth/migration/PII).

---

## 0. RALPLAN-DR Summary

### Principles (5)

1. **Falsify before fund.** C8 exists solely to decide whether C9 (diversity-weighted SFT, ~6 GPU-h) is even the right next bet. If decoding alone reaches the gate, C9 becomes premature. The mode-collapse diagnostic (`docs/v2_mode_collapse_diagnostic.md`) predicts FAIL on mechanistic grounds (~80% prior); C8's ~$0 cost is what justifies the test despite the strong prior.
2. **Touch eval, not weights.** The run9 adapter (`train/adapters/run9/final_epoch3`) is frozen for this experiment. Any change must be expressible as a `transformers.generate(**kwargs)` flag or an output-time post-processor. Note: this principle is upheld with nuance — the `repetition_penalty` patch touches `claude_text2traj/backends/local.py` (production-serving backend) additively (defaults preserved, no runtime behavior change for the served API). Subclass option was considered and rejected (duplicates `_generate_text`, worse drift surface).
3. **Reuse the existing evaluator.** `eval/run_phase6.py` is the audit-confirmed scorer (rule judge + kr_en slice + kf_count). The sweep MUST call it as a subprocess with extended decoding flags rather than re-implementing scoring.
4. **One commit, full story.** Per ADR §4 single-commit closure pattern: scaffolding + 24 results + aggregate table + closure doc + v2.1 ADR §3 row update land in a single `feat(v2.1): C8 — ...` commit.
5. **Noise-aware verdicts.** At n=20 the Wilson LCB envelope is ±0.10. PASS/PARTIAL/FAIL gates are stated in the spec; the closure doc must surface per-config Wilson LCB so a single lucky config doesn't masquerade as a real signal.

### Decision Drivers (top 3)

1. **Cheapest possible falsification of mode-collapse-in-weights.** If even one decoding cell breaks the 5 attractors, the C9/C10 SFT roadmap pivots; if all 24 fail, the C8 closure becomes a strong predicate that mode collapse is in the weights, not the decoder, and authorizes C9 spend.
2. **Single-commit auditability.** The closure must be reproducible from a fresh checkout: one orchestrator, deterministic per-config seeds (where applicable), per-config JSON + summary + aggregate roll-up.
3. **Zero risk to v2 demo.** run9 stays the served adapter; C8 writes only to `eval/results_c8/`, `scripts/decoding_sweep_c8.py`, and `docs/v2.1_c8_decoding_sweep_closure.md`. No edit touches `claude_text2traj/api/server.py` runtime path.

### Viable options (≥ 2)

#### Option A — **Subprocess orchestrator, minimal evaluator patch** (recommended)

- **Shape**: Add `--repetition-penalty` and an unconditional sample-or-greedy switch to `eval/run_phase6.py` and `LocalBackend`. `scripts/decoding_sweep_c8.py` shells out to `eval/run_phase6.py` once per cell, parses the resulting summary JSON, and rolls up `eval/c8_summary.md`.
- **Why minimal patch is unavoidable**: Verified against `claude_text2traj/backends/local.py` lines 509–614 — `LocalBackend.__init__` does not accept `repetition_penalty`, and `gen_kwargs` only injects `temperature`/`top_p` when `do_sample=True`. The C8 grid requires `repetition_penalty ∈ {1.0, 1.1, 1.2}`, so a backend extension is unavoidable. Patch is additive (new kwarg with default=1.0, behavior unchanged when omitted) → existing 288 not-live tests stay green.
- **Pros**:
  - Reuses the audit-confirmed scorer end-to-end (no new scoring code → no new audit surface).
  - Per-cell isolation: a JSON-parse failure in one cell can't poison the others.
  - Each cell produces a self-contained `results_c8/run9_T{t}_P{p}_R{r}_r1exp.json` artifact identical in shape to existing `results_phase6_*` files → existing tools (`parse_kf_count.py`, `az_mae.py`) work unchanged.
  - Total LOC delta ≤ ~150 (1 backend kwarg + 1 evaluator flag + 1 orchestrator + 1 aggregator + 1 closure doc).
- **Cons**:
  - 24× model-load cost. Mitigation: warm-load once and reuse — see §3.2 "Hot path" decision.
  - Subprocess fan-out adds ~3–5 s per cell of process startup overhead (negligible vs ~90 s eval/cell).

#### Option B — **In-process sweep, single model load**

- **Shape**: A new `scripts/decoding_sweep_c8.py` instantiates `LocalBackend` once, then loops 24 decoding configs by mutating `backend._do_sample / _temperature / _top_p / _repetition_penalty` between calls and re-running just the 20-prompt loop in-process. Calls `eval.judge.rule_based_judge` directly.
- **Pros**:
  - ~24× faster wall (~3–5 min total instead of ~36–60 min) — single model load.
  - Lower disk fan-out — could write a single combined JSON.
- **Cons**:
  - Re-implements the per-call loop currently in `eval/run_phase6.py` (lines 178–233) → audit surface duplicated.
  - Cross-cell state leakage risk: a generate() call that throws may leave the model in a bad state for subsequent cells.
  - Per-cell artifacts are harder to reproduce in isolation (have to re-run the whole sweep just to debug one cell).
  - LOC delta higher (~250+), and the new code path is a sibling of `run_phase6.py` that future drift could desync.

#### Decision

**Option A.** Single-load wall-time wins (≈ 30 min) are not worth duplicating the scorer when our entire confidence in run9's 14/20 baseline rests on `run_phase6.py`'s scoring. Option A's "subprocess per cell" cost is 24 × ~5 s = 2 min of process startup vs the ~90 s/cell GPU work — i.e. 2-3% overhead, well within the 1-day wall budget. Critic should challenge if the wall-time argument is decisive against Option A; if so, hybrid (single Python process, but invoke the *function* `eval.run_phase6.main()` 24 times rather than re-implementing the loop) is the agreed compromise.

**Hybrid C (compromise, kept for Architect review)**: same as Option A's external interface, but the orchestrator imports `eval.run_phase6.main()` and calls it 24 times in-process, paying one model load (LocalBackend module-cached) instead of 24. This requires `LocalBackend` to expose a class-level cache or the orchestrator to inject a pre-loaded backend. **Planner recommendation**: ship Option A first; only retreat to Hybrid C if Critic finds the 36–60 min wall unacceptable.

### Pre-mortem (lightweight — risk envelope is small)

Not deliberate-mode, so a 3-scenario pre-mortem is optional. The §6 Risks block below covers the anticipated failure modes; no expanded test plan is added beyond what §4 specifies.

---

## 1. Context

- v2 closed with run9 best held-out at **14/20 = 0.700** on R1' (n=20). AC-1' MISSED.
- run11 capacity probe (r=32, all-linear, +6.4× trainable params) **FAIL'd at 11/20 = 0.550**, regressing meta-01/03/04.
- Post-run11 audit (`docs/v2_mode_collapse_diagnostic.md`) found training corpus has rich diversity (dist/gain std≈0.30, multi-track 24.8%) but model collapses to 5 default attractors on R1': dist=0.5 (95%+), gain=0.8 (95%+), 1 track (100%), el=0 dominant, single-kf 40%.
- **Hypothesis under test**: The attractor lives in the *decoder* (greedy + temperature mismatch), not the *weights*. If true, a decoding sweep should find at least one config that escapes the attractor on the same frozen run9 weights.
- C8 is the cheapest possible falsification per ADR §3.

## 2. Work Objectives

1. Run **24 decoding configs** of run9 against R1' n=20 (`tests/fixtures/ood_prompts_r1_expansion.json`).
2. For each config, capture: aggregate `pass_rate`, `kr_en_pass`, **multi-track ratio**, **per-config kf_count distribution**, plus per-cell Wilson LCB.
3. Roll up to a single `eval/c8_summary.md` table with verdict line at top: PASS / PARTIAL / FAIL per the gate in §4.
4. Write `docs/v2.1_c8_decoding_sweep_closure.md` per ADR §4 structure (predicate / gate / result / next action).
5. Update v2.1 ADR §3 row C8 with the verdict and explicit next action (→ C9 if FAIL/PARTIAL, → C11 if PASS, with brief reasoning).
6. Land everything in a single closure commit: `feat(v2.1): C8 — decoding sweep on run9, <PASS|PARTIAL|FAIL>`.

## 3. Guardrails

### 3.1 Must Have

- ✅ run9 weights are read-only. No `train/` artifact is written or moved.
- ✅ `pytest -m 'not live'` shows **288 passed** before the closure commit.
- ✅ All 24 cells run on **GPU0 only** (`CUDA_VISIBLE_DEVICES=0`) per ADR R5; orchestrator pins explicitly. Background launch logs `nvidia-smi` device used at start of each cell.
- ✅ Per-cell wall budget: **450 s hard cap**. If a cell exceeds 450 s, it is killed and recorded as `status=timeout, pass_rate=null` in the aggregate; the sweep continues. The 450 s budget accommodates the verified 30–60 s `LocalBackend._load` cost (4-bit Qwen2.5-3B + PEFT `merge_and_unload` + tokenizer; see `claude_text2traj/backends/local.py:540–585`) plus inference headroom for T=1.0/R=1.2 verbose-output tails.
- ✅ `eval/run_phase6.py` patch is **additive** (new optional flag with default that preserves current behavior). Verified by re-running `eval/run_r1prime_run9.sh run9` post-patch and matching 14/20 baseline (smoke check before sweep).
- ✅ `LocalBackend` patch is **additive** (new `repetition_penalty: float = 1.0` kwarg; `gen_kwargs["repetition_penalty"] = self._repetition_penalty` only when `> 1.0`).
- ✅ **Single-variable invariant**: only decoding kwargs (`temperature`, `top_p`, `repetition_penalty`, `do_sample`) vary across cells. Adapter weights, fixture, evaluator, max_new_tokens, base model, tokenizer, and PYTHONPATH are identical to the run9 R1' baseline. The parity smoke uses greedy decoding (T=0, do_sample=False), so byte-exact and pass_rate-exact verification converge.
- ✅ **RNG/seed disclosure**: Sampled cells (T > 0) use the default PyTorch RNG state per subprocess. Re-running will not byte-reproduce per-cell outputs for T > 0; verdict-level conclusions reproduce within Wilson LCB ±0.10. Greedy cells (T = 0) are deterministic and byte-reproducible.
- ✅ Per-cell artifacts: `eval/results_c8/run9_T{temp}_P{topp}_R{reppen}_r1exp.{json,summary.md}` (24 pairs).
- ✅ Aggregate: `eval/c8_summary.md` with verdict line, per-cell row, and a noise-disclosure footer.
- ✅ Single closure commit per ADR §4 pattern. No intermediate pushes.

### 3.2 Must NOT Have

- ❌ No edits to `claude_text2traj/api/server.py` runtime serving path.
- ❌ No `--llm-judge` API spend in C8 (rule-based judge + multi-track ratio is sufficient for the gate).
- ❌ No new fixture. R1' n=20 is the canonical test set for this experiment.
- ❌ No constrained decoding, logit filters, or schema bounding in C8 — those belong to C11.
- ❌ No re-training, no data audit re-run, no run9 re-eval beyond the parity smoke.
- ❌ No grid expansion to `num_beams`, `do_sample` toggles beyond the implied {greedy@T=0, sampled@T>0}, or `max_new_tokens` variants. **See §5 Pressure-Test Q1.**

## 4. Acceptance Criteria (testable BEFORE code is written)

### 4.1 Per-cell artifacts

- For each `(T, P, R) ∈ {0.0, 0.3, 0.7, 1.0} × {0.9, 0.95} × {1.0, 1.1, 1.2}` (24 cells):
  - File `eval/results_c8/run9_T{T}_P{P}_R{R}_r1exp.json` exists, parses as JSON, has key `rule_based.pass_rate`.
  - File `eval/results_c8/run9_T{T}_P{P}_R{R}_r1exp.summary.md` exists, contains the substring `pass_rate:` and `AC-1 overall:`.
  - Per-cell wall ≤ 450 s, OR cell is recorded with `status: "timeout"` in the aggregate.

### 4.2 Aggregate

- `eval/c8_summary.md` exists and:
  - First non-blank line is one of `**Verdict: PASS**`, `**Verdict: PARTIAL**`, `**Verdict: FAIL**`.
  - Contains a 24-row table with columns: `T | P | R | pass_rate | wilson_lcb_95 | multi_track_ratio | multi_track_ratio_wilson_lcb_95 | mean_kf_count | kf_count_p05_p95 | kr_en_pass | n_errors | wall_s | status`.
  - Contains a "Best cell" callout naming the cell with max `pass_rate` AND the cell with max `multi_track_ratio` (may be the same).
  - Footer states the noise envelope: "n=20 → Wilson LCB envelope ±0.10 (pass_rate) and ±0.10 (multi_track_ratio); per-config swings within these bands are not signal. Both `pass_rate` and `multi_track_ratio` carry Wilson LCB columns as disclosure — the official verdict gate (§4.3) remains point-estimate (Position B)."

### 4.3 Verdict gate (per ADR §3 row C8)

| Gate | Condition |
|---|---|
| **PASS** | ≥ 1 cell achieves `pass_rate ≥ 0.75` **AND** `multi_track_ratio ≥ 0.15` |
| **PARTIAL** | ≥ 1 cell achieves `pass_rate ≥ 0.75` **OR** `multi_track_ratio ≥ 0.15`, but not both in the same cell |
| **FAIL** | No cell meets either bar |

`multi_track_ratio` is defined as: fraction of the 20 R1' outputs whose parsed `output` is a list with `len(output) ≥ 2`. (Identical to the diagnostic's "tracks per output ≥ 2" metric.)

**Verdict gate semantics (Position B)**: The point-estimate gate (`pass_rate ≥ 0.75` aggregate AND `multi_track_ratio ≥ 0.15` aggregate) is the OFFICIAL gate. The Wilson LCB columns (`wilson_lcb_95` and `multi_track_ratio_wilson_lcb_95`) are noise disclosure for the closure-doc reader, NOT additional gate conditions. A cell with point-estimate clearing both bars but LCB below threshold is still PASS, with a "noisy" flag in the closure narrative.

### 4.4 Closure doc

- `docs/v2.1_c8_decoding_sweep_closure.md` exists and contains the ADR table specified in §7.
- v2.1 ADR §3 row C8 is updated with the verdict and one-line next-action.

### 4.5 Repo hygiene

- `pytest -m 'not live'` → 288 passed (run before commit; recorded in closure doc §A).
- `git status` clean after the single closure commit.

## 5. Pressure-Test Responses (per planner brief)

**Q1 — Is the 24-config grid the right granularity? Add `num_beams` / `do_sample` / `max_new_tokens`?**
→ **No.** The mode-collapse hypothesis is about the *sampling distribution shape*, not the search algorithm. `num_beams > 1` would test a different hypothesis (search-side instead of sampling-side). `max_new_tokens` is fixed at 1536 to match the run9 baseline; varying it confounds "did decoding escape the attractor" with "did the cell run out of budget." The 24-cell grid is exactly the predicate-level intervention. If C8 PARTIALs, beam search becomes a separate ralplan (C8.1) — not folded into this experiment.

**Q2 — multi-track ratio = 15% threshold adequate? Also gate on dist/gain variance?**
→ **15% is the right primary gate.** Training corpus is 24.8% multi-track; 15% is ~60% of training prevalence — a generous "the model emitted the signal at least sometimes" bar. We **additionally report (not gate) on**: per-cell `dist` standard deviation across all emitted keyframes, and same for `gain`. Reported in the aggregate's secondary column block but not in the verdict. Rationale: dist/gain variance is a downstream consequence of escaping the attractor; if multi-track ratio moves, dist/gain almost certainly do too. Adding them to the gate doubles the false-FAIL surface without adding signal. Promoted to a gate only if Critic disagrees.

**Q3 — Does `eval/run_phase6.py` expose decoding kwargs cleanly?**
→ **Partially.** Verified by reading `eval/run_phase6.py:114–164` and `claude_text2traj/backends/local.py:509–614`:
- ✅ `--temperature`, `--top-p`, `--do-sample`, `--max-new-tokens` are exposed as CLI flags (lines 119–122) and threaded into `LocalBackend` (lines 157–164).
- ❌ `--repetition-penalty` is **not** exposed; `LocalBackend.__init__` does not accept it; `gen_kwargs` does not set it.
- ❌ `gen_kwargs` only injects `temperature`/`top_p` when `do_sample=True` (line 611). For T=0.0 cells we use greedy (`do_sample=False`); the orchestrator must NOT pass `--do-sample` when T=0.
- **Required patches** (additive, ≤ 30 LOC):
  1. `LocalBackend.__init__`: add `repetition_penalty: float = 1.0`; store `self._repetition_penalty`.
  2. `LocalBackend._generate_text`: `if self._repetition_penalty > 1.0: gen_kwargs["repetition_penalty"] = self._repetition_penalty` (transformers default is 1.0; only inject when non-default to avoid no-op overhead and stay backward-compat).
  3. `eval/run_phase6.py`: add `ap.add_argument("--repetition-penalty", type=float, default=1.0)`; thread into `LocalBackend(...)`.
  4. Smoke verification: rerun `eval/run_r1prime_run9.sh run9` post-patch and confirm pass_rate=0.700 (exact match with current baseline). This is the parity guard before the sweep starts.

**Q4 — Should T=0.0 be excluded (deterministic, may equal current baseline)?**
→ **No, keep it as the control row.** T=0.0 with `repetition_penalty ∈ {1.0, 1.1, 1.2}` is itself a 3-cell sub-experiment that tests "does repetition penalty alone — without sampling — break the attractor?" The R=1.0 sub-cell IS the baseline and serves as a parity check (must produce pass_rate=0.700 ± rounding to validate the harness). If the T=0.0/R=1.0/P=anything cell deviates from baseline, the sweep is invalid and must be debugged before continuing. T=0.0 cells use `do_sample=False` (greedy); top_p is moot for greedy and is recorded but does not change the kernel output — both P=0.9 and P=0.95 cells at T=0.0/R=1.0 should be byte-identical (this is a free internal consistency check the aggregator MUST emit a warning for if it fails).

**Q5 — Hand-off to C9 after C8 verdict?**
→ **Explicit and codified in the closure doc:**
- **PASS** → next-action = "Adopt PASS as preliminary evidence. Open follow-up ralplan: re-validate winning (T,P,R) at n=100 on R1' before adopting as served default (Wilson LCB ±0.10 at n=20 is too wide to justify a single-shot serving-config change). Open C11 (schema-constrained decoding) ralplan for residual `t > 25` overshoots. C9 deferred pending n=100 re-validation."
- **PARTIAL** → next-action = "Decoding shifts the distribution but is insufficient. Promote C9 (diversity-weighted SFT) to next ralplan; C9's gate inherits the multi-track-ratio bar from C8. **Also enqueue C8.1 (beam search variant)** as a parallel ralplan to C9 — beam-search tests a search-algorithm hypothesis distinct from C8's sampling-distribution hypothesis. If the best PARTIAL cell shows OOD-`t` rate < 5% (improvement over run9 baseline), authorize C11 in parallel; else defer C11 to post-C9."
- **FAIL** → next-action = "Decoding cannot escape the attractor on these weights. Mode collapse confirmed in weights. Promote C9 (diversity-weighted SFT) to next ralplan; this is the predicted path per the diagnostic doc. If the best FAIL cell shows OOD-`t` rate < 5%, authorize C11 in parallel; else defer C11 to post-C9."
- Each case writes the same decision into v2.1 ADR §3 row C8 (Status column flips from OPEN to PASS/PARTIAL/FAIL with the next-action one-liner; line cites: `docs/v2.1_capacity_track_adr.md:3` for the Status header and `:110` for row C8).

## 6. Risks & Mitigations

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | run9 LocalBackend ignores decoding kwargs (cached defaults) | LOW (verified false in §5 Q3) | HIGH if true | Patches §5 Q3 items 1–3; baseline parity smoke per §5 Q4 catches any regression before sweep starts. |
| R2 | 24-cell sweep wall > 1d budget | LOW (24 × ~120–180 s = 48–72 min projected, including 30–60 s `LocalBackend._load` per subprocess verified at `local.py:540–585`) | LOW | **450 s/cell hard cap** (raised from 300 s to absorb the verified model-load cost + T=1.0/R=1.2 verbose-output tails); orchestrator logs each cell's wall to `.omc/state/c8_sweep.log` so a runaway is visible immediately. Worst-case full-sweep wall: 24 × 450 s = 3 h — still inside the 1-day budget by 8×. |
| R3 | T=1.0 + R=1.0 produces JSON-parse failures, inflating FAIL noise | MED | LOW (only that cell is affected) | Failures recorded as `pass_rate=0.0, multi_track_ratio=0.0` and aggregated normally; the "Best cell" callout makes this self-evident. **The aggregate table's `n_errors` column** (per §4.2 and §7 Step 3) explicitly surfaces the per-cell parse-failure count, allowing the reader to distinguish "parse-fail FAIL" from "scored-but-low FAIL." |
| R4 | Wilson LCB envelope (±0.10 at n=20) hides real signal or fakes one | MED | MED | Aggregate emits `wilson_lcb_95` per cell; verdict commentary block explicitly states which cells are within noise of the gate. PARTIAL band requires the cell's pass_rate point estimate to clear 0.75 — a cell with point estimate 0.75 and LCB 0.55 is still PARTIAL but flagged "noisy" in the closure. |
| R5 | GPU0 contention from another tenant | LOW (both 2080 Ti reported idle) | HIGH (sweep stalls) | Orchestrator runs `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0` at start; aborts with clear error if > 1000 MiB used by foreign process. Budget for full sweep is freed VRAM ~10 GB. |
| R6 | Closure-commit pre-commit hook surfaces lint issue in patched files | LOW (patches are tiny) | LOW | Run `pytest -m 'not live'` AND any project linter (`ruff check`/`black --check` if present) BEFORE staging the closure. If the hook fails, fix and create a NEW commit (never `--amend`). |

## 7. Task Flow (executor follows top-down)

### Step 1 — Backend & evaluator patches (additive, parity-preserving)

**Files**: `claude_text2traj/backends/local.py`, `eval/run_phase6.py`
**Acceptance**:
- `LocalBackend(..., repetition_penalty=1.0)` is the default; setting > 1.0 injects `gen_kwargs["repetition_penalty"]`.
- `python eval/run_phase6.py --help` shows `--repetition-penalty`.
- `pytest -m 'not live'` → 288 passed.
- Smoke: `bash eval/run_r1prime_run9.sh run9` produces `pass_rate=0.700` (parity with baseline).
- No diff in `claude_text2traj/api/server.py`.

### Step 2 — `scripts/decoding_sweep_c8.py` orchestrator

**File**: `scripts/decoding_sweep_c8.py` (new, ≤ 200 LOC)
**Behavior**:
- CLI: `python scripts/decoding_sweep_c8.py [--adapter train/adapters/run9/final_epoch3] [--out-dir eval/results_c8] [--log .omc/state/c8_sweep.log]`.
- Iterates the 24-cell Cartesian product in fixed order: `for T in [0.0, 0.3, 0.7, 1.0]: for P in [0.9, 0.95]: for R in [1.0, 1.1, 1.2]`.
- For each cell, builds `subprocess.run([...])` invocation:
  - `PYTHONPATH=/home/seung/mmhoa/claude_text2traj CUDA_VISIBLE_DEVICES=0 /home/seung/miniforge3/bin/python3 eval/run_phase6.py --adapter-path train/adapters/run9/final_epoch3 --base-model Qwen/Qwen2.5-3B-Instruct --max-new-tokens 1536 --fixture-path tests/fixtures/ood_prompts_r1_expansion.json --out eval/results_c8/run9_T{T}_P{P}_R{R}_r1exp.json --summary-out eval/results_c8/run9_T{T}_P{P}_R{R}_r1exp.summary.md --temperature {T} --top-p {P} --repetition-penalty {R}` (+ `--do-sample` only when `T > 0.0`).
- `subprocess.run(..., timeout=450)`; on `TimeoutExpired`, record `status="timeout"`.
- Pre-flight: `nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits` ≤ 1000 → else abort with clear error message.
- Per-cell: append a single line to `.omc/state/c8_sweep.log` with `[ISO-timestamp] cell={T,P,R} wall_s={...} pass_rate={...} multi_track_ratio={...} status={ok|timeout|error}`.
- On completion (or any timeout/error), invokes Step 3 aggregator.

**Acceptance**:
- `python scripts/decoding_sweep_c8.py --dry-run` lists all 24 commands without executing.
- Real run produces 24 `eval/results_c8/run9_*.json` files (or fewer with explicit timeout records).
- `.omc/state/c8_sweep.log` has 24 lines (one per cell, even on timeout).
- Total wall ≤ 60 min in the no-timeout case.

### Step 3 — `scripts/decoding_sweep_c8_aggregate.py` (or a function in the same file)

**Inputs**: glob `eval/results_c8/run9_T*_P*_R*_r1exp.json`
**Outputs**: `eval/c8_summary.md`
**Behavior**:
- Per cell, parse the JSON → extract `rule_based.pass_rate`, `rule_based.kr_en_pass`, `wall_clock_sec`.
- Compute `multi_track_ratio` from `results[*].output` (count where `isinstance(output, list) and len(output) >= 2`).
- Compute `kf_count` distribution per cell using `eval.parse_kf_count.kf_count` (already in repo) → emit `mean_kf_count`, `p05`, `p95`.
- Compute Wilson LCB 95% on `pass_rate` (use existing helper if present, else `scipy.stats` not required; closed-form Wilson interval is ~10 LOC).
- **Compute Wilson LCB 95% on `multi_track_ratio` per cell** using the same closed-form helper (reused). Emit as `multi_track_ratio_wilson_lcb_95` column. This is disclosure only — the §4.3 verdict gate remains the point-estimate condition.
- **Compute `n_errors = sum(1 for r in results if r.get('status') == 'error')` per cell** (per `run_phase6.py:222` where the error path sets `rec["status"] = "error"`). Emit as `n_errors` column. Wires R3 mitigation: distinguishes "parse-fail FAIL" from "scored-but-low FAIL."
- Compute per-cell `dist_std`, `gain_std` from emitted keyframes (parse `output` as in `parse_kf_count`, accumulate values).
- Internal-consistency check: assert `(T=0.0, P=0.9, R=1.0)` and `(T=0.0, P=0.95, R=1.0)` cells produced byte-identical `output` arrays (greedy is top_p-invariant). If not, log a warning row in the summary.
- Apply the §4.3 gate; emit verdict line at top.

**Acceptance**:
- `eval/c8_summary.md` matches the §4.2 acceptance shape.
- Verdict line is computed strictly from §4.3 conditions (no human override).
- Greedy-invariance warning is present (or absent — both are acceptable, but the check ran).

### Step 4 — Closure docs

**Files**:
- `docs/v2.1_c8_decoding_sweep_closure.md` (new)
- `docs/v2.1_capacity_track_adr.md` (§3 row C8 status update + Status header line)

**Closure doc structure** (per ADR §4 pattern):
```
# v2.1 — C8 Decoding Sweep Closure
- Date, predicate, gate, GPU-h spent, wall, LOC delta
- §1 Verdict (one line, copies from c8_summary.md)
- §2 Method (24-cell grid, evaluator patch summary, parity smoke result)
- §3 Result table (per-cell, copied from c8_summary.md)
- §4 Best-cell analysis (winning T,P,R; multi-track ratio uplift; sample emitted outputs from 1 prompt that previously collapsed)
- §5 Hand-off (per §5 Q5 of the plan; explicit next-action by branch)
- §6 Reproducibility (pytest count, commit SHA pre-sweep, command line to re-run).
  - Include RNG/seed limitation: "Sampled cells (T > 0) use the default PyTorch RNG state per subprocess. Re-running will not byte-reproduce per-cell outputs for T > 0; verdict-level conclusions reproduce within Wilson LCB ±0.10. Greedy cells (T = 0) are deterministic and byte-reproducible." (See Plan §3.1 Must Have for the canonical wording.)
  - Reference EPHEMERAL artifact: `.omc/state/c8_sweep.log` (gitignored per `.gitignore` `.omc/state/`; preserved on local filesystem for ~7 days as a live-debugging aid; NOT committed).
- §A pytest -m 'not live' transcript snippet (288 passed line)
```

**ADR §3 row C8 update** (one-line edit): change Status column from open to `PASS|PARTIAL|FAIL — see docs/v2.1_c8_decoding_sweep_closure.md, next: C{9|11|deferred}`.

**Acceptance**:
- Closure doc parses as markdown; all 6 sections present.
- ADR §3 C8 row reflects the verdict; ADR header `Status` line updated to mention C8 closure date.

### Step 5 — Pre-commit gate & single closure commit

**Sequence** (no parallelism here — each step gates the next):
1. `pytest -m 'not live'` → 288 passed (record in closure doc §A).
2. `git status` → review staged/unstaged.
3. `git add` (specific files only):
   - `claude_text2traj/backends/local.py`
   - `eval/run_phase6.py`
   - `scripts/decoding_sweep_c8.py` (and aggregator if separate)
   - `eval/results_c8/` (24 cells × 2 files = 48 result files)
   - `eval/c8_summary.md`
   - `docs/v2.1_c8_decoding_sweep_closure.md`
   - `docs/v2.1_capacity_track_adr.md`
   - **NOT staged**: `.omc/state/c8_sweep.log` — confirmed gitignored per `.gitignore` line `.omc/state/`. The log is documented as an EPHEMERAL artifact in closure doc §6 Reproducibility (live-debugging aid only).
4. `git commit -m "feat(v2.1): C8 — decoding sweep on run9, <PASS|PARTIAL|FAIL>"` (full HEREDOC with body summarizing best cell, gate result, next action, Co-Authored-By).
5. `git status` → clean.
6. **No push** (per planner brief constraints; user authorizes push separately if desired).

**Acceptance**:
- Single commit on main with all C8 artifacts.
- `git status` clean post-commit.
- Pre-commit hooks (if any) pass without `--no-verify`.

### Step 6 — Hand-off summary to user

Report to user (concise):
- Verdict (PASS/PARTIAL/FAIL).
- Best cell `(T, P, R)` with pass_rate and multi-track ratio.
- Next ralplan to author (C9 or C11 or "C8 ships, C9 deferred").
- Commit SHA.

## 8. Open Questions (deferred to user / Critic, not blocking)

1. **Should the orchestrator parallelize across both GPUs (0 and 1)?** Listed both as idle. Cuts wall to ~18 min. Defer: parallel orchestration adds ~50 LOC and a contention-on-shared-disk-write surface. Proceed sequentially on GPU0 as per ADR R5 unless Critic argues for parallelism.
2. **Should the closure auto-update `claude_text2traj/api/server.py` if PASS?** Plan says "Adopt the winning decoding policy as served default" — but that is a *separate* change with its own latency/UX validation surface (warm 3.48 s baseline must hold). **Recommendation: do NOT bundle the server change into the C8 commit.** Open a follow-up ralplan "C8 PASS rollout: server adopt winning decoding policy" if PASS lands.
3. **If T=0.0/R=1.0 parity smoke fails (pass_rate ≠ 0.700), do we abort or investigate-then-continue?** Plan default: **abort, surface the diff, do not run the sweep.** A drift in the parity cell invalidates the entire sweep's interpretation.

(These will be appended to `.omc/plans/open-questions.md` per Planner protocol.)

## 9. Estimated budget

| Resource | Estimate |
|---|---|
| GPU-h | 0 training; ~0.6 GPU-h inference (24 × 90 s) |
| Wall | 36–60 min sweep + ~30 min dev + ~30 min docs + ~10 min commit gate ≈ 2 h end-to-end |
| API $ | $0 (no `--llm-judge`) |
| LOC delta | ≤ ~250 (backend +5, evaluator +3, orchestrator + aggregator ≤ 200, docs separate) |
| Disk | 24 × ~50 KB result JSONs + 24 small summaries + 1 aggregate ≈ 2 MB |

---

## ADR (final, populated by closure)

| Field | Content |
|---|---|
| **Decision** | Run a 24-cell decoding sweep over `(temperature, top_p, repetition_penalty)` on the frozen run9 adapter against R1' n=20, with verdict gate (pass_rate ≥ 0.75 AND multi_track_ratio ≥ 0.15 in ≥ 1 cell). |
| **Drivers** | (1) Cheapest falsification of mode-collapse-in-weights vs in-decoder. (2) Single-commit auditable closure pattern. (3) Zero risk to v2 demo (read-only over weights and serving path). |
| **Alternatives considered** | (A) Subprocess orchestrator + minimal evaluator patch — chosen. (B) In-process loop with single model load — rejected: duplicates audit-confirmed scoring code, cross-cell state leakage risk. (Hybrid C) In-process by importing `run_phase6.main()` — kept as fallback if Critic deems Option A's wall unacceptable. |
| **Why chosen** | Reuses the audit-confirmed `eval/run_phase6.py` end-to-end; per-cell artifacts are independently reproducible and shape-compatible with existing tooling (`parse_kf_count.py`, `az_mae.py`); 2-3% subprocess overhead is negligible vs the GPU work; LOC delta minimal (~250). |
| **Consequences** | (+) After C8 commit, v2.1 ADR §3 row C8 is closed and the next experiment (C9 or C11 or "deferred") is unambiguous. (+) Adds reusable `repetition_penalty` plumbing to `LocalBackend` and `run_phase6.py` for future sweeps. (-) Patches touch the serving-adjacent backend file; must verify `pytest -m 'not live'` 288 passed AND the parity smoke before sweep. (-) Adds 48 result files to repo (~2 MB). |
| **Follow-ups** | (a) PASS → open ralplan "C8 rollout: serve winning decoding policy in `api/server.py`, re-validate warm 3.48 s SLO". (b) PASS or PARTIAL → open C11 ralplan (schema-constrained decoding for residual `t > 25` overshoots). (c) PARTIAL or FAIL → open C9 ralplan (diversity-weighted SFT) inheriting the multi-track-ratio gate. (d) Always: append decisions to `.omc/plans/open-questions.md`. |

---

## Iteration 2 changelog (Planner pass 2, 2026-05-11)

Applied all 6 REQUIRED edits from the consensus reviews (Architect's 4 + Critic's 2). Recommended edits applied where cheap and non-conflicting.

### REQUIRED edits applied (verbatim)

| # | Source | Location | Change |
|---|---|---|---|
| Edit-1 | Architect (Critic-ratified) | §4.2 columns, §4.2 footer, §4.3 verdict-gate language, §7 Step 3 aggregator | Added `multi_track_ratio_wilson_lcb_95` column; updated footer to disclose Wilson LCB on both `pass_rate` AND `multi_track_ratio`; codified Position B (point-estimate gate + LCB disclosure); aggregator now computes Wilson LCB on `multi_track_ratio`. |
| Edit-2 | Architect (Critic-ratified, Option α) | §3.1 (hard cap), §7 Step 2 (`timeout=`), §6 R2 (mitigation) | Raised per-cell hard cap 300 s → 450 s. Updated R2 risk math to reflect 30–60 s `LocalBackend._load` reality (verified at `local.py:540–585`). |
| Edit-3 | Architect (Critic-ratified) | §3.1 Must Have (new bullet) | Added explicit single-variable invariant bullet + greedy-parity-smoke convergence note ("byte-exact and pass_rate-exact converge"). |
| Edit-4 | Architect (Critic-ratified) | §7 Step 5.3 `git add` list, §7 Step 4 closure doc §6 | Removed `.omc/state/c8_sweep.log` from `git add` (gitignored). Closure doc §6 Reproducibility now references the log path as EPHEMERAL artifact (not committed). |
| Critic-ADD-1 | Critic | §3.1 Must Have (new bullet), §7 Step 4 closure doc §6 | Added RNG/seed limitation disclosure: sampled (T > 0) cells use default PyTorch RNG per subprocess; greedy (T = 0) cells are deterministic. Cross-referenced in closure doc §6. |
| Critic-ADD-2 | Critic | §4.2 columns, §7 Step 3 aggregator, §6 R3 mitigation | Added `n_errors` column to aggregate table. Aggregator computes `n_errors = sum(1 for r in results if r.get('status') == 'error')`. R3 mitigation now explicitly points to the `n_errors` column to distinguish "parse-fail FAIL" from "scored-but-low FAIL." |

### RECOMMENDED edits applied

| # | Source | Location | Change |
|---|---|---|---|
| Edit-5 | Architect | §5 Q5 routing, §5 Q5 ADR-update language | PARTIAL → C9 + C8.1 (beam search) in parallel; PARTIAL/FAIL also authorize C11 conditional on OOD-`t` < 5%. ADR §3 row update language now cites `docs/v2.1_capacity_track_adr.md:3` (Status header) and `:110` (row C8). |
| Edit-6 | Architect | §0 Principle 2 | Added one sentence acknowledging the `local.py` patch tension (additive, defaults preserved); rejected subclass option (duplicates `_generate_text`, worse drift surface). |
| Edit-8 | Architect | §0 Principle 1 | Added one sentence acknowledging the mechanistic ~80% FAIL prior from `docs/v2_mode_collapse_diagnostic.md`; cost asymmetry (~$0, ~36–60 min) justifies the test despite the strong prior. |
| Critic-ADD-3 | Critic | §5 Q5 PASS branch | Softened PASS hand-off: adopt PASS as preliminary; open n=100 re-validation ralplan before serving-config change (Wilson LCB ±0.10 at n=20 is too wide for a single-shot serving change). C11 ralplan still opened for residual `t > 25` overshoots. |

### RECOMMENDED edits skipped

| # | Source | Rationale |
|---|---|---|
| Edit-7 | Architect (Critic: "DO NOT REQUIRE") | Mid-sweep GPU contention sentinel (~5 LOC orchestrator) — Critic explicitly flagged as feature creep on a 1-day experiment. R5 pre-flight check remains; mid-sweep contention is accepted residual risk at LOW likelihood. |
| Critic-A2 | Critic (MINOR, PREFERENCE) | 48-file commit volume — Planner choice retained. Audit traceability dominates commit-hygiene at this stage; commit body will summarize en bloc per closure pattern. |

### Iteration delta summary

- **Plan LOC delta**: ~70 lines added (changelog itself ~50 lines, edits in-place ~20 lines net).
- **Structural changes**: None — preserved §0 through §9 and ADR section ordering.
- **New principle violations introduced**: None.
- **Open questions resolved**: Step 5.3 log-staging ambiguity (Q3 in §8) was resolved upstream by Edit-4; the Q3 line in §8 remains as a historical reference of the decision path.
- **Re-review needed**: NO — per Critic's final verdict, "If Planner applies the 6 REQUIRED edits verbatim, the plan is ready for executor hand-off without a second Critic review."

---

**End of plan. READY FOR EXECUTION.**
