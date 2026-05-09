# Phase 4 §5 r11 Step 2 — run10 Closure Plan (RALPLAN-DR short mode) — **r3**

**Mode**: SHORT (default; not `--deliberate`)
**Plan reference**: `.omc/plans/claude-text2traj-v2-plan.md` r11 → §5 Option E' Step 2
**Closure doc**: `docs/v2_phase4_section5_step2_run10_closure.md` (drafted with TBDs in §1.2/§1.3/§2/§3/§3.1/§4)
**Predecessor closure**: `docs/v2_phase4_section5_step1_run9_closure.md`
**Adapter under test**: `train/adapters/run10/final_epoch3` (saved; train/loss=1.39234, final_global_step=585, W&B `paik402/claude-text2traj/runs/5emsim6e`)
**Date**: 2026-05-10

**r2 changelog (Architect punch list absorbed)**:
1. Added AC-Plan-8 (MISS-payload schema for §3.1 Step-3 starting hypothesis).
2. Added task 2.5 — `eval/parse_kf_count.py` helper (15-LOC; results JSON has no `kf_count` field, must be derived).
3. Pre-decided step-50 band-miss action: probe shows `step=50 loss=3.2254` is **observed off-band high**; closure §3.1 must record as fact + adjudicate run10↔run9 comparability (R3 rewritten).
4. Added task 1.5 — env-pin capture (`pip freeze | grep -iE 'transformers|peft|torch|accelerate|bitsandbytes' > eval/env_run10_r1exp.txt`); cited in §1.3.
5. Pre-clarified Wilson boundary: 14/20 → LCB ≈ 0.481 < 0.50; chose **(b) document row-1 requires k≥15 on n=20** (R4 rewritten).
6. Tightened R6: AC-Plan-4 verdict allowlist also forbids "data-side exhausted" string (too broad — only joint relaxation was tested in Step 2).
7. Replaced AC-Plan-2 whole-file grep with line-anchored, section-scoped TBD check + structured §3.1 schema requirement.

**r3 changelog (Critic punch list absorbed — 5 items + 3 P-test refinements)**:
1. **AC-Plan-3 baseline corrected**: actual `pytest --collect-only -m 'not live'` returns **279** (verified 2026-05-10), not 288. Threshold updated to `passed count ≥ 279` (no new tests added by closure; goal = no regression).
2. **AC-Plan-2 made runnable**: replaced prose section-filter with exact awk+grep pipeline (single command, yes/no verdict). See AC-Plan-2 body.
3. **Closure-doc cleanup tasks added** (Task §5 sub-bullets a/b/c/d): rewrite TL;DR (drop `confirming data-side levers exhausted`), add k≥15 footnote to §2 matrix, rewrite step-50 sentence as observed fact, align §4 verdict cell with AC-Plan-4 allowlist (drop `(joint)` parenthetical).
4. **R3 default stance pre-staked**: default = **"no, the band heuristic does NOT invalidate run10↔run9 comparability"** with one-sentence justification (v7 dataset-shift transient, not training divergence; final-epoch loss 1.39 within run9's endpoint band). Executor only flips to "yes" if final-epoch loss diverges.
5. **AC-Plan-5 commit token**: changed `(E')` → `(E1)` to match precedent `4ac5b00 feat(v2): phase4 §5 step 2 (E1)`.

P-test refinements (also in r3):
- **P5 cross-check**: AC-Plan-4 verifier additionally runs `grep -i 'data-side levers exhausted' docs/v2_phase4_section5_step2_run10_closure.md` — must return zero matches (TL;DR cleanup confirmation).
- **P7 (a) expansion**: AC-Plan-8 (a) now covers all **5 unrecovered** prompts (poet-04, poet-05, meta-05, meta-06, kren-01), with `kf_count` distinguishing the 3 single-kf-collapse (kf_count=1: meta-05/meta-06/kren-01) from 2 other-failure-mode (poet-04: distance numeric per run9 closure; poet-05: TBD failure mode). MISS-payload table must show kf_count for all 5 + (run10 vs run9 delta).
- **AC-Plan-7 ↔ AC-Plan-8 (b) overlap clarified**: AC-Plan-7 = structural trigger (open-questions append); AC-Plan-8 (b) = substantive measurement of kr_en aggregate. Complementary, not redundant — explicit one-line note added.

---

## A. Principles (5)

Adapted concretely from v2 plan; not generic restatements:

1. **Single-variable delta preserved**: run10 vs run9 differs only in training data (v7 vs v6). Therefore eval must reuse the *exact same* launcher (`eval/run_r1prime_run9.sh`), fixture (`tests/fixtures/ood_prompts_r1_expansion.json`), and decoding config (`--max-new-tokens 1536`, greedy). Do not author a new runner for "convenience" — that would re-introduce a confound.
2. **Brownfield discipline**: closure doc §1.2/§1.3/§2/§3/§3.1/§4 already exist with `TBD` tokens; in-place fill, no schema reshape. Do not add new sections, rename columns, or re-rank prior runs.
3. **Reproducible bookkeeping**: every result in §2/§3 traces back to a file path on disk (`eval/results_phase6_run10_r1exp.json`) and a W&B URL (`https://wandb.ai/paik402/claude-text2traj/runs/5emsim6e`). No hand-typed numbers without provenance. Env pin (`eval/env_run10_r1exp.txt`) accompanies the run10 row to close the apples-to-apples gap with run9 (May 6 → May 10 drift window).
4. **Offline-default eval**: the launcher pins `CUDA_VISIBLE_DEVICES=0`; no live API calls (`pytest -m 'not live'` is the gate, never `-m live`).
5. **AC-1 gate before demo, falsification is informative**: a NULL result on Step 2 is *not* a failure — it falsifies the joint policy `(--per-seed-cap 0) ∧ (¬kr_en carveout)` and routes to model-side work. The plan must not bias the writeup toward a PASS narrative; the decision matrix in closure §4.1 is the arbiter. On MISS, §3.1 must emit a structured Step-3 starting hypothesis (AC-Plan-8) so the next plan opens with concrete signal, not a blank slate.

---

## B. Decision Drivers (top 3)

- **D1 — Falsification framing**: Step 2 is explicitly a falsification experiment for H-Step2 ("data-side levers exhausted"). Both PASS and MISS are publishable; the plan optimizes for *clean evidence*, not for outcome.
- **D2 — Apples-to-apples comparability**: closure §2 already lists run6/run7-A/run7-D/run9 in the table — all evaluated via the same `run_r1prime_run9.sh` shape. Drift in launcher/fixture/decoding/env invalidates the row. Reuse the script as-is + capture env pin (task 1.5) to close the May 6 → May 10 environment-drift gap vs run9.
- **D3 — Step 3 routing forks sharply**: matrix outcomes route to either γ-vs-α ablation (light, attribution) or model-side track (LoRA rank/lr, or v3 backbone ADR — heavy, multi-day). Committing Step 3 work *before* reading the eval is wasteful in expectation.

---

## C. Viable Options (3) — immediate next action only

### Option A — Sequential closure (read → fill → test → commit), Step 3 deferred

1. Run `bash eval/run_r1prime_run9.sh run10` (foreground or backgrounded; ETA 15-20 min single-GPU).
2. Parse `eval/results_phase6_run10_r1exp.json` for per-prompt pass + derived `kf_count` (via `eval/parse_kf_count.py` helper) + aggregate pass_rate + Wilson LCB (exact, not normal-approx).
3. Fetch step-50 train/loss from `train/adapters/run10/launch.log` (grep `step=50`) — **already known to be 3.2254 (off-band high)**; record as observed fact + adjudicate comparability.
4. Fill closure doc §1.2 (steps=585, loss=1.39234, W&B id `5emsim6e`), §1.3 (results paths + env-pin path), §2 (run10 row), §3 (per-prompt + kf_count), §3.1 (failure-mode analysis; if MISS, also Step-3 starting hypothesis per AC-Plan-8), §4 (verdict per matrix + one-line next-action pointer).
5. Run `pytest -m 'not live'`; verify ≥288 passed.
6. Cleanup stale `.omc/state/run10.pid`.
7. Single commit: `feat(v2): phase4 §5 step 2 (E') — run10 closure, <verdict tag>`.
8. Step 3 routing as a *separate* plan/commit, post-handoff.

**Pros**: clean blast radius (one commit = one verdict); reviewer can diff exactly what Step 2 concluded; if eval surfaces an unexpected anomaly (e.g., parser regression) we stop before contaminating Step 3.
**Cons**: two commits instead of one; small wall-clock overhead from the handoff.

### Option B — Bundled (eval + closure + Step 3 launch in one session)

Same as A, but immediately after the verdict, kick off Step 3 (γ-α ablation OR model-side LoRA r=32 sweep) in the same commit/session.

**Pros**: lower wall-clock to next checkpoint; user sees momentum.
**Cons**: (a) Step 3 path depends on the verdict, so we'd be branching mid-session under time pressure — high error rate; (b) commit message becomes ambiguous ("step 2 closure + step 3 kickoff"); (c) if Step 3 surfaces a bug, rollback also reverts Step 2 closure. **Violates D3 (committing Step 3 before reading the eval is wasteful)**.

### Option C — Eval-only (run eval, dump results, hand back to user)

Run the eval, leave closure doc TBDs in place, exit.

**Pros**: minimal Planner/Executor blast radius; user retains full editorial control over the writeup.
**Cons**: (a) leaves the closure doc in a half-state for an indeterminate window — high risk of staleness; (b) discards the standing context for filling it correctly (kf_count parsing, Wilson exact, step-50 band); (c) violates the "no half-finished docs" working-style precedent set by run9 closure (`docs/v2_phase4_section5_step1_run9_closure.md` was filled in the same session as eval).

### Recommendation: **Option A**

- Invalidates B on D3 (don't pre-commit Step 3 routing).
- Invalidates C on the working-style precedent and on the productivity cost of re-loading context later.

---

## D. ADR

- **Decision**: Execute Option A — run R1' eval on run10, fill closure doc §1.2/§1.3/§2/§3/§3.1/§4 in-place, run regression tests, commit closure-only. Defer Step 3 routing to a follow-up plan.
- **Drivers**: D1 (falsification framing — null result is informative), D2 (apples-to-apples requires reusing the exact launcher + env pin), D3 (Step 3 path forks on the verdict; pre-committing wastes work in expectation).
- **Alternatives considered**:
  - Option B (bundle Step 3) — rejected on D3 + commit-blast-radius hygiene.
  - Option C (eval-only handoff) — rejected on staleness risk + lost working context.
- **Why chosen**: Option A is the minimum-blast-radius path that produces a fully-grounded verdict. It preserves the brownfield invariant (no schema reshape), the single-variable invariant (no new launcher), and the falsification framing (matrix arbitrates, not narrative).
- **Consequences**:
  - Closure committed as a single self-contained artifact; reviewer history is clean.
  - Step 3 work is gated on the verdict and triggered by a follow-up plan (γ-α ablation OR model-side track).
  - User keeps the option to interrupt between Step 2 close and Step 3 kickoff (e.g., to re-discuss in case of PASS-flagged outcome per matrix row 2).
  - On MISS verdict, §3.1 emits a structured Step-3 starting hypothesis (single-kf-collapse delta, kr_en aggregate isolation, one model-side knob with falsifiable next-experiment sketch) so the follow-up plan opens with signal not a blank slate.
  - Pre-resolved Architect concerns (matrix row-1 reachability on n=20, env-pin apples-to-apples, AC-Plan-2 grep brittleness) — see §F closing subsection.
- **Follow-ups**:
  - F1: Open follow-up plan `phase4-s5-step3-routing-plan.md` with branches keyed off the matrix verdict (γ-α vs model-side vs Option B re-entry).
  - F2: If Wilson LCB normal-approx vs exact disagrees on the PASS/FAIL boundary, log an open question and prefer the exact interval. (Mostly moot — see R4 rewrite: at n=20 the two methods agree to ~3 decimals; the live boundary issue is matrix row-1 threshold semantics, pre-resolved.)
  - F3: If step-50 loss anomaly (already known: 3.2254, off-band high) escalates to a §4 caveat, surface it in the next plan as a comparability-condition flag.

---

## E. Acceptance Criteria for *this* Step 2 closure work (testable)

- **AC-Plan-1**: `eval/results_phase6_run10_r1exp.json` and `eval/results_phase6_run10_r1exp.summary.md` exist on disk and the JSON is non-empty (n=20 entries). Additionally `eval/env_run10_r1exp.txt` exists and lists pinned versions for `transformers|peft|torch|accelerate|bitsandbytes`.
- **AC-Plan-2** (r3 — runnable single-command): verifier runs the exact pipeline:
  ```
  awk '/^### 1\.1|^## 5|^## 6/{skip=1;next} /^#/{skip=0} !skip' \
    docs/v2_phase4_section5_step2_run10_closure.md \
    | grep -nE '^[^#]*\bTBD\b'
  ```
  Required outcome: **zero matches**. (awk skips §1.1 / §5 / §6 historical sections; grep flags any remaining `TBD` in §1.2 / §1.3 / §2 / §3 / §3.1 / §4.) Additionally, structured §3.1 schema: each of the four diagnostic angles (single-kf collapse, multi-kf failure mode, kr_en isolation, step-50 band) must produce ≥1 sentence citing either a file path or a numeric delta.
- **AC-Plan-3** (r3 — baseline corrected): `pytest -m 'not live'` exits green; **passed count ≥ 279** (verified baseline 2026-05-10; closure adds no new tests, goal = no regression).
- **AC-Plan-4** (r3 — verdict allowlist tightened + TL;DR cross-check): Closure §4 records the matrix verdict using **exactly one** of: `AC-1' PASS, E1 supported` | `AC-1' PASS-flagged` | `AC-1' MISS, H-Step2 supported`. The string `data-side exhausted` is **forbidden** (too broad — Step 1 already showed `cap=4 + carveout` was insufficient; Step 2 only tests the *joint* relaxation `cap=0 ∧ ¬carveout`, so MISS verdict cannot generalize beyond that joint policy). One-line "Next action: …" pointer must name the Step 3 track (γ-α / model-side / ralplan re-discussion). **TL;DR cross-check** (P5 carry-over): `grep -i 'data-side levers exhausted' docs/v2_phase4_section5_step2_run10_closure.md` must return **zero matches** (closure-doc cleanup task 3a removes the phrase from TL;DR).
- **AC-Plan-5** (r3 — token corrected): Commit message follows the project pattern: `feat(v2): phase4 §5 step 2 (E1) — run10 closure, <verdict tag>` (mirrors most-recent same-Step precedent `4ac5b00 feat(v2): phase4 §5 step 2 (E1) — v7 prep checkpoint`; uses `(E1)` not `(E')`).
- **AC-Plan-6**: Stale `.omc/state/run10.pid` removed in the same commit (per closure doc §6).
- **AC-Plan-7** (r3 — scope clarified): Open questions (Wilson exact-vs-normal residuals, any unexpected regression in meta-01/meta-03, kr_en aggregate movement *as structural trigger*, step-50 off-band comparability stance) appended to `.omc/plans/open-questions.md` if the verdict is anything other than the matrix row-1 (clean PASS). **Note**: this is the *structural* trigger for kr_en (decision to file an open question); AC-Plan-8 (b) is the *substantive measurement* of kr_en aggregate movement inside the closure doc itself. The two are complementary — AC-Plan-7 ensures follow-up tracking; AC-Plan-8 (b) ensures the measurement appears in §3.1.
- **AC-Plan-8** (r3 — expanded to all 5 unrecovered prompts): If the §4 verdict is `AC-1' MISS, H-Step2 supported`, then §3.1 must include a "Step 3 starting hypothesis" subsection naming:
  (a) for **all 5 unrecovered prompts** (poet-04, poet-05, meta-05, meta-06, kren-01), report `kf_count` deltas between run9 and run10 in a small table. Distinguish the 3 single-kf-collapse cases (kf_count=1 in run9: meta-05, meta-06, kren-01) from the 2 other-failure-mode cases (poet-04: distance numeric error per run9 closure precedent; poet-05: TBD failure mode — diagnose in §3.1). Table columns: `prompt | run9 kf_count | run10 kf_count | run10 pass? | failure mode`;
  (b) whether the kr_en aggregate (n=4) moved (isolating the no-carveout effect from the per-seed-cap effect) — substantive measurement complementing AC-Plan-7's structural trigger;
  (c) one named model-side knob (e.g., LoRA rank ↑ to 32, lr schedule, or v3 backbone ADR re-entry) with a falsifiable next-experiment sketch (≤2 sentences, name the metric and threshold).
  Verifier: §3.1 contains a heading or bold span matching `Step 3 starting hypothesis`, with three sub-sections (a)/(b)/(c) each non-empty; (a) must be a table with 5 rows.

---

## F. Risks / pitfalls (so reviewers can sharpen)

- **R1 — W&B URL omission**: `https://wandb.ai/paik402/claude-text2traj/runs/5emsim6e` is easy to drop from §1.2; closure doc currently says `runs/<TBD>`. Plan must explicitly write the URL, not just the run id.
- **R2 — `kf_count` per-prompt parsing**: §3 has a `run10 kf_count` column heading that is easy to skip. The results JSON has **no native `kf_count` field** (probe-confirmed); must be derived from `results[i].output` via the new `eval/parse_kf_count.py` helper (task 2.5). Column is load-bearing for §3.1's diagnostic angles.
- **R3 (r3 — default stance pre-staked)**: probe shows `step=50 loss=3.2254`, **already off the [1.30, 2.50] heuristic band, high side**. Closure §3.1 must record this as **observed fact**, not as a contingent risk. **Pre-staked default stance (no)**: the band heuristic does **NOT** invalidate run10↔run9 comparability. One-sentence justification: *"v7 dataset adds +311 records vs v6 with shifted seed-cap distribution; early-step loss reflects dataset-shift transient, not training divergence — final-epoch loss 1.39 sits within run9's 1.63 endpoint band."* Verdict stands as-is by default.
  - **Executor flip condition (yes)**: only flip to "yes" if **final-epoch loss diverges** (e.g., final-epoch loss > run9 endpoint + 1σ band, or non-monotone descent visible in launch.log). On flip: add §4 caveat flagging the verdict as **condition-aware** (joint-policy falsification is conditional on a comparable training trajectory).
  - Default applies absent contradicting evidence; rationale + final-epoch comparison must appear in §3.1 either way.
- **R4 (rewritten) — Wilson boundary is a threshold-semantics issue, not a method drift**: at n=20 the Wilson exact and normal-approx intervals are essentially identical (≤0.005 LCB delta). The real issue is matrix row-1 reachability: pre-computed exact Wilson LCBs at n=20:
  - k=10/20 → LCB ≈ 0.299
  - k=11/20 → LCB ≈ 0.345
  - k=12/20 → LCB ≈ 0.391
  - k=13/20 → LCB ≈ 0.436
  - k=14/20 → LCB ≈ **0.481** ← run9 tie outcome; **below row-1's 0.50 threshold**
  - k=15/20 → LCB ≈ 0.528
  - k=16/20 → LCB ≈ 0.575
  Decision (chose option **(b)** from Architect ask #5): **document that matrix row-1 (`AC-1' PASS, E1 supported`) requires k ≥ 15 on n=20**. Threshold stays at 0.50 (consistent with v2 plan); 14/20 is now formally a row-2 (PASS-flagged) or row-3 (MISS) outcome depending on the matrix's secondary criteria. Closure §2 footnote and §4.1 matrix legend must reflect this k-floor explicitly.
- **R5 — Stale PID hygiene**: `.omc/state/run10.pid` (8 bytes, dated May 9 20:00, training PID dead) must be removed in the same commit per §6.
- **R6 (r3 — tightened + TL;DR cross-check)**: Step 2 verdict is about the *joint* policy `(--per-seed-cap 0) ∧ (¬kr_en carveout)`. A null result does NOT falsify either knob in isolation (closure §TL;DR explicit). The §4 verdict line must use the exact AC-Plan-4 allowlist string and **must not contain** the phrase `data-side exhausted` (Step 1 already showed `cap=4 + carveout` was insufficient; Step 2 only tests the joint relaxation `cap=0 ∧ ¬carveout`, not the broader data-side hypothesis space). **TL;DR cross-check (P5 reach)**: AC-Plan-4's grep for `data-side levers exhausted` is doc-wide, not just §4 — so the TL;DR rewrite (cleanup task 5a) is enforced by the same verifier line. The forbidden-phrase ban applies everywhere in the closure doc, not only §4.
- **R7 — Step 3 contamination**: do not start Step 3 work (γ-α ablation OR LoRA r=32) in this commit. Per Option A and D3.
- **R8 — Ambiguous matrix outcome**: with the R4 k-floor revision, the explicit ambiguous zone is `k ∈ {13, 14}` (LCB 0.436 / 0.481, both below 0.50) AND `k ∈ {3..9}` already a clear MISS. Closure §4.2 already names the {row-2 | exactly 2/7-style} ambiguity as an Option B (10a/10b split) re-entry trigger; the next-action pointer must say "ralplan re-discussion" / "Option B re-entry candidate", not auto-route to γ-α or model-side.
- **R9 — Apples-to-apples drift**: do not edit `eval/run_r1prime_run9.sh`, `eval/run_phase6.py`, or the fixture as a "small fix" mid-eval. Env-pin capture (task 1.5, `eval/env_run10_r1exp.txt`) closes the May 6 → May 10 environment-drift gap vs run9; if pinned versions diverge from run9's expected env, surface in §1.3 footnote, do not silently proceed.

### Pre-resolved Architect concerns (for Critic scan)

The following Architect concerns surfaced during the iterate pass are pre-absorbed in r2 — Critic should find them addressed:

- **Matrix row-1 reachability on n=20** → resolved in **R4 rewrite** + AC-Plan-4 allowlist. k ≥ 15 floor documented; 14/20 (run9 tie) explicitly placed in row-2/row-3 not row-1.
- **Apples-to-apples env pin (May 6 → May 10 drift)** → resolved by **task 1.5** + Principle 3 amendment + AC-Plan-1 expansion (`eval/env_run10_r1exp.txt` required artifact).
- **AC-Plan-2 grep brittleness** → resolved by **revision #7**: line-anchored `grep -nE '^[^#]*\bTBD\b'` with section-scope filter, plus structured §3.1 schema requirement (each of four diagnostic angles → ≥1 sentence with file path or numeric delta citation).
- **MISS-payload Step-3 hypothesis schema** → resolved by **AC-Plan-8** (5-line subsection, three sub-bullets a/b/c).
- **kf_count derivation gap (no native field)** → resolved by **task 2.5** + R2 rewrite (15-LOC helper `eval/parse_kf_count.py` cited in closure §3 footnote).
- **Step-50 off-band as observed fact** → resolved by **R3 rewrite** + closure §3.1 stance requirement (no/yes adjudication on comparability).
- **Verdict-string broadness ("data-side exhausted")** → resolved by **R6 tightening** + AC-Plan-4 forbidden-string clause.

### Pre-resolved Critic concerns (for next-pass scan)

The following Critic concerns surfaced during r2 → r3 are pre-absorbed in r3 — next reviewer should find them addressed:

- **AC-Plan-3 baseline (288 vs 279)** → resolved in **AC-Plan-3 r3 update**. Verified `pytest --collect-only -m 'not live'` returns 279; threshold updated to ≥279 (no new tests added by closure).
- **AC-Plan-2 runnability (prose vs command)** → resolved in **AC-Plan-2 r3 update**. Single awk+grep pipeline, zero-match required, no human judgment in section-filter.
- **Closure-doc cleanup tasks (a/b/c/d)** → resolved in **Task §5 sub-bullets 5a/5b/5c/5d**. Each addresses a specific line range in the closure doc with explicit replacement guidance.
- **R3 default stance pre-staking (Architect ask #3 follow-through)** → resolved in **R3 r3 rewrite**. Default = "no, comparability holds"; one-sentence justification in plan; executor-flip condition specified (final-epoch loss divergence).
- **Commit token (E') vs (E1) precedent** → resolved in **AC-Plan-5 r3 update**. Token chosen = `(E1)` per most-recent same-Step precedent `4ac5b00`.
- **P5 carry-over (TL;DR forbidden phrase)** → resolved in **AC-Plan-4 TL;DR cross-check** + R6 reach note + Task 5a explicit rewrite.
- **P7 (a) precision (3 vs 5 unrecovered)** → resolved in **AC-Plan-8 (a) r3 expansion**. Table covers all 5 unrecovered (poet-04, poet-05, meta-05, meta-06, kren-01) with kf_count + failure mode columns.
- **AC-Plan-7 ↔ AC-Plan-8 (b) overlap** → resolved in **AC-Plan-7 r3 scope clarification**. Explicit complementary-not-redundant note (AC-Plan-7 = structural trigger; AC-Plan-8 (b) = substantive measurement).

---

## Task flow (executor-actionable, renumbered for r2; §5 sub-tasks added in r3)

1. **Eval**: `bash eval/run_r1prime_run9.sh run10` (background with monitor; ETA 15-20 min). Verify both `.json` and `.summary.md` produced (AC-Plan-1).
2. **1.5 — Env pin capture**: `pip freeze | grep -iE 'transformers|peft|torch|accelerate|bitsandbytes' > eval/env_run10_r1exp.txt`. Cite path in closure §1.3. (NEW in r2; closes D2 drift gap with run9 May 6 baseline.)
3. **Parse + compute**: read JSON for per-prompt pass + derived `kf_count` (use task-2.5 helper); compute aggregate pass_rate, exact Wilson LCB, kr_en (n=4) sub-rate, 7-gate count.
4. **2.5 — kf_count helper** (NEW in r2): write `eval/parse_kf_count.py` (~15 LOC) — load `eval/results_phase6_run10_r1exp.json`, count keyframes per `results[i].output` (parse the trajectory schema, count keyframe entries), emit `{id: kf_count}` dict to stdout (JSON). Cite helper path in closure §3 footnote. Used by step 3 above.
5. **Fill closure doc** in-place (§1.2 / §1.3 / §2 / §3 / §3.1 / §4) with provenance citations; record matrix verdict per AC-Plan-4 allowlist + one-line next-action pointer; if MISS, include AC-Plan-8 Step-3 starting hypothesis subsection (table with all 5 unrecovered prompts).
   **5.a — TL;DR rewrite** (`docs/v2_phase4_section5_step2_run10_closure.md:9`): drop the phrase `confirming data-side levers exhausted`. Replace with verdict-aware wording, e.g., `confirming the joint policy (cap=0 ∧ ¬kren-carveout) does not unlock the held-out ceiling beyond run9`. (Enforced by AC-Plan-4 TL;DR cross-check / R6 reach.)
   **5.b — §2 matrix k≥15 footnote** (`:79-82`): add a footnote per R4 that matrix row-1 (`AC-1' PASS, E1 supported`) requires k ≥ 15 on n=20; clarify that k=14 (Wilson LCB ≈ 0.481) routes to row-2 (PASS-flagged) or row-3, **not** row-1.
   **5.c — Step-50 sentence rewrite** (`:71`): replace the "expected band" / contingent-language sentence with the observed fact: `step=50 loss=3.2254` (off-band high), plus the R3 default-stance one-sentence justification (v7 dataset-shift transient; final-epoch loss 1.39 within run9's endpoint band → comparability holds by default).
   **5.d — §4 verdict cell alignment** (`:79`): the matrix verdict cell currently reads `AC-1' PASS, **E1 (joint) supported**`. Align with AC-Plan-4 allowlist by **dropping the `(joint)` parenthetical** → `AC-1' PASS, E1 supported`. (Allowlist chosen as canonical; one-and-only-one source of truth.)
6. **Step-50 band adjudication**: grep `train/adapters/run10/launch.log` for `step=50` (already known: 3.2254); record value in §3.1 as observed fact + adjudicate comparability per R3 rewrite (no/yes stance).
7. **Regression**: `pytest -m 'not live'`; record pass count in closure §6.
8. **Commit + cleanup**: `rm .omc/state/run10.pid`; single commit per AC-Plan-5; append open questions to `.omc/plans/open-questions.md` if non-clean-PASS verdict.

---

## Handoff

- Architect: already returned ITERATE → **r2** absorbed all 7 architect punch-list items (see "Pre-resolved Architect concerns" subsection).
- Critic: returned ITERATE on r2 → **r3** absorbs all 5 punch-list items + 3 P-test refinements (see "Pre-resolved Critic concerns" subsection for scan-friendly mapping). Specifically: AC-Plan-3 baseline corrected to 279 (verified), AC-Plan-2 now a single runnable awk+grep pipeline, Task §5 sub-tasks 5a/5b/5c/5d enumerate closure-doc cleanup line-by-line, R3 default stance pre-staked ("no, comparability holds") with executor-flip condition, AC-Plan-5 token = `(E1)`. P-tests: AC-Plan-4 TL;DR cross-check, AC-Plan-8 (a) expanded to all 5 unrecovered, AC-Plan-7 ↔ AC-Plan-8 (b) overlap clarified.
- Next Critic pass: please confirm the r3 absorptions are complete and verifier-runnable as written. If APPROVE, plan is ready for executor handoff via `/oh-my-claudecode:start-work phase4-s5-step2-run10-closure-plan`.
