# v2 Tree-2: D + A Parallel — RALPLAN-DR Short-Mode Plan

**Mode**: SHORT (consensus). **Trajectory**: Tree-2 = Track D (ship-on-run9 partial closure, ~1.5d) **||** Track A (LoRA capacity probe, ~0.5d, run11). **Status post-run10**: 6 SFT adapters all MISS AC-1; best held-out = run9 R1' 0.700. Data-side falsified (run10 -10pp). User selected D+A as least-regret split.

**Critical cold-read correction (grounding)**:
- `static/` directory **EXISTS at repo root** (`/home/seung/mmhoa/claude_text2traj/static/index.html`, 222 lines dark-themed UI). `claude_text2traj/api/server.py:23` resolves `__file__.parent.parent.parent / "static"` → repo root, not `claude_text2traj/api/static/`. **D2 is verification + minor fixup, not greenfield authoring.**
- `train/distill.py` already has `--lora-r` and `--lora-alpha` CLI flags (lines 256–257); **only `target_modules` (line 72, hardcoded `["q_proj","v_proj"]`) needs CLI exposure for A1.**
- `eval/run_r1prime_run9.sh` accepts `TAG` arg (line 21: `TAG="${1:-run9}"`); reusable as-is for run11 eval (A3).
- `tests/test_api.py` is fully mock-based (TestClient + MagicMock, no real adapter). New smoke must be a separate file/script — A clean break, no refactor required.
- Both GPUs idle at session start (GPU0: 116MiB/11264MiB, GPU1: 6MiB/11264MiB). No tenant contention right now.

---

## A. Principles (5)

1. **Ship-and-iterate over hold-and-perfect.** D1–D4 close v2 with documented MISS + R1' 0.700 best-effort proof. Track A is parallel research that informs v2.1 *but does not block v2 closure*.
2. **Single-variable invariant on Track A.** Data unchanged from v6 (`eval/train_data_v6.jsonl`); Track A tests *only* LoRA capacity (r=16→r=32 + q,v→all-linear). Otherwise A1–A4 confound with run9.
3. **Brownfield discipline.** D reuses existing FastAPI server + run9 adapter + existing static/index.html. A reuses `train/distill.py` + `train/run7_launch_single.sh` template + `eval/run_r1prime_run9.sh` + `eval/parse_kf_count.py`. New code budget: ≤200 LOC for D, ≤80 LOC for A.
4. **Falsification-first.** A's PASS/PARTIAL/FAIL gate is the experiment's entire deliverable; closure doc captures verdict regardless of outcome. A negative result invalidates "more capacity helps" and steers v2.1 ADR toward backbone or DPO branches.
5. **Independence preserved.** D commits ship even if A OOMs or crashes. A commits as a single closure (per run6/7/9/10 precedent), separate from D's per-AC commits.

## B. Decision Drivers (top 3)

1. **D preserves 4-week sunk value** — R1' methodology, judge audit, dedup tools, 6-adapter comparison, FastAPI scaffold, 222-line UI. All reusable from v2.1 onward. Without closure doc, this becomes orphaned tribal knowledge.
2. **A is cheap falsification** — ~6 GPU-h on idle hardware ($0), ~50 LOC. Worst case: OOM at preflight (no harm). Best case: closes the capacity question for v2.1 ADR before any larger spend.
3. **Order independence maximizes optionality** — D can ship without A; A can ship without D. Wall-clock optimum achieved by parallel execution; D writes the v2.1 ADR scaffold (D4) which A's verdict (A4) populates.

## C. Viable Options (3)

### Option 1 — D and A truly parallel (RECOMMENDED)
- **Sequence**: A1 (CLI flag, ~10 min) → A2 (preflight + start SFT background, GPU0) → D1 (warm-latency probe, GPU1) → D2 (UI verify, dev) → D3 (closure doc, dev) → D4 (v2.1 ADR scaffold, dev) → SFT finishes (~6h after A2) → A3 (R1' eval, GPU0) → A4 (verdict, doc append + commit)
- **Pros**: Wall ≈ 6h (SFT-bound). D ships independently if A fails. GPU contention solved by GPU0=A SFT + GPU1=D smoke.
- **Cons**: Closure doc D3 ships *before* A4 verdict — D3 must include "A pending" placeholder, then amended via D3' patch when A finishes (or referenced from A4 commit).

### Option 2 — D first, A after
- **Sequence**: D1→D2→D3→D4 (sequential on dev + GPU1 for D1) → A1→A2→A3→A4
- **Pros**: Single-track simplicity; D3 ships with A verdict already known if A2 done before D3.
- **Cons**: Wall ≈ 6.5h (no parallelism); GPU0 idle for ~1.5d. Forfeits A's "free" cost.

### Option 3 — A first, D after
- **Sequence**: A1→A2 (block 6h on GPU0) → A3→A4 → D1→D2→D3→D4
- **Pros**: Closure doc framed by A's actual verdict (no placeholder, no D3' patch).
- **Cons**: Wall ≈ 8h (worst case). Dev idle while SFT runs. Closure delayed 6h vs Option 1.

**Selection: Option 1.** Drivers: (a) D's independence-preservation principle; (b) Track A's falsification-first principle yields equal-quality verdict regardless of insertion order; (c) GPU1 idle now solves contention; (d) v2.1 ADR scaffold (D4) is natural buffer task while SFT runs.

## D. ADR

| Field | Content |
|---|---|
| **Decision** | Execute Tree-2 = Track D (ship-on-run9 closure) **\|\|** Track A (LoRA r=32 + all-linear capacity probe = run11). Option 1 sequencing (parallel). |
| **Drivers** | Sunk-value preservation (D); cheap falsification on idle GPU (A); independence (Option 1). See §B. |
| **Alternatives considered** | (i) Tree-1 ship-on-run9 only (no A) — forfeits free capacity probe. (ii) Tree-3 model-side rebuild only (run11+12+13, no closure) — re-spends 4 weeks of methodology on next AC failure with no shipped closure. (iii) Option 2 sequential — see §C. (iv) Option 3 A-first — see §C. (v) DPO smoke — invalidated at r11 (no preference pairs exist; ~600 LOC infra missing). (vi) 7B promotion — invalidated at r11 (Phase 0 gpu_probe.md OOM at 10.71GiB). |
| **Why chosen** | D ships partial v2 with explicit MISS framing; A converts idle GPU into an experiment whose outcome (PASS/PARTIAL/FAIL) directly seeds v2.1 ADR. Option 1 minimizes wall-clock without coupling commits. |
| **Consequences** | (+) v2 closes in 1.5d. (+) v2.1 ADR opens with capacity-question already answered. (-) D3 ships with "A pending" placeholder requiring D3' amend or A4 cross-ref commit. (-) If A OOMs (R3), v2.1 ADR opens with "capacity probe inconclusive on RTX 2080 Ti, requires multi-GPU rerun". |
| **Follow-ups** | v2.1 ADR (D4) seeds; v3 charter consideration (post-A4); third-party blind n=10 R1' audit (still owed from r11 Step 5). |

## E. Acceptance Criteria

### Track D
- **AC-Tree2-D1**: AC-2 warm latency probe produces a measured value (seconds). PASS = ≤30s OR Plan-B documented inline (vLLM/streaming/AC relax to ≤60s with rationale). Output: `scripts/smoke_api_warm.py` (or equivalent) + warm latency line in `docs/v2_closure.md`.
- **AC-Tree2-D2**: `static/index.html` (already present at repo root) verified to render at `http://localhost:<port>/` and to round-trip text → trajectory JSON via `/generate` with run9 adapter loaded. ≤4h budget (mostly verification + minor fixup if HTML refers to legacy fields). Manual smoke logged in closure doc.
- **AC-Tree2-D3**: `docs/v2_closure.md` exists with: AC-1 explicit MISS framing (run9 R1' 0.700, Wilson LCB 0.481, 7-gate 2/7, kr_en 3/4); AC-2/3/4 status; capacity/DPO/backbone questions handed to v2.1 ADR; *no "spec retreat" framing* — leads with "what we built / what we proved / what's deferred".
- **AC-Tree2-D4**: `docs/v2.1_capacity_track_adr.md` (or `docs/v3_charter.md`) drafted with scope (Track A verdict slot, backbone candidates, DPO infra prerequisites), candidate experiments enumerated, *no-spend until ralplan'd* clause.

### Track A
- **AC-Tree2-A1**: `train/distill.py` accepts `--target-modules` CLI flag (defaults to `q_proj,v_proj` for back-compat). `--lora-r` already exists (line 256) — no change needed but plan must verify defaults remain unchanged when flag omitted (run9/10 reproducibility preserved).
- **AC-Tree2-A2**: `train/adapters/run11/final_epoch3` saved; train/loss endpoint in plausible range (compare to run9 1.63 endpoint, expect ±0.3); W&B URL captured in launcher log.
- **AC-Tree2-A3**: `eval/results_phase6_run11_r1exp.{json,summary.md}` exist via `bash eval/run_r1prime_run9.sh run11`. Per-prompt + aggregate + kf_count derived via `eval/parse_kf_count.py`.
- **AC-Tree2-A4**: Verdict recorded in `docs/v2_closure.md` §3.1(c) (if D3 ships first via amend) OR `docs/v2.1_capacity_track_adr.md` §1 first iteration entry. PASS/PARTIAL/FAIL per gate definition (see Risks R4 for noise envelope notation requirement).

### Both
- **AC-Tree2-G1**: `pytest -m 'not live'` ≥288 passed (no regression). Run before each commit.
- **AC-Tree2-G2**: Commit pattern preserved — D = sub-phase commits (D1/D2/D3/D4 each as `feat(v2): closure-mode AC-N — <subject>`); A = single-commit closure `feat(v2): tree-2 track A — run11 (LoRA r=32 + all-linear) closure, <verdict>`.

## F. Risks / Pitfalls

| ID | Risk | Likelihood | Mitigation |
|---|---|---|---|
| **R1** | AC-2 warm latency >30s for 4-bit Qwen2.5-3B + LoRA cold start (never measured) | MED-HIGH | D1 probes first, ≤30 min budget. Plan-B candidates documented in D1 output: (a) warmup-on-startup endpoint, (b) AC relax to ≤60s with rationale "single-user demo, not production SLA", (c) vLLM swap (out of scope, defer to v2.1). |
| **R2** | AC-3 UI refresh overruns 4h | LOW (HTML already exists) | 4h hard cap. Fallback: screenshot/video in `docs/v2_closure.md` + "UI present, manual verification only, automated browser test deferred". |
| **R3** | run11 OOMs (r=32 + all-linear ≈ 30M params on 11.5GB RTX 2080 Ti — run10 used 9.5GB, +20MB adapter; +30–50% memory expansion plausible) | MED | A2 preflight checks free GPU memory ≥10GB AND runs `--limit 8` dryrun first (1 step, ~5 min, OOM-safe canary). Fallback A': r=32 + q,v only (drop `--target-modules all-linear`). Fallback A'': r=24 + q,v only. |
| **R4** | A PASS gate ambiguity on single n=20 eval (noise) | MED | Single-eval is the gate (precedent run6–run10). Verdict line MUST log Wilson LCB ±0.05 noise envelope. PASS requires both kf_count flip on ≥1 of {meta-05, meta-06, kren-01} AND aggregate ≥0.700. PARTIAL = aggregate ≥0.700 only. FAIL = aggregate <0.700 OR all 3 still kf_count=1. |
| **R5** | GPU contention if D smoke runs on GPU0 while A SFT runs on GPU0 | LOW (GPU1 idle) | D1 explicitly uses `CUDA_VISIBLE_DEVICES=1`; A2 explicitly uses `CUDA_VISIBLE_DEVICES=0`. Order: A1 (CPU) → A2 launch (background, GPU0) → D1–D4 (GPU1 + dev) → SFT finishes → A3 (GPU0). |
| **R6** | Closure framing collapses into "spec retreat" narrative | MED | D3 doc structure mandates leading sections: §1 "What we built (FastAPI, UI, R1' methodology, judge audit, dedup tools, 6 adapters)" → §2 "What we proved (single-keyframe collapse is architectural; data-side exhausted)" → §3 "What's deferred to v2.1 (capacity, DPO, backbone)" → §4 "AC status table" (last). |
| **R7** | `--target-modules` wiring drift in `train/distill.py` | LOW | Confirmed: `target_modules=["q_proj","v_proj"]` appears ONLY at line 72. `lora_r` already CLI-wired (lines 21, 89, 131, 148, 256, 287 — all consistent). A1 only adds `--target-modules` argparse + parsing (`split(",")` or `"all-linear"` literal). One-file edit. |
| **R8** | Real-adapter API smoke not addable to existing test_api.py | CONFIRMED | `tests/test_api.py` is mock-only (TestClient + MagicMock, no GPU). D1 ships as standalone `scripts/smoke_api_warm.py` (~50 LOC) that boots server in subprocess, hits `/health` for warm, then times `/generate`. Not a pytest. |
| **R9** | D4 buffer task underuses dev time during SFT | LOW | If D1–D4 finish in <6h, dev runs `eval/parse_kf_count.py` on existing run9/10 results to populate v2.1 ADR §0 "current evidence" table. |
| **R10** | A SFT W&B credentials missing | LOW | Launcher inherits env from session; if missing, `--wandb-project` runs as NOOP per distill.py:164 try/except. Train still saves adapter; verdict still computable. |

## Task Flow (executor-actionable)

> **Execution mode**: Option 1 (parallel). Unless otherwise marked, work proceeds top-down with A2 SFT backgrounded.

1. **A1 — distill.py CLI flag** (~10 min, dev, no GPU)
   - Edit `train/distill.py` line 72 area: lift `target_modules=["q_proj","v_proj"]` into a parameter on `build_model_and_tokenizer` (default preserved). Thread through `train()`. Add `--target-modules` argparse flag (default `"q_proj,v_proj"`, special value `"all-linear"` → PEFT literal).
   - Verify: `python -m train.distill --help` shows new flag; `python -c "from train.distill import build_model_and_tokenizer"` imports without error (no torch needed per docstring).
   - Commit deferred to A4.

2. **A2 — run11 launcher + SFT background launch** (~10 min author + ~6h GPU background)
   - Author `train/run11_launch.sh` by copying `train/run7_launch_single.sh` and adding `--target-modules all-linear`, `--lora-r 32`, output dir `train/adapters/run11`, W&B run name `run11-r32-all-linear`. Single-variable delta from run9: `(r, target_modules)`. Data unchanged: `eval/train_data_v6.jsonl`.
   - **Pre-flight canary**: run with `--limit 8 --epochs 1 --save-steps 999` first (~3 min) → if OOM, abort and apply Fallback A' (r=32 + q,v only) per R3.
   - Launch full SFT: `CUDA_VISIBLE_DEVICES=0 nohup bash train/run11_launch.sh > .omc/state/run11.log 2>&1 &` — record PID to `.omc/state/run11.pid`.
   - **Continue to D1 immediately while SFT runs.**

3. **D1 — AC-2 warm-latency smoke** (~1h, GPU1)
   - Author `scripts/smoke_api_warm.py` (~50 LOC): boot uvicorn subprocess with `T2T_ADAPTER_PATH=train/adapters/run9/final_epoch3` and `CUDA_VISIBLE_DEVICES=1`; poll `/health` until backend!=null (warm); time single POST `/generate` with text `"a car passes left"`; print `warm_latency_s=<float>`.
   - Run, record value. If >30s, document Plan-B inline per R1.
   - Commit: `feat(v2): closure-mode AC-2 — warm-latency smoke (run9, <X.Xs>)`.

4. **D2 — AC-3 UI verification** (~1h, dev)
   - Confirm `static/index.html` renders at `/` (server.py mount path correct); manual round-trip with run9 adapter (reuse D1's running server or re-boot); screenshot saved to `docs/v2_closure_ui.png` (or `.gif`).
   - Light fixup permitted (CSS polish, copy edits, schema field rename) within 4h cap; no framework introduction.
   - Commit: `feat(v2): closure-mode AC-3 — UI verification + screenshot`.

5. **D3 — closure doc** (~2h, dev)
   - Author `docs/v2_closure.md` per R6 structure (§1 built / §2 proved / §3 deferred / §4 AC table). AC-1 line: "MISS — best run9 R1' 0.700, Wilson LCB 0.481, 7-prompt gate 2/7 PASS, kr_en 3/4. Documented as best-effort proof of work; capacity question handed to v2.1." AC-2/3/4 cite D1/D2 evidence. Insert §3.1(c) placeholder: "Track A run11 verdict pending (see A4)".
   - Commit: `feat(v2): closure-mode AC-1 — v2_closure.md (run9 best-effort, A pending)`.

6. **D4 — v2.1 ADR scaffold** (~1h, dev, buffer)
   - Author `docs/v2.1_capacity_track_adr.md` with sections: §0 "Carryover evidence (6 adapters, R1' methodology)", §1 "Open questions (capacity, DPO, backbone)", §2 "Track A run11 first-iteration slot", §3 "Candidate experiments (run12 r=64, DPO infra, 7B re-probe with multi-GPU offload)", §4 "No-spend clause: every experiment requires ralplan signoff". Skeleton only.
   - Commit: `feat(v2): closure-mode AC-4 — v2.1 capacity-track ADR scaffold`.

7. **A3 — run11 R1' eval** (after SFT finishes, ~30 min, GPU0)
   - Wait for `.omc/state/run11.pid` to exit; verify `train/adapters/run11/final_epoch3` exists.
   - Run `bash eval/run_r1prime_run9.sh run11` → `eval/results_phase6_run11_r1exp.{json,summary.md}`.
   - Run `python eval/parse_kf_count.py eval/results_phase6_run11_r1exp.json` → kf_count per prompt.

8. **A4 — verdict + closure append + single A commit** (~30 min, dev)
   - Compute verdict per R4 gate. Append §3.1(c) verdict to `docs/v2_closure.md` AND first-iteration entry to `docs/v2.1_capacity_track_adr.md` §2.
   - Single commit: `feat(v2): tree-2 track A — run11 (LoRA r=32 + all-linear) closure, <PASS|PARTIAL|FAIL>`.

9. **Tests**: before each commit, `pytest -m 'not live' -q` ≥288 passed.

10. **Final state**: 4 D commits + 1 A commit + plan doc (this file). v2 effectively closed; v2.1 ADR opened with run11 evidence.

## Handoff to Architect / Critic

**Pressure-test these:**

1. **R1 / D1 sufficiency** — Is `scripts/smoke_api_warm.py` (~50 LOC) the right artifact, or should D1 instead extend `tests/test_api.py` with a `@pytest.mark.live` real-adapter test? (Plan chose script per R8 — test_api.py is mock-only by design.)
2. **R7 / A1 wiring completeness** — Plan claims `target_modules` appears only at line 72 of `train/distill.py`. Verify no second hardcode in any `peft.LoraConfig` reference (e.g., resume path on lines 62–66 — but resume bypasses LoraConfig entirely, OK).
3. **R3 / A2 OOM canary** — Is `--limit 8 --epochs 1` canary sufficient signal, or should A2 measure peak memory mid-step via `torch.cuda.max_memory_allocated()`?
4. **R6 / D3 framing** — Does the §1→§2→§3→§4 ordering actually prevent "spec retreat" narrative, or does any reader still parse "MISS" first?
5. **R5 / GPU sequencing** — Is `CUDA_VISIBLE_DEVICES=0` for SFT and `=1` for D1 smoke airtight if a tenant grabs GPU1 mid-D1?
6. **AC-Tree2-A1 reproducibility clause** — Plan asserts run9/10 reproducibility preserved when `--target-modules` omitted. Critic: confirm by reading the diff before A1 commits.
7. **D3 ↔ A4 ordering** — D3 ships with "A pending" placeholder; A4 amends. Is amend-via-append (not `git commit --amend`) the correct pattern per OMC commit protocol? (Plan answer: yes — append + new commit, never amend prior commits.)
8. **Cold-read claim correction** — User cold-read said `static/` does not exist. **Plan correction**: it exists at repo root (222 lines). Architect should confirm the existing UI is functional or flag what fixup D2 needs.
