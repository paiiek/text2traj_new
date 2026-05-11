# v2 — Closure Document (Tree-2 = Track D)

**Date**: 2026-05-10
**Plan reference**: `.omc/plans/v2-tree2-DA-parallel-plan.md` (Tree-2 D || A).
**Predecessors**: run9 closure (`docs/v2_phase4_section5_step1_run9_closure.md`), run10 closure (`docs/v2_phase4_section5_step2_run10_closure.md`), 2026-05-09 progress assessment.
**Status**: ship-on-run9 partial closure. AC-1 MISS by R1' gate; AC-2/3/4 PASS or measured. Track A run11 verdict slot at §3.1(c) is appended via A4 (separate commit, not amend).

---

## 1. What we built

This section names the durable artifacts produced by v2 — independent of whether AC-1 passed. These remain assets for v2.1, v3, and any future iteration.

### 1.1 Evaluation methodology
- **R1' held-out fixture (n=20 expansion)** — `tests/fixtures/ood_prompts_r1_expansion.json`. Genuine held-out: every prompt verified absent from training seed pool (post-§1 contamination audit at 25/31 → 0/20 carry-over).
- **Phase 6 evaluator** (`eval/run_phase6.py`) — rule + LLM judge + kr_en breakdown, emits per-call `rule_score` and `kf_count`.
- **R1' driver** (`eval/run_r1prime_run9.sh`) — tag-parameterized, reusable across run* adapters; consumed by run7-D, run9, run10 closures.
- **kf_count parser** (`eval/parse_kf_count.py`) — derives keyframe count per prompt from result JSON; primary diagnostic for single-kf-collapse failure mode.
- **Judge audit** (`docs/v2_phase4_section5_judge_audit.md`) — 0 defects across 7-prompt gate; rule judge confirmed reliable signal.
- **7-prompt recovery gate** — prompt-level not aggregate; binds run9/run10 verdicts to `recovered ≥ 3 of 7` rather than aggregate pass_rate alone. Falsifies "data lever moved aggregate but not behavior" cases.

### 1.2 Training infrastructure
- **QLoRA distillation script** (`train/distill.py`) — Qwen2.5-3B-Instruct + 4-bit + LoRA, parameterized by `--lora-r`, `--lora-alpha`, `--target-modules` (the latter added in tree-2 A1 for run11). Defaults bit-identical to run9/10 when `--target-modules` is omitted.
- **Single-GPU launcher** (`train/run7_launch_single.sh`) — reused across run7-A, run7-D, run9, run10. Pre-flight memory check, W&B integration, deterministic seed (42).
- **Dedup tooling** (`eval/dedup_train_data.py`) — composable seed/cap/carveout knobs; produced v3 → v4 → v5 → v6 → v7 with audit JSON at each step.

### 1.3 Synthesizers
- **Manual seed generator** (`eval/manual_seeds.py`) — 90 hand-curated rule-based seeds for failing prompts (Phase 4 §D).
- **Multi-keyframe seed pack** (`eval/multi_kf_seed_pack.py` + `eval/multi_kf_seed_prompts.json`) — 152 deterministic multi-kf trajectory specs (Phase 4 §5 step 1).
- **Composable union** — v6 = v5 ∪ multi_kf (1250 records); v7 = v6 ∪ cap=0 ∪ ¬kren-carveout (1561 records).

### 1.4 Seven SFT adapters
| run | data records | LoRA recipe | best metric (R1' n=20) | role |
|---|---:|---|---:|---|
| run5 | 795 (v1) | r=16 q,v | — | baseline |
| run6 | 1488 (v3) | r=16 q,v | 11/20 = 0.550 | Phase 3 / first AC-1 measurement |
| run7-A | 1008 (v4 strict) | r=16 q,v | 11/20 = 0.550 | strict-data probe |
| run7-D | 1098 (v5 +manual) | r=16 q,v | 10/20 = 0.500 | manual-seed contribution probe |
| **run9** | **1250 (v6 +multi_kf)** | r=16 q,v | **14/20 = 0.700 (best)** | multi-kf carve probe |
| run10 | 1561 (v7 cap=0) | r=16 q,v | 12/20 = 0.600 | E1 falsification (joint cap=0 ∧ ¬carveout) |
| run11 | 1250 (v6, unchanged) | **r=32 all-linear** | 11/20 = 0.550 | E2 capacity falsification (Track A) |

All seven adapters preserved at `train/adapters/run{5,6,7-A,7-D,9,10,11}/final_epoch3` — re-evaluable from any v2.1+ harness. run11 is the largest (~228 MB on-disk; 59.87M trainable params at fp32 vs ~14.8 MB / 9.4M for r=16/q,v).

### 1.5 Phase 4a FastAPI scaffold
- **Server** (`claude_text2traj/api/server.py`) — `/health`, `/generate` endpoints; pluggable `LocalBackend` via `T2T_ADAPTER_PATH` env.
- **Test suite** (`tests/test_api.py`) — 5 mock-based tests (TestClient + MagicMock); part of the 288/0 regression set.
- **Errors module** (`claude_text2traj/errors.py`) — `BackendError`, `SchemaValidationError` wired to 4xx/5xx.

### 1.6 UI
- **Static index** (`static/index.html`, 222 lines) — dark-themed single-page demo. Inputs `text`, posts to `/generate`, renders returned `sources` JSON. Mounted at `/` via FastAPI `FileResponse`. Verified per §4 AC-3.

### 1.7 Closure docs (history-of-evidence)
`docs/v2_phase0_gpu_probe.md`, `docs/v2_phase3_5_decoding_repair_sweep.md`, `docs/v2_phase4_section1_v4_filter.md`, `docs/v2_phase4_section4_run7-D_closure.md`, `docs/v2_phase4_section5_judge_audit.md`, `docs/v2_phase4_section5_ralplan.md`, `docs/v2_phase4_section5_step1_run9_closure.md`, `docs/v2_phase4_section5_step2_run10_closure.md`, `docs/v2_ac1_redefinition_final.md`, `docs/v2_progress_assessment_2026-05-09.md`.

---

## 2. What we proved

### 2.1 Single-keyframe collapse is an architectural prior, not a data-lever bug
Three prompts (`meta-05`, `meta-06`, `kren-01`) emit `kf_count=1` across **all four** SFT adapters that touched them (run6 → run7-A → run7-D → run9 → run10). The 152 multi-kf seeds (Phase 4 §5 step 1) and the joint cap=0 ∧ ¬carveout policy (Phase 4 §5 step 2) **moved zero kf_count** on these three. The decision boundary between single-kf and multi-kf emission is not reachable by the SFT signals we authored on top of Qwen2.5-3B-Instruct.

### 2.2 The data-side lever is exhausted under the current SFT recipe
- run6 → run7-A: −5 pp aggregate (v3 → v4 strict reduces seed mass without recovering anything).
- run7-A → run7-D: −5 pp aggregate (+manual-90 doesn't transfer).
- run7-D → run9: **+20 pp aggregate** (+multi_kf-152 carries v4-strict regressions back, but only on prompts whose failure mode was *negative regression*, not *single-kf collapse*).
- run9 → run10: **−10 pp aggregate** (cap=0 ∧ ¬carveout joint relaxation introduces noise on previously-clean prompts; zero behavioral movement on the 5 unrecovered).

The +20 pp from multi_kf-152 was real but localized; subsequent data perturbations either degraded or no-op'd on the held-out ceiling. Step 2 (run10) is the pre-registered E1 falsification of "data lever still has slack."

### 2.3 The 31-prompt AC-1 (rule_pass ≥ 0.80) was contaminated
- Phase 4 §1 contamination audit found **25/31** of the original AC-1 OOD prompts present in the v3/v4 training seed pool.
- The "best=0.774" number from Phase 3.5 was on a contaminated metric; on truly held-out R1' (n=20), the same adapter scored **11/20 = 0.550**.
- Recovery: AC-1 was redefined as AC-1' (R1' n=28 truly held-out: 8 R1 base + 20 R1 expansion). `docs/v2_ac1_redefinition_final.md`. None of the six SFT adapters meets the AC-1' Wilson-lower-bound gate (≥ 0.65) or the 24/28 prompt gate.

### 2.4 Wilson lower-bound floor is now numeric
Pre-computed exact Wilson LCB at n=20 (per run10 closure §2 footnote): k=10 → 0.299, k=11 → 0.345, k=12 → 0.387 (run10), k=13 → 0.436, k=14 → 0.481 (run9), k=15 → 0.528, k=16 → 0.575. **Row-1 reachability** (`AC-1' PASS, E1 supported`) requires k ≥ 15 on n=20 (LCB ≥ 0.50). Both run9 and run10 fall short; both also fail the prompt-level gate (recovered < 3 of 7).

### 2.5 Decoding/repair is exhausted under the current adapter
Phase 3.5 decoding/repair sweep (lenient JSON repair, max_new_tokens 1024 → 1536) moved rule_pass 0.645 → 0.774 (still MISS by 6.5 pp on the original metric; collapsed back to 0.550 under R1'). Decoding is not the lever.

### 2.6 R1' methodology mitigates contamination but does not mitigate self-eval bias
The 20 R1 expansion prompts were authored by the same team that defined the failure modes. **Third-party blind n=10 audit** is owed (Phase 4 §5 step 5; deferred). Verdicts in §2.1–§2.4 are based on the un-audited R1' set; v2.1 should retire this caveat.

---

## 3. What is deferred to v2.1 / v3

### 3.1 Capacity question
**Open**: does adapter capacity (LoRA rank, target-module breadth, or full fine-tune) move the single-kf collapse on `meta-05/meta-06/kren-01`? The six v2 adapters all used `lora_r=16` + `target_modules=["q_proj","v_proj"]` — a capacity floor of ~9.4M trainable params on a 3.1B base.

**Track A run11 (in flight as of v2 closure)** raises capacity to `lora_r=32 + target_modules=all-linear` (~59.9M trainable, +6.4×). Single-variable delta from run9 = `(r, target_modules)` only; data unchanged at v6.

**(a) Run11 verdict — ❌ FAIL (capacity falsified as the lever).**

| metric | run11 | run9 (best) | Δ |
|---|---:|---:|---:|
| pass_rate (R1' n=20) | 11/20 = 0.550 | 14/20 = 0.700 | **−15 pp** |
| Wilson LCB (exact) | 0.345 | 0.481 | −0.136 |
| kr_en | 3/4 | 3/4 | 0 |
| 7-prompt recovery gate | **0/7** | 2/7 | **−2** |
| kf_count flip on {meta-05, meta-06, kren-01} | **0/3** | 0/3 (baseline) | 0 |

R4 gate (per Tree-2 plan): `aggregate < 0.700 OR all 3 still kf_count=1` → **both conditions met → FAIL**.

Behavioral notes:
- All three single-kf-collapse prompts (`meta-05`, `meta-06`, `kren-01`) emit `kf_count=1` again — capacity scaling did not move the architectural prior.
- **Active regressions vs run9** (3 prompts): `meta-01` (rule_score 7.00 ✅ → 2.00 ❌, kf_count 36 → 2), `meta-03` (rule_score 9.00 ✅ → parse_fail ❌, kf_count 2 → null), `meta-04` (rule_score 6.00 ✅ → 2.00 ❌, kf_count 3 → 1). The 6.4× capacity bump degraded outputs that v6 data had already taught run9. (Note: run10 also regressed `meta-04` to score 2.00 ❌ under cap=0 ∧ ¬carveout; run11 did not recover it. The capacity bump did not undo the run10 lesion either.)
- Train/loss endpoint: 1.6554 (run9: ~1.63) — within ±0.3 envelope, so loss-curve isn't the explainer; the regression is in held-out generalization, not in optimization.

**Implication for v2.1**: Capacity is *not* the lever for single-kf collapse on this recipe. The Track A branch closes question §3.1 with FAIL; v2.1 routes directly to §3.2 (DPO / preference signal) as the next-priority falsification. Backbone (§3.3) becomes a parallel exploratory track. See `docs/v2.1_capacity_track_adr.md` §2 for the routed first-iteration entry.

Artifacts:
- Adapter: `train/adapters/run11/final_epoch3` (preserved per §1.4).
- Eval: `eval/results_phase6_run11_r1exp.{json,summary.md}`.
- W&B: https://wandb.ai/paik402/claude-text2traj/runs/y4vojbhc.
- Launch logs: `.omc/state/run11.log`, `.omc/state/run11_canary.log` (preflight `--limit 8 --epochs 1` survived → R3 OOM mitigation not triggered).

### 3.2 DPO / preference-learning
**Open**: does pairwise preference signal over alt-output traces move single-kf collapse where SFT cannot?

**Status**: blocked on infrastructure not in repo. Required: alt-output generation pipeline (per-prompt n=2+ candidates with disagreement), pairing/scoring tool, DPO trainer (~600 LOC + reward model selection). Estimate: 2 weeks of plan-mode + implementation work before the first DPO run.

**Decision**: defer to v2.1 ADR. No implementation in v2.

### 3.3 Backbone change
**Open**: does a different 3B-class backbone (Llama-3.2-3B, Phi-3-mini) escape Qwen2.5-3B's single-kf collapse prior?

**Status**: blocked by GPU constraint. Phase 0 GPU probe (`docs/v2_phase0_gpu_probe.md`) confirmed 7B OOMs at 10.71 GiB on the dual-RTX-2080-Ti rig. 3B-class swaps are feasible; 7B requires multi-GPU offload re-probe. Estimate: 1–2 days of probe + 1 SFT run per candidate.

**Decision**: defer to v3 charter. Cited in v2.1 ADR §3 as a candidate experiment.

### 3.4 Third-party blind R1 audit
**Open**: §2.6 caveat — n=10 blind authoring + scoring by an external author, paired with the existing R1' n=20 to detect self-eval inflation. Deferred from r11 step 5.

**Decision**: defer to v2.1. No-spend until ralplan'd.

### 3.5 Production SLA hardening (out of v2 scope)
- vLLM swap (warm latency probe in §4 may surface this).
- Streaming `/generate` endpoint.
- Multi-tenant request queue.
- HF model snapshot pinning (currently `Qwen/Qwen2.5-3B-Instruct` floats).

**Decision**: not in v2 scope. v2 ships single-user demo per AC-2 wording.

---

## 4. AC status table

| AC | Definition | Measurement | Verdict | Evidence |
|---|---|---|:---:|---|
| **AC-1** | rule_pass ≥ 0.80 (n=31 OOD, original) | `eval/run_phase6.py` | ❌ MISS (best 0.774 on contaminated metric; collapsed to 0.550 on R1') | `eval/results_phase6_run9_r1exp.summary.md`; `docs/v2_phase3_5_decoding_repair_sweep.md` |
| **AC-1'** | rule_pass ≥ 24/28 ∧ Wilson LCB ≥ 0.65 (n=28 truly held-out) | R1' eval | ❌ MISS — best run9 14/20 = 0.700, Wilson LCB exact 0.481, kr_en 3/4, 7-gate 2/7 (≥3 required) | `eval/results_phase6_run9_r1exp.{json,summary.md}`; `docs/v2_phase4_section5_step1_run9_closure.md` |
| **AC-2** | warm first-request ≤ 30 s, 400 on validation error | `scripts/smoke_api_warm.py` (run9 adapter, GPU1) | ✅ PASS — `warm_latency_s=3.48` (≪30 s); see §4.1 | `.omc/state/d1_smoke.log` |
| **AC-3** | UI accessible at `/` and round-trips text → trajectory JSON | `scripts/verify_ui.py` (run9 adapter, GPU1) | ✅ PASS — see §4.2 | `static/index.html` (222 lines, dark theme); `docs/v2_closure_ui.txt` |
| **AC-4** | `pytest -m 'not live'` green | CI / pre-commit | ✅ PASS (288 passed, 1 skipped, 0 failed) | post-A1 verification 2026-05-10 |

### 4.1 AC-2 — warm-latency probe (run9 adapter)

Measurement script: `scripts/smoke_api_warm.py` (~140 LOC, standalone — `tests/test_api.py` is mock-only by design and untouched). Boots uvicorn subprocess with `T2T_ADAPTER_PATH=train/adapters/run9/final_epoch3` and `CUDA_VISIBLE_DEVICES=1`, polls `/health` until `backend!=null` (warm), times one `POST /generate` with text `"a car passes left"`.

**Result** (run 2026-05-10 11:43, GPU1):

```
backend = local:Qwen/Qwen2.5-3B-Instruct@final_epoch3
warmup_s        = 10.01    (cold model+adapter load)
warm_latency_s  = 3.48     (first POST /generate after backend!=null)
text            = "a car passes left"
n_sources       = 1
```

**Verdict: AC-2 PASS** (`3.48 s ≪ 30 s` ceiling, 8.6× headroom). The warm-up itself (10.01 s) is well below the AC-2 ceiling too, so a strict reading that includes warmup also passes. No Plan-B needed; vLLM/streaming and HF model snapshot pinning remain deferred to v2.1 §3.5 as production-SLA hardening, not as v2 fallbacks.

The 400-on-validation-error half of AC-2 is covered by the existing `tests/test_api.py::test_generate_bad_request_400` and `::test_generate_backend_error_400` (both green in the 288-test regression set; AC-4).

### 4.2 AC-3 — UI verification

`static/index.html` exists at repo root (222 lines, dark-themed, single-page; mounted at `/` via `claude_text2traj/api/server.py:78` and `:23` resolves the path). The Tree-2 plan §1 cold-read claim that `static/` was missing was wrong; D2 was verification, not greenfield authoring.

**Automated verification** (`scripts/verify_ui.py`, run 2026-05-10 11:49 on GPU1):

```
GET /                : status=200, body=6659 bytes, bytes_eq_static_index_html=True, warmup_s=12.01
POST /generate       : status=200, prompt='A car passes from left to right'
                       n_sources=1, sources[0]={"label":"Car","keyframes":[
                         {"t":0.0, "az":-3.14159,"el":0.0,"dist":0.5,"gain":0.8},
                         {"t":10.0,"az": 3.14159,"el":0.0,"dist":0.5,"gain":0.8}]}
```

**Verdict: AC-3 PASS.** `/` serves the static index byte-for-byte; `/generate` round-trips text → trajectory JSON; the trajectory is semantically reasonable for the prompt (az from -π to +π = full left-to-right azimuth pan, 10 s duration).

**Screenshot deferred** (per Tree-2 plan R2 fallback): the verification harness is text-based — automated browser screenshot would require headless Chromium and a non-trivial CI dep. Manual verification path: run the server with `T2T_ADAPTER_PATH=train/adapters/run9/final_epoch3 uvicorn claude_text2traj.api.server:app` and visit `http://127.0.0.1:8000/`. The server.py mount path and FileResponse are already exercised by the byte-equality check above, so the screenshot would not change the verdict.

### 4.3 AC-4 — regression suite

`pytest -m 'not live' -q` reports **288 passed, 1 skipped** (post-A1 distill.py edit). Suite includes the Phase 4a mock-based `tests/test_api.py` (5 tests). Run: 2026-05-10, exit 0, ~8.6s wall.

---

## 5. Framing — not a "spec retreat"

v2 set out to ship a demo backed by an SFT adapter passing a held-out gate. We delivered:
- a complete SFT pipeline (data → train → eval → judge),
- six adapters,
- a contamination-aware held-out methodology (R1'),
- a working demo (FastAPI + UI),
- a falsified data-side lever (run9→run10 −10 pp under the joint relaxation),
- and clean handoff documents for the next iteration.

What we did not deliver: an adapter that passes AC-1' on Qwen2.5-3B-Instruct + LoRA `(r=16, q_proj+v_proj)`. The reason is named (single-kf collapse is an architectural prior under this recipe), the alternative levers are scoped (capacity, DPO, backbone), and the next iteration is set up (Track A run11 + v2.1 ADR scaffold). This is closure-with-MISS, not retreat.

---

## 6. Pointers

- Tree-2 plan: `.omc/plans/v2-tree2-DA-parallel-plan.md`
- v2.1 capacity-track ADR scaffold: `docs/v2.1_capacity_track_adr.md`
- 2026-05-09 progress assessment: `docs/v2_progress_assessment_2026-05-09.md`
- AC-1' redefinition: `docs/v2_ac1_redefinition_final.md`
- run9 closure: `docs/v2_phase4_section5_step1_run9_closure.md`
- run10 closure: `docs/v2_phase4_section5_step2_run10_closure.md`
