# claude_text2traj v2 — Implementation Plan (RALPLAN-DR, Consensus) — **r4**

> **Status**: PLAN r4 — drafted 2026-05-02 by planner; revised 2026-05-02 post Architect + Critic review; r3 mechanical corrections 2026-05-02; r4 Phase 1 partial-set deviation log 2026-05-02 (see §12).
> **Predecessor**: Phase 5c §2 r2 (run5: 3B QLoRA, rule-based 72.4% — AC MISSED).
> **Mode**: SHORT (consensus). Pre-mortem 3 scenarios + ADR included; deliberate-mode test plan deferred unless requested.
> **Scope**: v2 = (a) close the 7.6 pp rule-based gap to >=80%, (b) hit LLM judge `lower_95_CI >= 6.5` (Phase 5a precedent — see §4 AC-1), (c) ship HTTP API, (d) ship Web UI demo. v3 (VST/Reaper OSC) explicitly out of scope.
> **r2 changelog**: Critical issues #1-#3, major issues #4/#5/#7/#8, plus Q3 resolution, Phase 0.5 mid-train checkpoint, and train_data_v3 superset rule applied. See §12 for full delta.

---

## 1. Principles (declarative, do not modify mid-flight)

1. **Quality model fix BEFORE app shell.** AC-1 (model quality) is gated first. AC-2/AC-3 (HTTP + UI) ship downstream — except Phase 4a scaffold which can run in parallel on a stub backend (see §6 Phase 4a).
2. **Single source of truth = rule-based judge + LLM judge `lower_95_CI`.** `az_mae` is *reported only*, never an AC gate (Phase 5c §1 invalidation). v2 freezes that decision and aligns LLM gate with Phase 5a precedent (`lower_95_CI >= 6.5`, not raw mean).
3. **Controlled deltas.** Each training run isolates one variable: data scale, epochs, decoding policy, or model size. No mixing capacity + data + lr in one run — Phase 5c run3 over-fitting (1.25→1.56 rad) is the warning.
4. **Offline-by-default, live-as-evidence.** All AC checks runnable on the host without network; LLM judge is gated by explicit user approval and budget cap.
5. **Brownfield discipline.** Reuse `eval/run_synth.py`, `eval/judge.py`, `eval/llm_judge.py`, `train/distill.py`. Add new file `eval/run_phase6.py` only because the named runner contract changes (rule_based_pass_rate must be emitted — see §6 Phase 3).
6. **Reproducible bookkeeping.** Each run writes to a *new* artifact file (e.g. `results_phase6_run6.json`). Never overwrite predecessor results — Phase 5c §1 E4 mitigation, made permanent.
7. **Superset, not replace.** `train_data_v3.jsonl` MUST contain every record from `train_data_v2.jsonl` plus new synthesis. No drops; v2 records are the validated baseline.

## 2. Decision Drivers

- **D1 — Capacity-vs-data isolation.** run5 used 3B + 795 records and missed by 7.6 pp. Doubling data on the same model is the cleanest single-variable next step before reaching for 7B (which is GPU-marginal: see Phase 0 GPU memory probe).
- **D2 — Category imbalance is the dominant signal.** kr_en passes 4/6 already; the loss is concentrated in metaphor/poetic/edge boundary cases. Synthesis targets must rebalance, not bulk-add metaphor.
- **D3 — Demo-credibility threshold.** A web demo is only useful if the underlying model is non-embarrassing. AC-1 must precede demo authorization (Phase 4b) to avoid showcase that erodes trust. Phase 4a scaffold against stub backend is allowed in parallel because it ships no demo.
- **D4 — API surface = research hygiene.** A small FastAPI + static HTML demo is enough; no React build, no auth, no streaming. Anything more is feature creep against a single-host research tool.
- **D5 — Test-not-live default.** All `pytest -m 'not live'` must keep passing every phase; live tests stay opt-in (existing convention).
- **D6 — Cache-warm async.** FastAPI on a single GPU singleton is async-correct only if model load is hoisted to startup (lifespan) and CPU-bound `generate_sources` runs in a threadpool. Spec must encode both — Architect issue #4.

## 3. Options Considered

| | Option | Status | Why |
|---|---|---|---|
| **A** | **Data 795->3000 + run6 (3B, 3 ep, lr=1e-4) + FastAPI + static UI** | **CHOSEN** | Single-variable delta from run5; AC-2/3 are thin wrappers; ROI per GPU-hour highest. |
| B | Jump to Qwen2.5-7B QLoRA | DEFERRED, escape valve replaced | RTX 2080 Ti 11 GB → 7B QLoRA 4-bit is borderline. **Critic #5: Phase 0 must run a 30-min GPU probe; if OOM, escape valve becomes Option C (DPO on run5 outputs), not Option B.** |
| C | DPO / ORPO on judge scores (run5 outputs as preference data) | DEFERRED, **promoted** as escape valve when 7B OOMs or Phase 0.5 mid-train tripwire fires | Smaller blast radius than 7B given GPU; preference signal already exists in LLM judge cache. |
| D | Skip model improvement, ship demo on run5 (72.4 %) | REJECTED | Violates Principle 1 + D3. |
| E | Add streaming UI, auth, multi-user backend | REJECTED | Violates Principle 5 + D4. Out of v2 scope. |

**ADR — Option A**: Data scale-up + same-architecture run + minimal FastAPI/HTML. B/C/D/E invalidations recorded above. C is the active escape valve when (a) Phase 0 GPU probe rules out 7B, or (b) Phase 0.5 mid-train tripwire fires.

## 4. Acceptance Criteria (verbatim from spec, **r2 LLM gate aligned to Phase 5a precedent**)

- **AC-1 (Quality, gating)**:
  - `rule_based_pass_rate >= 0.80` on 31 OOD prompts (greedy, `do_sample=False`).
  - `llm_judge.lower_95_ci >= 6.5` (95% CI lower bound from `eval/llm_judge.py` aggregate output). **r2: replaces former mean >= 7.0 gate** — run5 already scored mean=7.276, making mean a non-discriminator (Critic #2). lower_95_ci aligns with Phase 5a precedent.
  - `kr_en_pass >= 4/6` on the kr_en subset of OOD-31.
- **AC-2 (HTTP API)**: `POST /generate` returns trajectory JSON within <= **30 s** *first-request warm latency* (model already loaded by lifespan); returns **400** on validation error. Verified via `curl` after `uvicorn` startup completes.
- **AC-3 (Web UI)**: text input → trajectory JSON display, accessible at `http://localhost:<port>`.
- **AC-4 (Regression)**: `pytest -m 'not live'` — *all existing tests pass*.

## 5. Task Flow

```
[Phase 0  — closure of v1 §2 + branch open + GPU probe + escape-valve docs]
        |
[Phase 0.5 — mid-train tripwire definition (applied during Phase 2)]
        |
[Phase 1  — data synthesis 795 -> 3000+, judge_total >= 7.0,
            v3 = SUPERSET of v2]
        |             \
        |              \ (Phase 4a runs in PARALLEL with Phase 1+2)
        |               +-- [Phase 4a — FastAPI scaffold + tests on stub backend]
        |
[Phase 2  — run6 training (Qwen2.5-3B, 3 ep, lr=1e-4)]
        |
        +-- @1500 records: Phase 0.5 tripwire check
              |             rule-based on 50-prompt slice
              |   PASS  -> continue training to ep3
              |   MISS  -> halt, switch to Option C (DPO on run5 outputs)
              v
[Phase 3  — AC-1 measurement via NEW eval/run_phase6.py
            (rule_based_pass_rate + llm_judge.lower_95_ci + kr_en_pass)]
        |-- PASS -> Phase 4b
        +-- MISS -> Phase 3.5 (decoding sweep + adapter sweep)
                   |-- PASS -> Phase 4b
                   +-- MISS -> escalation note (Option C DPO; or Option B
                               only if Phase 0 GPU probe authorized it)
                              -- STOP, hand back to user.
        |
[Phase 4b — Smoke test on run6 adapter, AC-2 latency verification, demo authorization]
        |
[Phase 5  — Static Web UI demo + AC-3]
        |
[Phase 6  — Regression sweep + AC-4 + v2 closure doc]
```

## 6. Phases (concrete, with files + acceptance)

### Phase 0 — Closure, branch open, GPU probe, escape-valve docs (≤90 min, 0 USD, ≤30 min GPU)

**Goal**: freeze v1 §2 evidence, open a clean v2 work surface, **probe 7B feasibility on host GPU**, and document the active escape valve.

- **Files modified/created**:
  - `.omc/plans/claude-text2traj-v1-roadmap.md` — Changelog: append `2026-05-02 — v1 closed at run5 72.4 % (AC MISS); v2 plan opened.`.
  - `.omc/plans/open-questions.md` — append the v2 Open Questions from §10 (Q3 marked RESOLVED — see §10).
  - `docs/lab_report_phase5_2026-05-01.md` — §9 stub: "v2 transition note".
  - **NEW** `docs/v2_phase0_gpu_probe.md` — record peak VRAM observed when loading `Qwen2.5-7B-Instruct` 4-bit (bnb_4bit, nf4) on one RTX 2080 Ti 11 GB. If OOM, document the failure mode and explicitly mark Option C (DPO on run5 outputs) as the active v2 escape valve. If load succeeds with ≥1 GB headroom, leave Option B as a possible Phase 3.5 escalation.
  - **MOD** `claude_text2traj/backends/local.py` — Add public `LocalBackend.load()` method to `claude_text2traj/backends/local.py` — calls `_load()` internally, enables eager warm-up from FastAPI lifespan.
- **GPU probe procedure** (≤30 min):
  1. Allocate one 2080 Ti, free other tenants.
  2. `python -c "from transformers import AutoModelForCausalLM, BitsAndBytesConfig; ..."` 4-bit nf4 load only (no LoRA, no fwd pass beyond a 1-token sanity gen).
  3. Record peak `torch.cuda.max_memory_allocated()`; tear down.
  4. Write result to `docs/v2_phase0_gpu_probe.md`.
- **Acceptance**:
  - [ ] git diff shows the four doc edits above (no code).
  - [ ] `docs/v2_phase0_gpu_probe.md` records peak VRAM and explicit verdict (OK / OOM / MARGINAL).
  - [ ] Active escape valve recorded (Option C if OOM/MARGINAL; else Option B/C with C preferred).
  - [ ] `pytest -m 'not live'` still green.
  - [ ] Single commit: `docs(v2): close v1 §2 + open v2 plan + GPU probe`.

---

### Phase 0.5 — Mid-train tripwire (no code by itself; applied during Phase 2)

**Goal**: prevent wasting full Phase 2 GPU budget on a doomed run.

- **Definition**:
  - At training step corresponding to **~1500 records seen** (single-epoch midpoint of a 3000-record run), pause training and save a transient checkpoint `train/adapters/run6/midcheck/`.
  - Run `eval/run_phase6.py --adapter train/adapters/run6/midcheck --prompts tests/fixtures/ood_prompts.json --slice 50 --metric rule_based_pass_rate --no-llm-judge`.
  - Tripwire threshold: `rule_based_pass_rate >= 0.73` on the 50-prompt slice (i.e. at least matching run5 final on a smaller slice mid-train).
- **Outcomes**:
  - PASS -> resume training to epoch 3.
  - MISS -> **halt run6**, switch to Option C (DPO smoke on run5 outputs using LLM judge cache as preference signal). Plan stub `docs/v2_option_c_dpo_smoke.md` is created here, not before — keep work lazy.
- **Acceptance** (recorded inside Phase 2 commit if tripwire fires):
  - [ ] Mid-train slice metric persisted to `train/adapters/run6/midcheck_phase05.json`.
  - [ ] Branch decision (continue / halt-and-DPO) recorded in commit message.

---

### Phase 1 — Data synthesis 795 -> 3000+ (≤2 days wall, ≤ $20 USD)

**Goal**: produce `eval/train_data_v3.jsonl` with **>= 3000 records, mean judge_total >= 7.0**, rebalanced for OOD distribution, and **a strict superset of `train_data_v2.jsonl` records** (Critic addendum).

- **Files modified/created**:
  - **NEW** `.omc/plans/v2-phase1-synthesis-adr.md` — distribution targets + per-category quality filter rationale + cost-cap × priority policy.
  - **MOD** `eval/run_synth.py` — already supports `--max-cost-usd`, `--threshold`, `--category`, `--limit-per-category`. **No new flag added.** Synthesis is driven via N separate invocations (one per category). **r2: removed prior mention of `--target-distribution` flag** (Critic #3) — that flag does not exist.
  - **NEW** `eval/synth_dataset_v3.jsonl` — raw + filtered output (append to existing v0/v2 shards; do not delete).
  - **NEW** `eval/synth_report_v3.json` — by_category, kept_ratio, mean_score, total_cost_usd.
  - **NEW** `eval/train_data_v3.jsonl` — built via `eval/make_train_data.py` from all v0 + v2 + v3 shards. `make_train_data.py` reads `_provenance.category` (already nested under that key in `train_data_v2.jsonl`) for category filtering and rebalancing — Critic #3.
- **Synthesis invocation pattern** (one shell line per category, in priority order):
  ```
  python eval/run_synth.py --category kr_en   --limit-per-category 700 --threshold 7.0 --max-cost-usd 6
  python eval/run_synth.py --category edge    --limit-per-category 450 --threshold 6.5 --max-cost-usd 4
  python eval/run_synth.py --category poetic  --limit-per-category 550 --threshold 6.5 --max-cost-usd 4
  python eval/run_synth.py --category long    --limit-per-category 650 --threshold 7.0 --max-cost-usd 4
  python eval/run_synth.py --category metaphor --limit-per-category 750 --threshold 7.0 --max-cost-usd 2
  ```
- **Priority order (rare-first; Critic #8)**: `kr_en > edge > poetic > long > metaphor`. Run in this order so the cost cap, if hit, lands on the most-already-covered category.
- **Cost-cap × category policy (Critic #8)**: hard global cap `$20`. On cap-hit during synthesis, **accept partial** if and only if achieved counts satisfy:
  - `kr_en >= 500` AND
  - `edge >= 300` AND
  - `poetic >= 350`.
  Otherwise, **pause and surface to user** with `synth_report_v3.json` snapshot for explicit top-up decision (resolves Q2 default).
- **Target distribution** (rebalanced toward OOD 31-prompt mix):
  | category | current train_v2 | target train_v3 | delta |
  |---|---:|---:|---:|
  | metaphor | ~470 | 750 | +280 |
  | kr_en    |  ~80 | 700 | +620 |
  | long     |  ~75 | 650 | +575 |
  | poetic   |  ~40 | 550 | +510 |
  | edge     |  ~30 | 450 | +420 |
  | **total** | **795** | **3100** | **+2305** |
- **Quality filter**: `judge_total >= 7.0` (raised from 6.0). Per-category exception for edge/poetic (`>= 6.5`) — pre-recorded in this plan, no dry-run gate.
- **Superset rule (new in r2)**: `eval/train_data_v3.jsonl` must contain **every record from `eval/train_data_v2.jsonl`** (matched by stable provenance hash). `make_train_data.py` enforces this via union-by-hash; an assertion in the build step refuses to write `train_data_v3.jsonl` if the superset condition fails.
- **Acceptance**:
  - [ ] `eval/train_data_v3.jsonl` >= 3000 lines.
  - [ ] `eval/train_data_v3.jsonl` is a strict superset of `eval/train_data_v2.jsonl` (build-script assertion logs `superset_check=PASS`).
  - [ ] `eval/synth_report_v3.json` mean_score >= 7.0; per-category kept >= {kr_en: 600, long: 550, poetic: 450, edge: 350} OR partial-set policy bar met (kr_en≥500, edge≥300, poetic≥350) AND user has approved.
  - [ ] Cost line item < $20 in `synth_report_v3.json`.
  - [ ] `pytest -m 'not live' tests/test_dataset_synth.py tests/test_synth.py` green.
  - [ ] Single commit: `feat(eval): v2 phase1 synth (n=<X>, mean=<Y>, cost=$<Z>, superset=PASS)`.

---

### Phase 2 — run6 training (≤8 h GPU wall, $0)

**Goal**: train Qwen2.5-3B QLoRA on `train_data_v3.jsonl`. Single-variable delta: data only. Apply Phase 0.5 tripwire mid-run.

- **Files modified/created**:
  - **NEW** `train/adapters/run6/midcheck/` — transient mid-train adapter (Phase 0.5).
  - **NEW** `train/adapters/run6/midcheck_phase05.json` — tripwire metrics.
  - **NEW** `train/adapters/run6/final_epoch3/` — adapter weights (only if tripwire PASS).
  - **NEW** `train/adapters/run6/training_log.json` — per-epoch loss, grad_norm, eval-loss if `eval_hook.py` is wired.
  - No code changes expected; if `train/distill.py` doesn't accept `--data` path override, add a CLI flag (verify first).
- **Config** (controlled comparison vs run5):

  | | run5 | **run6** |
  |---|---|---|
  | base | Qwen2.5-3B-Instruct | **Qwen2.5-3B-Instruct (same)** |
  | data | 795 | **3000+ (Phase 1)** |
  | epochs | 3 | **3 (same; mid-train tripwire at ~1500 records)** |
  | lr | 1e-4 | **1e-4 (same)** |
  | QLoRA r/α | 16/32 | **16/32 (same)** |
  | grad ckpt | yes | yes |

- **Acceptance**:
  - [ ] Phase 0.5 tripwire fired; result recorded; branch decision logged.
  - [ ] If tripwire PASS: `train/adapters/run6/final_epoch3/adapter_config.json` exists; final-epoch loss <= run5 final loss × 1.05.
  - [ ] If tripwire MISS: `final_epoch3/` does NOT exist; `docs/v2_option_c_dpo_smoke.md` created and surfaced to user.
  - [ ] `pytest -m 'not live' tests/test_train_scaffold.py` green.
  - [ ] Single commit: `feat(train): v2 phase2 run6 (3B, n=<X>, 3ep, lr=1e-4, tripwire=<PASS|MISS>)`.

---

### Phase 3 — AC-1 measurement via NEW eval/run_phase6.py (≤2 h wall, ≤ $0.40 LLM judge)

**Goal**: emit `rule_based_pass_rate`, `llm_judge.lower_95_ci`, and `kr_en_pass` in **one** named result file via a new dedicated runner. (Critic #1: `eval/run_phase5c.py` does NOT emit `rule_based_pass_rate` — only `az_mae`. The 72.4 % figure came from a separate dryrun-judge flow. v2 fixes the contract.)

- **Files modified/created**:
  - **NEW** `eval/run_phase6.py` — dedicated AC-1 runner. Responsibilities:
    1. Load `LocalBackend` (the same backend wired into Phase 5c §0) configured with `T2T_ADAPTER_PATH=train/adapters/run6/final_epoch3` and **greedy decoding** (`do_sample=False`, consistent with run5 — resolves Q3).
    2. Read 31 OOD prompts from `tests/fixtures/ood_prompts.json`.
    3. For each prompt: call `backend.generate_sources(text)`, write raw output, apply `eval.judge.rule_based_judge()`, capture per-prompt pass/fail + category.
    4. Aggregate: `rule_based_pass_rate = mean(pass)`, `kr_en_pass = sum(pass for cat=='kr_en')`.
    5. Optional (gated by `--llm-judge` flag and explicit user approval): call `eval.llm_judge.aggregate(outputs)` -> emits `mean`, `std`, `lower_95_ci`, `upper_ci`.
    6. Write `eval/results_phase6_run6.json` and `eval/results_phase6_run6.summary.md` (no overwrite of any `results_phase5c*.json`).
  - **NEW** `eval/results_phase6_run6.json` — schema:
    ```json
    {
      "adapter": "train/adapters/run6/final_epoch3",
      "decoding": {"do_sample": false, "max_new_tokens": 1024},
      "n_prompts": 31,
      "rule_based_pass_rate": 0.<X>,
      "kr_en_pass": <0..6>,
      "llm_judge": {"mean": <Y>, "std": <S>, "lower_95_ci": <L>, "upper_ci": <U>, "n_calls": 31, "cost_usd": <C>},
      "per_prompt": [{"prompt_id": ..., "category": ..., "rule_pass": bool, "llm_score": float}]
    }
    ```
  - **NEW** `eval/results_phase6_run6.summary.md` — human-readable AC verdict (AC-1 PASS/MISS table).
- **Run plan**:
  1. **Greedy decode** primary AC-1 measurement (Q3 resolved: greedy, `do_sample=False`, consistent with run5 evaluation protocol).
  2. Sample (top_p=0.9, temp=0.7) — secondary, for variance characterization, not gating.
  3. LLM judge on greedy outputs only (~31 calls × ≤ $0.013 ≈ $0.40, well below cap).
- **AC-1 gates** (all three must PASS):
  - `rule_based_pass_rate >= 0.80` on 31 OOD (greedy).
  - `llm_judge.lower_95_ci >= 6.5` (95 % CI lower bound — Critic #2; Phase 5a precedent).
  - `kr_en_pass >= 4`.
- **Branch logic**:
  - **PASS** → proceed to Phase 4b.
  - **MISS** → enter **Phase 3.5** (decoding sweep). Allowed knobs: temperature {0.0, 0.3, 0.7}, max_new_tokens {1024, 1536}, repair-policy strict-vs-lenient. **Not allowed**: retraining, model swap. Budget: 1 wall-day. If still MISS, **STOP** and surface escalation:
    - Default escalation: Option C (DPO smoke on run5 outputs).
    - Option B (7B QLoRA) escalation only if Phase 0 GPU probe verdict was OK.
    - Do NOT proceed to Phase 4b/5 on a sub-AC model.
- **Acceptance**:
  - [ ] `eval/run_phase6.py` exists, importable, has `--llm-judge` flag.
  - [ ] `eval/results_phase6_run6.json` contains all four top-level keys: `rule_based_pass_rate`, `kr_en_pass`, `llm_judge.lower_95_ci`, `per_prompt`.
  - [ ] AC-1 verdict explicit in `results_phase6_run6.summary.md` against the three r2 gates.
  - [ ] No overwrite of `results_phase5c*.json`.
  - [ ] Single commit: `feat(eval): v2 phase3 AC-1 <PASS|MISS> (rule=<X>%, llm_lci=<Y>, kr_en=<Z>/6)`.

---

### Phase 4a — FastAPI scaffold + tests on stub backend (≤1 day, $0) — **runs in PARALLEL with Phases 1+2**

**Goal**: build the HTTP shell against a stub/recorded backend so that, when run6 finishes, only adapter wiring + smoke remains. **No demo released.** (Critic #7.)

- **Files modified/created**:
  - **MOD** `pyproject.toml` — new optional group:
    ```
    api = ["fastapi>=0.110", "uvicorn[standard]>=0.27", "pydantic>=2.5"]
    ```
  - **NEW** `claude_text2traj/api/__init__.py`
  - **NEW** `claude_text2traj/api/server.py` — FastAPI app:
    - `from contextlib import asynccontextmanager` + `from fastapi.concurrency import run_in_threadpool`.
    - **Lifespan** (Architect #4):
      ```python
      @asynccontextmanager
      async def lifespan(app: FastAPI):
          # Eager-load the singleton LocalBackend BEFORE any request is served.
          adapter_path = os.environ.get("T2T_ADAPTER_PATH")
          if adapter_path:
              backend = LocalBackend(adapter_path=adapter_path)
              backend.load()  # blocking model load at startup
              app.state.backend = backend
          else:
              app.state.backend = None
          yield
          # No teardown needed (process exit releases CUDA).
      app = FastAPI(lifespan=lifespan)
      ```
    - **Env vars**: Server reads `T2T_BASE_MODEL_ID` env var (default: `Qwen/Qwen2.5-3B-Instruct`) to ensure run6 adapter binds correctly.
    - **Threadpool offload** for the route (Architect #4):
      ```python
      @app.post("/generate")
      async def generate(req: GenerateRequest):
          if app.state.backend is None:
              raise HTTPException(503, "Backend not initialized (T2T_ADAPTER_PATH unset).")
          sources = await run_in_threadpool(
              app.state.backend.generate_sources, req.text,
              max_new_tokens=req.max_new_tokens, do_sample=req.do_sample,
          )
          return {"sources": sources}
      ```
    - Response 200: `{"sources": [...]}` (existing v1 schema).
    - Response 400: validation error JSON (Pydantic-driven).
    - Response 503: backend not initialized (cold start / env unset).
  - **NEW** `claude_text2traj/api/schemas.py` — Pydantic v2 models:
    - `GenerateRequest`: `text: constr(min_length=1, max_length=4000)`, `max_new_tokens: int = 1024`, `do_sample: bool = False`.
  - **NEW** `tests/test_api.py` — FastAPI `TestClient`, **stub backend** injected via `app.state.backend = MagicMock(...)`:
    - 200 happy path (mocked backend returns canned sources).
    - 400 on empty text.
    - 400 on text > 4000 chars.
    - 503 when adapter env unset.
    - **Threadpool sanity**: route handler is `async def`, mock is sync — confirms no event-loop block.
- **Acceptance (Phase 4a)**:
  - [ ] `uvicorn claude_text2traj.api.server:app --port 8765` starts cleanly with `T2T_ADAPTER_PATH` unset (returns 503 on POST) and with a stub adapter env (returns 200 via mock).
  - [ ] POST /generate with stub adapter returns valid trajectory JSON (200). `T2T_ADAPTER_PATH` unset returns 503.
  - [ ] `pytest -m 'not live' tests/test_api.py` green (no GPU).
  - [ ] No demo authorization / no README "Run the demo" block yet.
  - [ ] Single commit: `feat(api): v2 phase4a FastAPI scaffold + lifespan + threadpool (stub backend)`.

---

### Phase 4b — Smoke test with run6 + AC-2 verification + demo authorization (≤2 h, $0)

**Goal**: wire the real `LocalBackend` with the run6 adapter, verify AC-2 first-request warm latency, authorize the demo.

- **Files modified/created**:
  - **MOD** `claude_text2traj/api/server.py` — no logic changes if Phase 4a is correct; only confirm `T2T_ADAPTER_PATH=train/adapters/run6/final_epoch3` works end-to-end.
  - **NEW** `docs/v2_phase4b_curl_transcript.md` — capture `time curl -X POST localhost:8765/generate -d '{"text":"thunder rolls in"}'`. The model is **already loaded** by lifespan (this is "warm" first-request latency, not cold-start).
- **Acceptance (AC-2)**:
  - [ ] `uvicorn ... --port 8765` startup completes (lifespan finishes model load) before any client call.
  - [ ] Warm first-request latency on `curl POST /generate` <= **30 s** (recorded in transcript).
  - [ ] Validation error path: `curl -d '{"text":""}'` returns HTTP 400 JSON.
  - [ ] `pytest -m 'not live' tests/test_api.py` still green.
  - [ ] Demo authorization recorded (commit message): `feat(api): v2 phase4b smoke <AC-2 PASS> (warm_first=<Ns>)`.

---

### Phase 5 — Static Web UI demo (≤4 h, $0)

**Goal**: localhost-only HTML page that POSTs to `/generate` and renders the JSON.

- **Files modified/created**:
  - **NEW** `claude_text2traj/api/static/index.html` — single page:
    - `<textarea>` for prompt.
    - `<button>` "Generate" -> `fetch('/generate', {method:'POST', body: JSON.stringify({text})})`.
    - `<pre>` JSON output with syntax-friendly indent.
    - Optional: small SVG sketch of az/dist polar projection (deferred if time; tracked as Q5).
  - **MOD** `claude_text2traj/api/server.py` — mount `StaticFiles(directory=".../static", html=True)` at `/`.
  - **NEW** `tests/test_api_static.py` — TestClient `GET /` returns HTML containing `<textarea>` and the word "Generate".
- **Acceptance (AC-3)**:
  - [ ] `http://localhost:8765/` renders the UI.
  - [ ] Manual smoke: typing a prompt -> seeing JSON in the `<pre>` block within <= 30 s.
  - [ ] `pytest -m 'not live' tests/test_api_static.py` green.
  - [ ] Single commit: `feat(api): v2 phase5 static web UI demo`.

---

### Phase 6 — Regression sweep + v2 closure (≤2 h, $0)

**Goal**: prove AC-4 and freeze v2.

- **Files modified/created**:
  - **NEW** `docs/v2_closure_2026-05-XX.md` — final report:
    - run5 vs run6 table (rule, LLM lower_95_ci, kr_en, latency).
    - HTTP API + UI screenshot or `curl` transcript.
    - Phase 0 GPU probe verdict + active escape valve.
    - Phase 0.5 tripwire outcome.
    - Open Questions resolved/deferred status.
  - **MOD** `README.md` — add "Run the demo" 5-line block: install `pip install -e ".[distill,api]"`, set `T2T_ADAPTER_PATH=train/adapters/run6/final_epoch3`, `uvicorn ...`, open `localhost:8765`.
  - **MOD** `.omc/plans/claude-text2traj-v2-plan.md` — Changelog entry.
- **Acceptance (AC-4)**:
  - [ ] `pytest -m 'not live'` — full suite green; new tests counted.
  - [ ] AC-1, AC-2, AC-3, AC-4 all checked in closure doc.
  - [ ] Single commit: `docs(v2): close v2 (AC-1=<X>, AC-2/3 demo live)`.

---

## 7. Risks & Mitigations

| | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | run6 also misses 80 % (data scale insufficient) | MED | HIGH | Phase 0.5 mid-train tripwire halts early-doomed runs; Phase 3.5 decoding sweep on real misses; if still miss, escalate to Option C (DPO) — Option B only if Phase 0 GPU probe authorized. Do **not** ship UI on sub-AC model. |
| R2 | Synthesis cost overrun ($20 cap) | LOW-MED | LOW | Hard cap in `--max-cost-usd`; rare-first priority order (kr_en > edge > poetic > long > metaphor); partial-set acceptance bar (kr_en≥500, edge≥300, poetic≥350) else pause for user. |
| R3 | Quality filter >= 7.0 collapses kept-ratio for edge/poetic | MED | MED | Per-category pre-recorded filter (edge/poetic 6.5) — no dry-run gate, just lower threshold by spec. |
| R4 | LLM judge 31× rate-limit / 5xx | LOW | LOW | Existing cache (`eval/cache_llm_judge.jsonl`) + retry with backoff. Re-runnable. |
| R5 | FastAPI swallows GPU singleton across requests under concurrency | LOW | MED | Single-worker uvicorn + `run_in_threadpool` keeps event loop free; `asyncio.Lock` around generate if needed. Document "demo only, not multi-tenant" in README. |
| R6 | run6 overwrites run5 adapter or results | LOW | MED | Strict path discipline (`adapters/run6/` not `adapters/`); separate result file (`results_phase6_run6.json`); `eval/run_phase6.py` refuses to overwrite an existing result file. |
| R7 | Web UI exposes localhost to LAN unintentionally | LOW | MED | uvicorn default `127.0.0.1`; docs explicit; no `--host 0.0.0.0` recommended. |
| R8 | Pydantic v1/v2 mismatch with existing deps | LOW | LOW | Pin `pydantic>=2.5` in new `api` extra; isolated from core deps. |
| R9 | First-request warm latency > 30 s after lifespan load | LOW-MED | MED | Lower default `max_new_tokens` to 768 if measured; record in Phase 4b transcript; do not ship Phase 5 until AC-2 PASS. |
| R10 | Phase 0 GPU probe says 7B is feasible but it actually OOMs under LoRA + grad ckpt | LOW | LOW (decision-only) | Probe explicitly tests *load only*. Plan continues to default to Option C (DPO) as the active escape valve; B remains "possible," not "endorsed." |

## 8. Pre-mortem (3 scenarios, SHORT mode)

1. **Phase 1 cost cap hit early on kr_en + edge** -> rare-first priority leaves metaphor/long under target. -> partial-set policy: ship if kr_en≥500, edge≥300, poetic≥350; else pause for user (resolves Q2 default).
2. **Phase 2 mid-train tripwire fires (rule_based < 73 % on 50-prompt slice at ~1500 records)** -> halt run6, switch to Option C (DPO smoke on run5 outputs). Document in `docs/v2_option_c_dpo_smoke.md`. AC-1 retry under DPO; if still miss, hand back to user.
3. **Phase 4b warm first-request latency > 30 s** -> lower default `max_new_tokens` to 768 in API; if still > 30 s, document AC-2 MISS and pause Phase 5 until resolved.

## 9. ADR — v2 decisions of record

- **Decision**: Option A — data scale-up to 3000+ + run6 (3B, same hyperparameters as run5) + thin FastAPI (with lifespan + threadpool) + static HTML UI. Out of scope: Option B (7B), Option D (ship-on-72.4 %), Option E (full webapp). Option C (DPO) is the active escape valve, promoted from "deferred" to "armed" by Phase 0 GPU probe + Phase 0.5 tripwire.
- **Drivers**: D1 (single-variable isolation), D2 (category imbalance is dominant signal), D3 (demo credibility threshold), D4 (research-tool surface), D5 (offline default), D6 (cache-warm async server design).
- **Alternatives considered**:
  - Option B (7B QLoRA): GPU-marginal on 11 GB; Phase 0 probe gates whether B is even on the table for Phase 3.5 escalation.
  - Option C (DPO/ORPO): promoted to active escape valve in r2 because (a) it has smaller blast radius than 7B on this GPU, (b) preference data already exists in LLM judge cache.
  - Option D (ship-on-72.4 %): violates Principles 1+3, D3.
  - Option E (full webapp): violates Principle 5, D4.
- **Why chosen**: data scale + rebalance is the cleanest single-variable delta; HTTP/UI are thin wrappers (Phase 4a parallelizable to Phase 1+2 cuts wall time) and only the demo authorization (Phase 4b) waits on AC-1 PASS — guarding demo credibility without idling on GPU.
- **Consequences**:
  - +$20 max API cost, +8 h GPU, +1 day UI work, +regression sweep.
  - Phase 0 adds ≤30 min GPU probe and a docs-only escape-valve declaration.
  - Phase 0.5 adds one mid-train pause + 50-prompt eval (~5 min wall).
  - Phase 4a runs in parallel with Phase 1+2 — wall-time savings ≈ 1 day.
  - run5 adapter remains as comparison baseline; run6 produced separately.
  - New optional dep group `api` keeps core deps untouched.
  - Web UI is intentionally minimal; rich UX deferred to v2.x.
  - Phase 3 may halt the train if AC-1 misses — prevents shipping a sub-AC demo.
  - `train_data_v3.jsonl` is a strict superset of `train_data_v2.jsonl` (no record drops).
- **Follow-ups**:
  - AC-1 PASS -> close v2; open v2.1 (richer UI, OSC live preview) or v3 (VST/Reaper).
  - AC-1 MISS even after Phase 3.5 -> Option C DPO becomes the next ralplan input (Option B only if Phase 0 probe authorized).
  - All Open Questions in §10 resolved or explicitly deferred in closure doc.

## 10. Open Questions (mirrored to `.omc/plans/open-questions.md`)

1. **Q1 — Per-category quality filter values**. **r2 RESOLVED**: edge/poetic 6.5, others 7.0, by spec (no dry-run gate). *Why it matters*: starvation in low-mean categories silently re-creates v1 imbalance.
2. **Q2 — Synthesis $20 cap behaviour on overrun**. **r2 PARTIAL RESOLUTION**: ship partial set automatically iff kr_en≥500 AND edge≥300 AND poetic≥350; else pause for user. Closes the auto-mode default; user can still override.
3. **Q3 — Decoding policy for AC-1 verdict**. **r2 RESOLVED**: greedy only (`do_sample=False`), consistent with run5 evaluation protocol. Sample (top_p=0.9, temp=0.7) is reported as variance characterization, not gating. *Why it matters*: determinism for AC verdict + apples-to-apples vs run5.
4. **Q4 — API auth / host binding**. Confirm `127.0.0.1` only, no token, no CORS — research demo only. *Why it matters*: even unintentional LAN exposure of an LLM endpoint is a footgun. (Still open; will be resolved in Phase 4a docs.)
5. **Q5 — UI rendering depth**. JSON-only (current plan) vs add SVG polar sketch in Phase 5? *Why it matters*: SVG adds ~2 h; demo credibility benefit non-zero but not gating. (Still open; default JSON-only.)

## 11. Test Criteria summary

| AC | Verified by | Evidence file |
|---|---|---|
| AC-1 rule >= 80 % (greedy) | `eval/run_phase6.py` on run6 adapter | `eval/results_phase6_run6.json` (`rule_based_pass_rate` field) |
| AC-1 LLM `lower_95_ci >= 6.5` | `eval/run_phase6.py --llm-judge` (calls `eval/llm_judge.py`) | `eval/results_phase6_run6.json` (`llm_judge.lower_95_ci` field) |
| AC-1 kr_en >= 4/6 | `eval/run_phase6.py` | `eval/results_phase6_run6.json` (`kr_en_pass` field) |
| AC-2 warm first-request <= 30 s, 400 on validation | `tests/test_api.py` + manual `curl` after lifespan startup | Test green + `docs/v2_phase4b_curl_transcript.md` |
| AC-3 UI accessible | `tests/test_api_static.py` + manual browser | Test green + screenshot in closure |
| AC-4 regression | `pytest -m 'not live'` after every phase | CI / local run logs |

## 12. Changelog

- 2026-05-02 — Initial v2 plan drafted post deep-interview (ambiguity 15.25 %). Option A chosen via RALPLAN-DR. Scope freeze: HTTP API + Web UI included; VST / Reaper OSC v3.
- 2026-05-02 — **r4**. Phase 1 deviation logged: actual `train_data_v3.jsonl` reached 1488 records (target 3000+), partial-set bar (kr_en≥500, edge≥300, poetic≥350) all missed. User explicitly approved proceeding to Phase 2 with Phase 0.5 tripwire as safety net (run5 was 795→72.4%, +87% data is single-variable delta). On tripwire MISS or AC-1 MISS, escalate via Option C (DPO) or seed expansion + Phase 1 redo.
- 2026-05-04 — **r5**. Phase 3 + Phase 3.5 closed; AC-1 MISSED both passes; escalation surfaced.
  - Phase 3 baseline (greedy n=1024, lenient OFF): rule_pass=0.645 (20/31), kr_en=4/6, llm_lci=5.235. AC-1 MISS.
  - Phase 3.5 sweep #1 (sample t=0.3 n=1024): regression to 3/11 — killed early; sampling not the right knob for this adapter.
  - Phase 3.5 sweep #2 (greedy n=1536, lenient OFF): rule_pass=0.677 (21/31, +1 from edge-05 long-output recovery).
  - Phase 3.5 sweep #3 (greedy n=1536 + repair-policy lenient, commit `8272d13`): **rule_pass=0.774 (24/31), kr_en=5/6, llm_lci=5.472**. Recovered all 4 ERROR prompts via `_strip_non_ascii_outside_strings` + `_strip_stranded_empty_collections`. AC-1 MISS — off by 6.5pp on rule, 1.03 on llm_lci.
  - Bottleneck: metaphor 5/8 (LLM=0–2 on the 3 fails — fundamental coherence gap, not parse).
  - Per plan §6 Phase 3 branch logic: STOP Phase 3.5; surface Option C (DPO smoke on run5 outputs) escalation. Do not proceed to Phase 4b/5/6 on sub-AC adapter.
  - Closure doc: `docs/v2_phase3_5_decoding_repair_sweep.md`.
- 2026-05-04 — **r6**. Phase 4 §1 (data hygiene) closed; root cause re-diagnosed; targeted strict-filter applied.
  - Re-diagnostic finding: `eval/run_synth.py:107` reads `tests/fixtures/ood_prompts.json` directly as the synthesis seed pool. **25 of 31 OOD prompts are also training seeds.** Held-out (6) pass-rate 4/6 (66.7%); contaminated (25) pass-rate 20/25 (80.0%). The "OOD eval" is not OOD — it measures memorization quality on 25 in-distribution prompts.
  - Per-RC breakdown of 5 contaminated-fail prompts:
    - meta-07: 68 labels avg `count_in_band=1.51/2.0` — labels themselves violate `min_keyframes=3` spec. Model learned the violation. **(RC1: label-spec mismatch)**
    - meta-08: 66 labels avg `count_in_band=1.82` and `az_range std=2.23` — labels disagree on direction; model collapses to static center. **(RC2: label disagreement)**
    - kren-01: model produces `az: -π → +π` (judge correctly flags wrap confusion, structural_validity=0). LLM judge=9.0. Labels are spec-clean (avg 4.3 kf). **(RC3: model wrap drift)**
    - poet-03: 11 labels (all 1-keyframe static, spec-correct), model overgeneralizes to multi-keyframe. **(RC4: undertraining on rare static class)**
    - edge-03: 21 labels with `az_range std=1.88`, high disagreement. **(RC2)**
  - Step 1 fix (commit `c043b11`): `eval/dedup_train_data.py` strict per-criterion filter — drop labels with `structural_validity<2.0` OR `count_in_band<2.0`, plus per-seed top-K cap (50). `train_data_v3.jsonl` (1488) → `train_data_v4.jsonl` (1008). meta-07: 68→29, meta-08: 66→27, edge-03: 21→16. judge_total≥7.0 was the leaky gate (sum of 5 criteria); per-criterion gate now closes it.
  - Step 2 finding: edge synth Phase 1 fail-rate (91/120 = 76%) was **API credit exhaustion**, not a code bug. Synthesizer is healthy.
  - Step 3 (live API re-synthesis) deferred — run7 results will determine targeted top-up needs.
  - Step 4 (run7 GPU train) **blocked**: GPU0/1 each have only ~4.5 GB free (other tenant: esshin's ML jobs running on cuda:0/1 since 2026-05-04 13:56). Need ~9 GB free. Held pending GPU release or user override.
  - Tests: 288 passed, 1 skipped throughout.
- 2026-05-05 — **r7**. Phase 4 §4 closed; run7-A (v4 strict, 1008 records) and run7-D (v5 strict + 90 manual seeds, 1098 records) both ran. AC-1 MISSED on both; held-out (R1) gate first PASS on run7-D.
  - run7-A: rule_pass=0.742 (23/31), kr_en=3/6, llm_lci=4.484, held_out=5/8.
  - run7-D: rule_pass=0.742 (23/31), kr_en=3/6, llm_lci=4.413, **held_out=6/8 (PASS)**. Recovers edge-04 (held-out: 3→10) and long-02 (held-out: 7→9) vs run7-A; introduces long-04 regression (9→5).
  - Strict filter (v4) had **mixed sign**: lifted meta-08 (4→9, RC1 fix confirmed) but caused kr_en collapse — kren-04 (10→3), kren-05 (9→6), kren-06 (9→3) — because per-seed cap=50 cut clean kr_en data from 358→250 records. Net rule_pass tied with run6 at 0.742 vs 0.774; lost 3.2pp.
  - Manual-seed top-up (v5: poet-03 +30, meta-07 +30, meta-08 +30) showed **no movement on targeted prompts**: meta-07 stuck at 2 (RC1 unfixed by data alone), poet-03 stuck at 2 (41 records still under-supplied for static/multi-keyframe distinction). Only redundant on meta-08 which v4 strict already fixed.
  - Persistent failure cluster (5 prompts, all three runs): meta-05 (held-out), meta-07 (RC1), poet-03 (RC4), kren-01 (RC3 wrap collapse), edge-03 (RC2). Rule-judge audit warranted on at least kren-01 (LLM=9.0 vs rule=0 at run6 — possible wrap-margin overstrict).
  - Closure doc: `docs/v2_phase4_section4_run7-D_closure.md`.
  - Per plan §6 escalation logic: AC-1 MISS after data-only deltas (v3 → v4 → v5) — surface ralplan over E1 (kr_en restoration v6), E2 (DPO smoke, ADR-armed escape valve), E3 (AC-1 redefinition on R1 held-out), E4 (rule-judge audit). Recommended: E4 first, then E1 or E2 conditional on E4 outcome.
- 2026-05-05 — **r8**. RALPLAN-DR consensus complete (Planner → Architect → Critic → orchestrator); plan synthesized with statistical-honesty corrections.
  - Critic ITERATE: 5 of 7 fixes validated, 2 invalidated by direct evidence (kren-01 run6_lenient has rule=0/LLM=9.0 disagreement; count_in_band stacking false because spec is min_kf=2 not min_kf=4 — Critic looked at wrong prompt). Invalidation traces in `docs/v2_phase4_section5_ralplan.md` §"Critic verdicts invalidated".
  - Direct re-judge probe on 5 persistent fails revealed **3 distinct failure modes (not 5 RCs)**:
    - A. Single-keyframe collapse (meta-05, meta-07, edge-03 — 3/5): model outputs 1 kf regardless of spec min.
    - B. Multi-keyframe overshoot on static spec (poet-03 — 1/5): spec=1 kf, output=3.
    - C. Wrap-jump structural fail (kren-01 — 1/5): output `-π → +π` is genuinely degenerate per `binaural.py:23` convention; rule judge correct.
  - Strategic implication: dominant mode A is unlikely curable by per-seed cap raise (E1) or rule-judge changes (E4). Shifts weight toward E3 (R1 redefinition + held-out expansion) earlier in the sequence.
  - Final consensus sequence: Step 1 (E4-dry + E3-draft parallel, ~1.5h offline, $0) → Step 2 (judge_v2 + retro-recompute, conditional) → Step 3 (E1 `--per-seed-cap 0` global, conditional, ~5h GPU) → Step 4 (E3 + held-out expansion, conditional, ~$3 synth) → Step 5 (E2 DPO infra-only, conditional). Statistical gate throughout: Wilson lower 95% CI ≥ 0.65 on rule_pass.
  - r6 ADR Option C re-armed as conditional infra-only smoke under Step 5; not as AC closer on n=97 prefs.
  - Plan doc: `docs/v2_phase4_section5_ralplan.md`. Step 1a/1b cleared for autonomous offline execution per project memory directive.
- 2026-05-06 — **r9**. Phase 4 §5 Step 1 (E4-dry + E3-draft) executed offline.
  - **Step 1a (judge audit, `docs/v2_phase4_section5_judge_audit.md`)**: re-judged 5 persistent fails on run7-D — **0 reproducible rule-judge defects**. Verdicts: meta-05/meta-07/edge-03 = pure model-fail (single-keyframe collapse); poet-03 = label-question (rule strictly correct under spec; LLM accepts metaphorical "weaving"); kren-01 = model+LLM-judge bug (rule wrap-gate correct per `binaural.py:23` convention). All `judge_v2_proposed_change=NO_CHANGE`.
  - **Step 1b (R1 power analysis, `docs/v2_ac1_redefinition_draft.md`)**: current R1 (n=8) Wilson CI [0.41, 0.93] is statistically silent. To distinguish 0.65 vs 0.85 at Wilson lower ≥ 0.65, **n=28 minimum** required. Proposed R1' (n=28) = current R1(8) + 20 new held-out (6 poet + 6 meta + 4 kr_en + 4 edge). AC-1' gate: `rule_pass ≥ 24/28 (= 0.857) AND Wilson lower ≥ 0.65`. Cost ~$3 synth, ~2h.
  - **Step 1 gate routing recommendation**: Step 4 (E3 + held-out expansion) — judge_v2 (Step 2) yields no AC movement at 0 defects; dominant model bug (single-kf collapse, 3/5 fails) not addressed by E1 or E4. **User signoff required at this gate** (ralplan: "do not auto-fall-through"). Step 3 (E1 GPU lever) remains user-veto alternative.
  - Tests: 278 passed / 2 skipped / 0 failed.
- 2026-05-06 — **r10**. Phase 4 §5 Step 4 (E3) executed. **AC-1' MISSED on all 3 adapters.**
  - User selected Option A (Step 4 E3) at Step 1 gate. R1' (n=28) = R1(8) + 20 hand-authored held-out prompts (`tests/fixtures/ood_prompts_r1_expansion.json`); split poet 6 + meta 6 + kr_en 4 + edge 4. `eval/run_phase6.py` extended with `--fixture-path`. Eval pipeline `eval/run_r1prime.sh` runs each adapter offline.
  - **All three adapters score 16/28 = 0.571** on R1' (Wilson 95% CI [0.391, 0.735]). AC-1' gate (≥24/28 ∧ Wilson lower ≥0.65) FAILS decisively for all.
  - Contamination gap on the original 31-prompt eval = **17 pp** (run7-D dropped from 0.742 to 0.571). Confirms Step 1b draft thesis: original AC-1 was measuring memorization more than generalization.
  - **Data-side levers exhausted**: run6 → run7-A → run7-D varied data composition across ~2 GPU-days yet identical R1' result. Strong evidence that E1 (Step 3, ~5h GPU) will not move the held-out ceiling. Dominant failure mode confirmed: single-keyframe collapse on multi-kf trajectory specs (4 of 9 distinct R1' fails, consistent across all 3 adapters).
  - Per-prompt highlights: v4 strict caused new held-out regressions (poet-04, meta-01); model refusal observed on r1exp-meta-03 ("hope receding like a tide") for run7-A/D; r1exp-kren-01 (kr_en approach prompt) failed identically across all 3.
  - Closure doc: `docs/v2_ac1_redefinition_final.md`. Aggregate JSON: `eval/results_phase6_r1prime_summary.json`.
  - **User decision required** at this gate. Recommended **Option E (hybrid)**: (1) ship R1' as canonical eval, (2) Step 5 (E2 DPO smoke, ~3h GPU + 200-400 LOC) as last-mile, (3) plan v3 around 7B backbone. Alternatives surfaced: A=DPO-only, B=Step 3 E1 (predicted not to move), C=7B promotion, D=accept lower bar.
  - Tests: 288 passed / 1 skipped / 0 failed.
- 2026-05-06 — **r11**. Architect + Critic synthesis at Phase 4 §5 closure gate. Option E **rejected**, replaced with **Option E' (revised hybrid)**.
  - **Three load-bearing claims in Option E failed adversarial review**:
    1. **"97 cached preference pairs" do not exist as pairs.** `eval/cache_llm_judge.jsonl` is 97 LLM-judge *score* entries (single-output rationales, hash-keyed) — zero `chosen`/`rejected` tuples. No DPO infra exists in repo (`find ... -iname '*pref*' -o -iname '*dpo*'` empty). Step 5/E2 200-400 LOC estimate excludes pair construction; cost is fictional.
    2. **"v3 around 7B" reverses Phase 0 evidence.** `docs/v2_phase0_gpu_probe.md:7-29` recorded 7B 4-bit nf4 OOM at peak 10.71/10.75 GiB on RTX 2080 Ti for *load-only*. Plan §0 already DEFERRED 7B; Option E re-armed it without new hardware probe.
    3. **"Data-side levers exhausted" hides per-prompt v4-strict regressions.** Per-prompt table (`docs/v2_ac1_redefinition_final.md:62-78`) shows v4 strict caused NEW held-out fails: poet-04 (run6 10 ✅ → run7-A/D 2 ❌), meta-01 (7 ✅ → 3 ❌), meta-03 (run7-A/D refusal ERR vs run6 9 ✅). v4 strict is *negative causal channel*, not neutral. Aggregate-level "all 16/28" is a wash, not a flatline.
  - **Mechanistic gap unfilled**: dominant fail mode is single-keyframe collapse on multi-kf trajectory specs (4/9 distinct R1exp fails: poet-05, meta-05, meta-06, kren-01). Existing manual_seeds (90 records, poet-03/meta-07/meta-08) targeted *static-spec label noise*, **not** multi-kf trajectory collapse. This lever has never been pulled.
  - **Option E' (adopted)**:
    1. **Step 1 (offline + ~3-5h GPU)** — Author ~150 hand-curated multi-kf trajectory seeds via deterministic generator (`eval/multi_kf_seed_pack.py`, mirroring `manual_seeds.py` pattern). Synthesize `train_data_v6.jsonl` = v5 ∪ pack. Train run9. Eval R1'. **Acceptance gate (prompt-level, not aggregate)**: ≥3 recovery from {poet-04, meta-01, meta-03, poet-05, meta-05, meta-06, kren-01}.
    2. **Step 2 (conditional, ~5h GPU)** — If Step 1 fails the gate: run E1 falsification (run8 with `--per-seed-cap 0` global, no kr_en carve-out). Falsification gate: prompt-level recovery of {poet-04, meta-01, meta-03}.
    3. **Step 3 (drop)** — E2 DPO removed from immediate scope. Re-enter only after a separate ADR scopes (a) alt-output generation, (b) rule-judge-grounded pair construction, (c) DPO training infra.
    4. **Step 4 (defer)** — v3-7B commitment removed. Replaced by future `docs/v3_backbone_adr.md` surveying multi-GPU offload re-probe + ≤4B alternatives (Qwen2.5-MoE, Llama-3.2-3B, Phi-3-mini, etc.) — decoupled from v2 closure.
    5. **Step 5 (audit)** — Before locking R1' as canonical, solicit a third-party blind n=10 slice. Self-eval bias control (R1' was author-authored).
  - Synthesis source: architect memo + critic adversarial memo (parallel agents, READ-ONLY). Both independently flagged the 97-prefs and 7B issues without prompting.
  - Step 1 (offline portion) cleared for autonomous execution. Step 1 GPU portion (run9 SFT) proceeds with user pre-approval logged at this entry. Step 2 GPU portion gated on Step 1 fail.
- 2026-05-06 — **r11 Step 1 closure: FAIL.** Closure doc: `docs/v2_phase4_section5_step1_run9_closure.md`.
  - run9 SFT completed cleanly: `train/adapters/run9/final_epoch3` (468 steps, 3 ep, lr=1e-4, final train/loss 1.63, no divergence).
  - R1' eval (n=20): pass_rate **0.700** (best to date by +15 pp over run6/run7-A's 0.550 and +20 pp over run7-D's 0.500). kr_en still 3/4. Aggregate AC-1 still MISS (≥0.8).
  - **7-prompt gate: 2/7 (≥3 required) → FAIL.** Recovered: meta-01 (3 → 7), meta-03 (err → 9). NOT recovered: poet-04, poet-05, meta-05, meta-06, kren-01.
  - Failure mode: meta-05/06/kren-01 still emit `kf_count=1` (single-keyframe collapse persists despite multi-kf seed pack). The 152 seeds transferred to the v4-strict negative-regression cases (meta-01/03) but did not move the model's single-vs-multi-kf decoding decision on the original collapse prompts. poet-04 emits 5 keyframes (kf-count correct) but direction/magnitude wrong — out of multi-kf lever scope.
  - Half-validation of r11 Critic memo: v4 strict *was* a negative causal channel (meta-01/03 recovery proves it) and the multi-kf lever is real (aggregate +20 pp). But the *specific* seeds authored did not generalize to the genuine collapse prompts.
  - Per Option E' branch policy: **Step 2 (E1 falsification, ~5h GPU) surfaced for user signoff. Auto-launch disallowed.** Recommended: Option A (run Step 2). Alternatives B/C/D documented in closure doc §4.2.
  - Tests: pytest -q rerun this commit.
- 2026-05-07 — **r12 prep**. Phase 4 §5 Step 2 (E1 falsification) **OFFLINE prep complete; SFT GPU-blocked.** Closure prep checkpoint: `docs/v2_phase4_section5_step2_run10_closure.md` (SFT/eval sections marked TBD).
  - User approved Option A (Step 2 single joint-lever run, ~5h GPU). ralplan consensus loop: Planner round-1 → Architect round-1 (6 issues) → Critic round-2 (verdict ITERATE, 7 mechanical patches) → Planner round-2 → Architect round-2 (verdict ITERATE, 1 CRITICAL launcher invocation + 3 minor) → Critic round-3 (verdict ITERATE, **patch 4 = silent v6→v7 union regression caught**, restored Option α composition).
  - Final 4-patch consensus plan: v7 = `dedup(v3, --per-seed-cap 0, --no-kren-carveout) ∪ manual(90) ∪ multi_kf(152)` with single-variable delta vs v6, joint-lever interpretive limit per `:501`, prompt-level 7-gate primary + Wilson LCB secondary diagnostic.
  - **v7 corpus** assembled offline: `eval/train_data_v7_dedup.jsonl` (1319 records, +311 vs v4 strict 1008; `--per-seed-cap 0` unlocks +257 capped records, `--no-kren-carveout` unlocks +54 wrap-margin records). v7 union = 1319+90+152 = **1561 records** (+311 vs v6=1250). TRUE-dup `(seed_id, prompt, assistant)` tuples = 135 (multi_kf/manual ↔ dedup natural overlap, learning noise scale).
  - kr_en lateral per-seed delta vs v4: kren-01 50→72 (+22), kren-03 50→70 (+20), kren-04/05/06 each +4. Total kr_en lateral records gained = 54.
  - **GPU-blocked**: 2× 1h polling rounds for ≥9000 MiB free (per Critic round-2 anti-OOM gate). Round 1: GPU0 7891→7886 MiB stable. Round 2: GPU0 dropped to 2799 MiB (other tenant `train_muq_qddetr_global_removal.py` PIDs 886908/887696 jumped from 2998→8090 MiB each, likely next training phase). User decision 2026-05-07: ship offline prep as separate commit; Step 4 SFT auto-resume next session per project memory directive.
  - Stale PIDs cleaned: `.omc/state/run7-{A,D}{,_pipeline}.pid`.
  - WIP `--no-kren-carveout` flag in `eval/dedup_train_data.py:55-104,112-122,149-150,190` shipped in this commit (was uncommitted at session start; user-approved bundling re-scoped to "prep commit" since SFT deferred).
  - Tests: pytest -q = 288 passed / 1 skipped / 0 failed (no regression from carveout flag).
  - **Next session auto-resume**: poll GPU0/1 ≥9000 MiB → `CUDA_VISIBLE_DEVICES=<n> bash train/run7_launch_single.sh run10 eval/train_data_v7.jsonl` → `bash eval/run_r1prime_run9.sh run10` → fill closure doc §1.2/§1.3/§2/§3/§3.1/§4 → r12 final entry + bundled commit.
- 2026-05-10 — **r12 final: Phase 4 §5 Step 2 (E1) closure: AC-1' MISS, H-Step2 supported.** Closure doc: `docs/v2_phase4_section5_step2_run10_closure.md`.
  - **run10 SFT** completed offline 2026-05-09 (W&B `paik402/claude-text2traj/runs/5emsim6e`, final_global_step=585, train/loss=1.39234 < run9's 1.63135 endpoint, no divergence). Step-50 train/loss=3.2254 off [1.30,2.50] band — adjudicated as dataset-shift transient (R3 default stance), comparability holds.
  - **R1' eval** (n=20, May 10): pass_rate **0.600 (12/20)** — REGRESSED -10pp vs run9's 0.700; Wilson LCB exact = 0.387 < row-1 floor 0.50; kr_en held 3/4. **7-prompt gate: 2/7 (≥3 required) → FAIL.** Recovered = {meta-01, meta-03} both carry-overs; zero new recoveries.
  - **5 unrecovered prompts movement**: zero — 3 single-kf-collapse cases (meta-05/meta-06/kren-01) all still kf_count=1; poet-04 kf_count 5→4 trivially shifted but rule_score still 2.0 (direction error); poet-05 unchanged. Joint policy `(--per-seed-cap 0) ∧ (¬kr_en carve-out)` did NOT unlock single-kf collapse and did NOT move kr_en aggregate despite +22 lateral records on `ood-kren-01`.
  - **Net negative**: two non-gate prompts regressed (poet-03 10→3, meta-04 6→2), confirming H-Step2 beyond a null result — the joint relaxation actively degraded held-out behavior on previously-passing cases.
  - **Verdict per matrix row-3**: AC-1' MISS, H-Step2 supported. Step 3 routes to **model-side track** — first experiment LoRA rank ↑ from r=8 to r=32 on v6 (single-variable capacity delta from run9). Falsification path documented in closure §3.1 (c).
  - **Forbidden generalization**: per AC-Plan-4 / R6, the verdict string "data-side exhausted" is intentionally avoided — Step 2 only falsified the joint policy `(cap=0 ∧ ¬kren-carveout)`, not the broader data-side hypothesis space.
  - **Open questions** appended to `.omc/plans/open-questions.md`: kren-01 recoverability by data alone; poet-03/meta-04 regression knob attribution (Option B re-entry candidate); step-50 band staleness; LoRA falsification scope before backbone ADR.
  - **New artifacts**: `eval/parse_kf_count.py` (helper, plan task 2.5), `eval/env_run10_r1exp.txt` (env pin, task 1.5), `eval/results_phase6_run10_r1exp.{json,summary.md}`.
  - Tests: `pytest -m 'not live'` = **288 passed, 1 skipped** (no regression).
  - Stale `.omc/state/run10.pid` removed in this commit.
  - **ralplan consensus**: round-1 Planner → Architect ITERATE (7-item punch) → r2 Planner → Critic ITERATE (1 CRITICAL `pytest=288 vs actual 279` + 3 MAJOR + 1 MINOR + 3 P-tests) → r3 Planner → Architect APPROVE → Critic APPROVE. Consensus reached at iteration 2/5.
- 2026-05-02 — **r2**. Architect + Critic findings applied:
  - **Critical #1**: Phase 3 now creates new `eval/run_phase6.py` (not reuse `run_phase5c.py`) which emits `rule_based_pass_rate`, `llm_judge.lower_95_ci`, `kr_en_pass` in `eval/results_phase6_run6.json`. Schema documented inline.
  - **Critical #2**: AC-1 LLM gate changed from `mean >= 7.0` (non-discriminator vs run5's 7.276) to `lower_95_CI >= 6.5` (Phase 5a precedent). Field name `llm_judge.lower_95_ci`.
  - **Critical #3**: Removed mention of non-existent `--target-distribution` flag in `eval/run_synth.py`. Synthesis is N separate `--category` invocations using existing `--limit-per-category`. `eval/make_train_data.py` reads `_provenance.category`.
  - **Major #4**: Phase 4 spec now explicitly includes `@asynccontextmanager lifespan` (eager backend load at server startup) and `await run_in_threadpool(backend.generate_sources, ...)` inside the async route. AC-2 reframed as warm first-request latency ≤ 30 s.
  - **Major #5**: Phase 0 adds ≤30 min GPU memory probe for Qwen2.5-7B 4-bit on RTX 2080 Ti. If OOM, escape valve becomes Option C (DPO on run5 outputs), not Option B (7B). Recorded in `docs/v2_phase0_gpu_probe.md`.
  - **Major #7**: Phase 4 split into 4a (FastAPI scaffold + tests with stub backend, runs PARALLEL to Phase 1+2; no demo) and 4b (smoke on run6 adapter, AC-2 verification, demo authorization; runs AFTER Phase 3 PASS).
  - **Major #8**: Phase 1 synthesis priority order documented as rare-first `kr_en > edge > poetic > long > metaphor`. Cost-cap-hit policy: accept partial iff kr_en≥500 AND edge≥300 AND poetic≥350; else pause for user.
  - **Q3 resolved**: greedy decode (`do_sample=False`) for AC-1 measurement, matching run5.
  - **Phase 0.5 added**: mid-train tripwire at ~1500 records — if rule-based <73 % on 50-prompt slice, halt run6 and escalate to Option C (DPO smoke) instead of completing Phase 2.
  - **Phase 1 superset rule added**: `train_data_v3.jsonl` MUST be a strict superset of `train_data_v2.jsonl` (no drops); enforced by build-script assertion in `make_train_data.py`.
