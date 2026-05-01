# claude_text2traj v1 — DAW-Friendly Spatial Audio Drafter (Roadmap)

> v0 (LLM → keyframe list) is shipped (PRD US-001~US-010, 46/46 offline + live verified).
> v1 turns it into an end-to-end spatial-audio drafting toolkit a musician can take into a DAW.

## Principles
1. **Sparse LLM, dense library** — LLM only emits the *meaningful* keypoints; densification, smoothing, distance DSP, and unwrap all happen in our code (deterministic, cheap, testable).
2. **Backward-compatible *Python API*** — every new schema field is optional and `text_to_traj(text)` keeps its v0 signature/return-shape. Cassette keys deliberately invalidate on `_PROMPT_VERSION` bump (verified by `tests/test_cassette_key.py`); cassette compat is NOT a goal — re-record on bump.
3. **Renderer-agnostic trajectory** — one canonical dense trajectory feeds binaural / FOA / HOA; never re-derive geometry inside renderers.
4. **DAW-first output** — text → automation lanes (OSC/CSV) and multitrack stems, not just one rendered wav. Humans must be able to take over.
5. **Offline by default** — once Phase 5 lands, no API key required at inference time.

## Decision Drivers
- **D1** Robustness on metaphoric / long / OOD prompts (the user's #1 pain).
- **D2** Direct utility for ISMAR / post-ISMAR papers, demos, and listening-test stim generation.
- **D3** ~0 cost at inference time (distill path = no per-call billing).

## Options Considered

| | Option | Verdict |
|---|---|---|
| A | Monolithic — render/export inside `claude_text2traj/` core | ✗ heavy deps (sofa/scipy/python-osc) leak into v0 import path |
| B | Multi-package PyPI split (`claude_text2traj` + `_render` + `_export`) | ✗ overkill for solo research stage |
| **C** | **Modular subpackages in one repo** (`claude_text2traj.dsp`, `.render`, `.export`) with optional extras | ✓ keeps v0 surface clean, isolates heavy deps via `pip install .[render]` etc. |

**ADR** — Option C. Drivers: D1 (extensibility), D2 (timeline), D3 (low ops). Consequences: extras-gated imports; new namespace to document.

## Phases — independent, each shippable on its own

### Phase 1 — Schema v2 (extend, not break)
- `lpf_hz` optional keyframe field (Hz, [20, 24000]).
- multi-source top-level: `{ "sources": [{ "label", "keyframes": [...] }, ...] }` alongside existing `{"keyframes": [...]}`.
- few-shot examples in `backends/claude.py`: add 2 metaphoric prompts ("a soul drifting from the heavens", "thunder rolling in from afar") + 1 multi-source example.
- bump `_PROMPT_VERSION` → "2" (cache/cassette invalidation by design).
- **Acceptance**: v0 callers + v0 cassettes still pass; new `text_to_sources(text) -> list[{label, keyframes}]` works; `lpf_hz` validated (range + finite).

### Phase 2 — Dense pipeline + DSP model
- `claude_text2traj.dsp.densify(keyframes, fps=30) -> np.recarray` — linear-in-time, az-unwrapped interpolation.
- `dsp.distance_to_gain(d, k=1.5, gmin=0.10)` — vid2spatial_v2 final params (memory).
- `dsp.distance_to_lpf(d, fmin=1200, fmax=6000)`.
- `dsp.unwrap_az(arr)` — wraps the np.unwrap+modulo recipe from vid2spatial bug fix (memory: az wrap-around 2026-02-25).
- Asymmetric one-pole smoothing (`attack=0.7s, release=0.2s` defaults from memory).
- Optional micro-jitter for OOD prompts that imply texture ("trembling", "drifting").
- **Acceptance** (numeric): (a) az linear-interpolation error < 0.5° vs analytical reference at 30 fps over the ±π wrap; (b) `distance_to_gain` strictly monotonic-decreasing in d ∈ [0,1]; (c) `distance_to_lpf` endpoints exact; (d) one-pole step response within 5·max(attack,release) timeconstants; (e) `unwrap_az` reconstructs identity for in-range monotonic input within 1e-12.

### Phase 3a — Binaural renderer (HRTF)
- `render.binaural(traj, mono, sofa_path) -> (N, 2)` — KEMAR SOFA at `text2hoa/renderer/hrtf/kemar.sofa`.
- Block-wise convolution with az→nearest-neighbor HRIR; minimum-phase crossfade between blocks.
- Extras `[binaural]`: `python-sofa` (or h5py direct), `scipy.signal.fftconvolve`.
- **Acceptance**: "car L→R" 4s @ 30fps: max(|R-L|) energy ratio ≥ 6 dB at endpoints AND swaps sign mid-clip; ITD < 1 ms at front; deterministic (same input bytes → same output bytes).

### Phase 3b — FOA encoder (AmbiX, ACN/SN3D)
- `render.foa(traj, mono) -> (N, 4)` — channel order [W, Y, Z, X], **az sign negated before encode** (memory: pipeline bug 2026-02-25).
- Pure numpy, no SOFA dep.
- **Acceptance**: front (az=0,el=0) → Y=0,Z=0,X=√2/2·mono; left (az=π/2) → Y=√2/2·mono,X=0; tolerance 1e-9.

### Phase 3c — HOA encoder (SHIPPED 2026-04-30)
- `render.encode_hoa(traj, mono, order=N) -> (M, (N+1)²)` — ACN ordering, real SN3D.
- Resolved scipy 1.17 risk by computing real SH directly via `scipy.special.lpmv` (associated Legendre with C-S phase removed) + trig — sidesteps `sph_harm` / `sph_harm_y` API churn entirely.
- W (ACN0) carries the project's legacy 1/√2 reduction so order=1 reduces to `encode_foa` exactly; higher m=0 channels are pure SN3D.
- **Acceptance met**: 22 new tests, order=1 byte-shape and value match against `encode_foa` within 1e-6 across 7 (az, el) sample points and a moving trajectory; order=2 ACN6 verified at horizon (-0.5) and overhead (+1.0); order=2 ACN4 verified analytically (√3/2 at LEFT, el=0).

### Phase 4 — OSC + DAW export
- `export.osc(traj, fps=30, host, port)` — live UDP stream OR `.osc` file (bundle-per-frame), addresses `/source/{n}/{az|el|dist|gain|lpf}`.
- `export.csv(traj, path)` — `time, source_id, az, el, dist, gain, lpf` (Reaper / Pro Tools import-friendly).
- `export.reaper_envelope(traj, path)` (stretch).
- **Acceptance**: mock UDP receiver test; CSV round-trips through `pandas.read_csv`; manual Reaper import smoke (paper demo).

### Phase 5a — OOD/metaphor eval set + dataset generation
- `tests/fixtures/ood_prompts.json` (≥30): metaphor / long / KR-EN code-switched / poetic / edge prompts.
- Judge rubric — **rule-based gate layer SHIPPED 2026-04-30** under `eval/judge.py` with five 0–2 criteria (structural validity, count-in-band, direction coherence, dynamic range, envelope coherence) → 0–10 total. Pure-python, deterministic, no API calls. LLM-as-judge layer deferred to live-pass §2 once ANTHROPIC_API_KEY budget is allocated.
- **Acceptance** (rule-based gate): judge ≥6.0 on ≥80% of OOD prompts using `text_to_sources` with current `_PROMPT_VERSION`. Live-pass measurement still pending.
- Then synthesize 1k–10k `(text, sources)` pairs and save as cassettes (freeze `_PROMPT_VERSION` for the run).

### Phase 5b — Distillation (gated; possibly forks into text2traj_v4)
- Train Qwen2.5-1.5B or LoRA on the synthesized set.
- **Acceptance**: held-out aggregate az MAE within **1.5× of `ClaudeBackend`'s aggregate az MAE on the same OOD slice** (not per-prompt).
- May be moved to a sibling repo `text2traj_v4/` if training infra/GPU budget proves separable.

### Phase 5c — `LocalBackend` swap-in
- Wire the distilled model behind `BackendInterface`. No API key at inference.
- **Acceptance**: `LocalBackend.generate(text)` and `.generate_sources(text)` work offline; benchmark report committed to `eval/`.

## Risks & Mitigations
| | Risk | Mitigation |
|---|---|---|
| R1 | Model hallucinates on metaphor → invalid keyframes | v0 retry path already handles SchemaValidationError; expand few-shot in Phase 1 to seed tone |
| R2 | FOA/HOA sign convention mistake (memory has 3+ historical bugs in this area) | Phase 3 starts with az-sign convention test before any encoder code |
| R3 | 30 fps dense OSC over UDP → buffer overrun on slow receivers | Phase 4 supports batched bundles + backpressure flag |
| R4 | Distillation data lacks diversity → small model overfits | Phase 5 paraphrase + metaphor + length variation + multi-source mixing |
| R5 | `_PROMPT_VERSION` churn invalidates cassettes mid-Phase 5 dataset build | Freeze `_PROMPT_VERSION` for the dataset run; record `_PROMPT_VERSION` per cassette |
| R6 | `scipy.special.sph_harm` removed in scipy 1.17 (memory) → HOA encoder breaks | Phase 3c uses `sph_harm_y` (new arg order) or imports `text2hoa`; gated phase |
| R7 | KEMAR SOFA license / redistribution unclear | Do not bundle the SOFA file in the package; require user to point to local path |
| R8 | OSC port conflicts on shared dev machines | Default port 9000, configurable; expose `--port` in CLI |
| R9 | Multi-source label collisions | Validator rejects duplicate labels within one payload |
| R10 | Renderer non-determinism (numerical / threading) | `render.*` API takes optional `seed` arg; tests assert byte-equality on repeated runs |

## Verification
- Each Phase ends with `pytest -m 'not live'` green + a Phase-specific test module.
- Phases 3 / 4 add manual listening checks (1–2 short renders each) to the report.
- Phase 5 adds a metric dump (JSON) committed under `eval/`.

## Out of scope (v1)
- Real-time UI (Phase 6+).
- Video-conditioned trajectories (that's vid2spatial's lane).
- Multilingual prompts beyond informal Korean fallback.

## Changelog
- 2026-04-28 — initial v1 roadmap drafted in auto mode after v0 live verification (3/3 prompts succeeded with 0 retries).
- 2026-04-28 — REVISE per critic: Principle §2 narrowed to API-surface compat (cassettes deliberately invalidate); Phase 3 split into 3a/3b/3c; Phase 5 split into 5a/5b/5c; Phase 2 ACs made numeric (az interp <0.5° at 30fps, monotonicity, endpoint exactness); R6–R10 added (scipy 1.17, KEMAR license, OSC ports, label collisions, renderer determinism). Phase 1.2+1.3 SHIPPED — 67/67 tests, multi-source `emit_sources` tool live alongside v0 `emit_keyframes`, metaphor + multi-source few-shots added, `_PROMPT_VERSION` bumped to "2".
- 2026-04-28 — Phase 2 SHIPPED — 84/84 tests, `dsp` subpackage (densify, distance_to_gain/lpf, unwrap_az, wrap_to_pi, smooth_one_pole), 17 new tests, az interp meets <0.5° AC at 30fps.
- 2026-04-28 — Phase 3b + Phase 4 SHIPPED — 104/104 + 1 skip, `render.encode_foa` (AmbiX ACN/SN3D, az-sign negated at boundary), `export.to_csv`/`sources_to_csv` (Reaper/PT-importable), `export.to_osc_file` (stdlib OSC bundle writer) and `export.stream_osc` (UDP via python-osc when installed). Optional extras: `[osc]`, `[binaural]`. Package version 0.1.0 → 0.2.0.
- 2026-04-28 — Phase 3a (Binaural HRTF) SHIPPED — main context completed after sub-agent usage cap. KEMAR SOFA loader (h5py direct, 64800 meas × 2 ears × 384 taps @ 48k), per-block fftconvolve + overlap-add, 1°-resolution lookup, az-sign negated at SOFA boundary (project RIGHT → SOFA LEFT). 6 new tests including a 4-s synthetic sweep that verifies RMS_L > RMS_R in first quarter and RMS_R > RMS_L in last quarter.
- 2026-04-30 — Phase 3c (HOA, AmbiX ACN/SN3D, arbitrary order) SHIPPED — 132/132 +1 skip (was 110/1 skip). `render.encode_hoa(traj, mono, order=N)` returns `(M, (N+1)²)` float32. Real SN3D SH computed directly via `scipy.special.lpmv` (no Condon-Shortley) + trig — sidesteps the scipy 1.17 `sph_harm` removal entirely. W channel carries the project's legacy 1/√2 reduction so order=1 matches `encode_foa` exactly. 22 new tests including order=1 vs FOA byte-equality (7 az,el points + moving traj) and analytic order=2 ACN4/ACN6 checks.
- 2026-04-30 — Phase 5a foundation SHIPPED (curation + rule-based gate; live-pass deferred) — 151/1 skip (was 132/1 skip). `tests/fixtures/ood_prompts.json` carries 31 OOD prompts across 5 categories (metaphor, long, KR-EN code-switched, poetic, edge), each with ≥5 entries. `eval/` subpackage adds `rule_based_judge(prompt_meta, output) -> JudgeResult` — five 0–2 criteria, structural-validity gate (NaN/range/monotonicity → score 0), supports both v0 keyframe lists and Phase-1 sources payloads. 19 new tests cover gate failures, perfect-static, approaching/receding/lateral envelope shapes, sources aggregation. Pure python, deterministic, no API calls. Remote `/schedule` agent intentionally **not** created — claude_text2traj/ subtree not yet committed/pushed to paiiek/MMHOA, so a remote CCR clone would see no source.
- 2026-04-30 — Code review pass + fixes SHIPPED — 174/1 skip (was 151/1). `oh-my-claudecode:code-reviewer` agent reviewed Phase 3c + 5a code independently and flagged 9 issues (1 HIGH, 4 MEDIUM, 3 LOW, 1 NIT). Fixes: (a) **HIGH** — `_direction_coherence` now uses *peak-based* deltas (`min(dist) - dist[0]`, `max(gain) - gain[0]`) so prompts like `ood-long-03` ("thunder rolls in, breaks overhead, then fades") that start far/quiet, peak nearby, end far again are correctly credited as "approaching"; (b) **MEDIUM** — lateral coherence accepts vertical-arc motion via `span = max(az_span, 2*el_span)` (covers `ood-meta-05` "regret circling overhead"); (c) **MEDIUM** — `_envelope_coherence` lateral branch rebalanced from "no cliff = full credit" to graded (0.05 ≤ span ≤ 0.5 → 2.0, cliff > 0.7 → 0.5, flat → 1.0); (d) **MEDIUM** — `_extract_keyframe_lists` disambiguates the four output shapes ClaudeBackend can return (v0 `list[dict]`, v1 `list[{label, keyframes}]`, raw `{"sources": [...]}`, raw `{"keyframes": [...]}`); (e) **LOW** — `test_hoa_order1_matches_foa` upgraded from `assert_allclose(atol=1e-6)` to `np.array_equal` to lock byte-identity as a hard invariant; hoa.py docstring softened to match; (f) **LOW** — `_sn3d_norm` raises ValueError on `|m| > n`. Plus **3 new HOA invariant tests** at the poles (north/south, only zonal channels survive) and an SN3D unit-power-sum test (Σ_m (Y_n^m)² ≡ 1) parametrized over 3 orders × 4 directions = 12 cases — catches any normalization-factor regression instantly. Plus **9 new judge regression tests** locking peak-based direction, vertical-arc lateral, and the four-shape disambiguator. Math note: the originally proposed addition-theorem test expected (2n+1) — corrected to 1.0 because we use Schmidt SN3D (not N3D), where the unit-normalized real-SH addition theorem reduces to Σ_m (Y_n^m)² = 1.
- 2026-04-30 — Phase 5a §2 LIVE measurement landed — **AC MISSED**. 31 OOD entries → 30 judged (1 SKIP for SchemaValidationError on `ood-edge-02` "everywhere at once" before judge ran). `lower_95_CI = 6.224` (target ≥ 6.5), `pass_rate@6.0 = 22/30 = 73.3%` (target ≥ 80%), `mean = 7.583`, wall = 147.2 s. 4 prompts scored 0.00 — the LLM judge detected structural-validity issues (out-of-range az/el/dist/gain or non-monotonic t) that the rule-based gate green-lighted. Implication: rule-based gate is too lenient; the synthesis pipeline (Phase 5b §1) needs the LLM judge as a second-pass filter, not just the rule-based gate. Result snapshot: `eval/results_phase5a_llm.json` + `eval/results_phase5a_llm.summary.md` (gitignored). Cache `eval/cache_llm_judge.jsonl` populated (≈ 19 KB). Follow-up: harden `_structural_validity` so the rule-based gate catches the 4 zero-score patterns — sequenced as Phase 5b §3 in the new ADR.
- 2026-04-30 — Phase 5b infrastructure ADR drafted — `.omc/plans/phase5b-distillation-adr.md`. Decisions: D1 stay-in-monorepo, D2 Qwen2.5-1.5B-Instruct base, D3 QLoRA (4-bit base + LoRA r=16 BF16 adapters), D4 HF transformers + peft + accelerate + bitsandbytes (under `[distill]` extra so core install stays clean), D5 supervised JSONL of `(user_text, target_json)` filtered by both rule-based AND llm-judge gates (the §2 live AC miss above is the empirical justification), D6 1k-record synthesis floor with prompt-level resampling at `temperature=0.9`, D7 reuse `eval.az_mae` + `eval.llm_judge` over the frozen claude reference for AC. 8 risks logged with mitigations. Six-step sequencing (5b §3 gate hardening → §4 live synth → §5 training scaffold → §6 train run → 5c §0 LocalBackend wiring → 5c §1 AC pass). Three open questions captured.
- 2026-04-30 — Phase 5b §2 (az MAE benchmark) SHIPPED — 251/1 skip (was 231/1). `eval/az_mae.py` adds `pairwise_az_mae(output_a, output_b, *, fps=30.0) -> float` and `aggregate_az_mae(outputs_a, outputs_b, *, fps=30.0) -> AggregateMAE`. Implements the metric the Phase 5b acceptance criterion is written against ("held-out aggregate az MAE within 1.5× of ClaudeBackend's aggregate az MAE on the same OOD slice"). Both outputs go through `claude_text2traj.dsp.densify`, are sampled on the *shared* time interval `[max(t_start), min(t_end)]`, and angular distance uses `wrap_to_pi` so a step from `π-ε` to `-π+ε` reports `2·ε` (not `2π-2ε`) — locked by `test_traversal_through_pi_does_not_explode`. Sources are paired by position (zip on min length); per-source MAEs are averaged. v0/v1/raw-dict shape acceptance mirrors `eval.judge._extract_keyframe_lists`. nan returned (and counted in `aggregate.n_skipped`) when no comparable source / no time overlap / malformed keyframes. `AggregateMAE` reports `n`, `n_skipped`, `mean_mae`, `median_mae`, `p95_mae`, `max_mae`. 20 new offline tests cover identity → 0, π/2 / π constant offset, wrap-around short-arc, v0 list / v1 sources / raw-dict shape, empty outputs → nan, multi-source averaging, surplus-source ignore, non-overlap → nan, partial overlap, single-keyframe at shared time / single-keyframe at different times → nan, aggregate skip-and-count, all-skipped → nan stats, length mismatch → ValueError, identical lists → 0 mean, percentile monotonicity, traversal through π. No external deps beyond numpy already in the dsp dependency.
- 2026-04-30 — Phase 5b §1 (dataset synthesis runner) SHIPPED offline; live deferred — 231/1 skip (was 217/1). `eval/dataset_synth.py` adds `synthesize(seeds, backend, *, judge_threshold=6.0, cassette_dir=None, out_jsonl=None, progress=None) -> (SynthesisReport, list[SynthesisRecord])`. Behavior contract: every seed produces exactly one record (kept | low-quality | error); JSONL is truncated at start then appended one record at a time so a mid-run crash leaves a partial-but-valid file; cassette directory is created lazily and contains files only for `kept` records, keyed by `RecordedBackend.cassette_key(text)` so the existing offline-replay path is reused as-is. `eval/run_synth.py` is the live CLI — `--live` required, exits 3 if no API key, exits 0 with hint without `--live`. JSON aggregate report written to `eval/synth_report.json` (gitignored). Records carry full provenance: `_PROMPT_VERSION`, `recorded_at`, `axis`, `seed_id` separate from `id`. 14 new offline tests via three FakeBackend stand-ins (good / bad-static / always-erroring) cover happy path, JSONL one-line-per-record, low-quality filter, error capture without raise, cassette-only-for-kept, cassette skipped on error, by-category split, in-order progress callback, metadata provenance, JSONL truncation of stale files, mixed-outcome run (1 keep + 1 skip + 1 err in one batch), record dataclass JSON round-trip, and empty-seeds edge case. Live run is gated on user-funded API budget (same constraint as Phase 5a §2 live measurement).
- 2026-05-01 — Phase 5c §1 AC MISSED: mean_mae=1.25 rad (run2), 1.56 rad (run3). Parse pipeline 안정화 (12→2 errors). Root cause: 데이터 부족 + category imbalance.
- 2026-04-30 — Phase 5b §0 (prompt-expansion scaffold) SHIPPED — 217/1 skip (was 199/1). `eval/synth.py` adds `expand_seed(seed, *, factor)`, `expand_seeds(seeds, *, factor)`, `available_factor(seed)`. Pure-python deterministic templated paraphrase grid: 5 English prefixes × 3 English suffixes (max 14 non-identity variants per English seed) and 4 Korean prefixes × 3 Korean suffixes (max 11 per kr_en seed). Suffix-fastest cartesian ordering is locked by test for downstream cassette-key stability. Korean seeds get Korean filler ("들리는 건 ", "지금 ", "이제 ", " 들린다.", " 들려요.") so code-switching invariant survives. Variant ids are `<orig>.v{n}`; metadata (category/expected_mode/direction/min_keyframes/max_keyframes) is preserved across all variants. Heads are lower-cased after a non-empty prefix to keep "Listen: a whisper..." natural. 18 new offline tests cover determinism, k+1 count, unique ids, KR-EN axis routing, out-of-range factor → ValueError, full-fixture smoke, and global id uniqueness across the 31-seed OOD fixture at factor=2 (93 variants). No API calls; live dataset-synthesis runner remains a follow-up. Aim: feed Phase 5b distillation — repeatable cheap text-side diversity layered on top of ClaudeBackend's per-call sampling.
- 2026-04-30 — Phase 5a §2 (LLM-as-judge layer) module + tests SHIPPED; live measurement deferred to user-triggered run — 199/1 skip (was 174/1). `eval/llm_judge.py` adds `llm_judge(prompt_meta, output, *, client=None, ...)` and `aggregate(results) -> AggregateStats`. Five-criterion rubric mirrors rule-based judge (each 0–2, sum 0–10), structured output via `tool_use` tool name `emit_judgment` with `disable_parallel_tool_use=True` and forced `tool_choice`. Two retry shapes: `tool_result(is_error=True)` on schema/range failure of a `tool_use` block, and a plain user reminder when the model emitted no `tool_use` at all (text-only despite forced choice). JSONL append-only cache at `eval/cache_llm_judge.jsonl` (gitignored), key = sha256(prompt_text + output[allow_nan=False] + `_PROMPT_VERSION` + `judge_prompt_hash()`); cache memoized per process by mtime. AC8-OOD = `lower_95_ci ≥ 6.5 AND ≥80% ≥ 6.0` (mirrors rule-based AC). System prompt explicitly states ±1e-6 / ±1e-9 tolerance slack on az/el / dist/gain bounds to align with the rule-based gate. Runner `eval/run_phase5a_llm.py` reads frozen outputs from `eval/results_phase5a.json` (decouples generator-regression from judge-regression), exits 0 with hint when `--live` absent, exits 3 when `--live` and `ANTHROPIC_API_KEY` missing. 15 new offline tests via `FakeAnthropicClient` covering: ok path, retry-on-out-of-range with full retry-payload-shape assertion (assistant→tool_use → user→tool_result(is_error=True) chain), retry-on-zero-tool-use-blocks (text-only fallback path), cache hit/miss, aggregate AC met/miss two variants, single-result-no-std, judge_prompt_hash stability, module-import-no-key, runner-no-key-exits-3, runner-without-live-prints-hint. Independent code-reviewer agent pass landed before commit: 3 HIGH (cache O(N²) reload, NaN/Inf cache key non-determinism, single-writer race documented), 4 MEDIUM (`disable_parallel_tool_use`, 0-tool-use-block retry path, retry-shape test assertion, fixture lift map), 2 LOW (`_PROMPT_VERSION` hard-import, tolerance slack in system prompt) — all addressed.
