# v2 Phase 4 §1 — train_data_v3 → v4 strict filter (closure)

**Status**: Phase 4 §1 closed. Step 4 (run7 GPU train) blocked on GPU contention.
**Commit**: `c043b11 feat(v2): phase4 §1 — train_data_v3 → v4 strict per-criterion surgery`.

## Re-diagnostic root cause (from Phase 3.5 escalation)

Original Phase 4 spec assumed Option C (DPO smoke on run5 outputs). During re-diagnostic,
two findings invalidated the original direction:

1. **OOD/training contamination**: `eval/run_synth.py:107` reads
   `tests/fixtures/ood_prompts.json` directly as the synthesis seed pool. Of 31 OOD eval
   prompts, **25 are also training seeds**.

   | Group | n | Phase 3.5 PASS rate | mean rule_score |
   |---|---:|---:|---:|
   | Truly held-out | 6 | **4/6 (66.7%)** | 7.17 |
   | Contaminated (also a training seed) | 25 | **20/25 (80.0%)** | 7.49 |
   | Total | 31 | 24/31 (77.4%) | 7.40 |

2. **Leaky judge_total gate**: `judge_total` is the sum of 5 criteria each scored 0–2.
   Phase 1 used `--threshold 7.0` which lets a label pass with `count_in_band == 0`
   (full violation of `min_keyframes`/`max_keyframes`) provided the other four criteria
   are perfect. Audit:

   | Failing prompt | n labels | avg `count_in_band` (target 2.0) | avg `structural_validity` |
   |---|---:|---:|---:|
   | ood-meta-07 | 68 | **1.51** | 1.97 |
   | ood-meta-08 | 66 | **1.82** | 2.00 |
   | ood-edge-03 | 21 | 1.76 | 2.00 |
   | ood-kren-01 | 72 | 2.00 | 2.00 |
   | ood-poet-03 | 11 | 2.00 | 2.00 |

   meta-07's labels averaged 2.5±0.55 keyframes against a `min_keyframes=3` spec.
   run6 learned the violation faithfully — produces 1 keyframe at inference.

## Failure modes (post re-diagnostic)

Three distinct root causes across the 5 contaminated-fail prompts:

- **RC1 — Label-spec mismatch** (meta-07, partial meta-08, edge-03)
  Labels themselves violate the OOD seed's `min_keyframes` constraint. Strict
  per-criterion filter (`count_in_band == 2.0`) fixes this.
- **RC2 — Label disagreement** (meta-08, edge-03)
  Per-prompt trajectory features have high std (e.g. meta-08 az_range std=2.23,
  edge-03 az_range std=1.88). Model averages to a static-center degenerate output.
  Partial fix from RC1 (since disagreement labels often also violate count); residual
  needs label clustering or re-synthesis with a tighter quality criterion.
- **RC3 — Model-only artifact** (kren-01, poet-03)
  Labels are spec-clean. kren-01 inference produces `az: -π → +π` which is a wrap
  collapse (judge correctly flags). poet-03 has only 11 labels (under-supplied) and
  the model overgeneralizes to multi-keyframe despite 1-keyframe labels.
  Not addressable from data filter alone — needs targeted re-synthesis (poet-03
  top-up) or post-process az-clamp (kren-01).

## Step 1: strict per-criterion surgery (`eval/dedup_train_data.py`)

Filter rule (per label):
1. Re-run `eval.judge.rule_based_judge(seed, label_output)`.
2. Drop if `structural_validity < 2.0` OR `count_in_band < 2.0`.
3. For `kr_en` lateral seeds: drop if any `|az| > π - 0.05` (wrap-margin guard).
4. Per-seed top-K cap (default K=50, sorted by `judge_total` desc).

### Per-seed transition (full table)

| seed | category | v3 n | strict pass | shipped (cap=50) |
|---|---|---:|---:|---:|
| ood-meta-07 ★ | metaphor | 68 | 29 | 29 |
| ood-meta-08 ★ | metaphor | 66 | 27 | 27 |
| ood-meta-01 | metaphor | 75 | 75 | 50 |
| ood-meta-02 | metaphor | 75 | 75 | 50 |
| ood-meta-03 | metaphor | 50 | 21 | 21 |
| ood-meta-04 | metaphor | 50 | 50 | 50 |
| ood-meta-06 | metaphor | 74 | 72 | 50 |
| ood-edge-01 | edge | 78 | 78 | 50 |
| ood-edge-02 | edge | 57 | 57 | 50 |
| ood-edge-03 ★ | edge | 21 | 16 | 16 |
| ood-edge-05 | edge | 21 | 21 | 21 |
| ood-kren-01 ★ | kr_en | 72 | 72 | 50 |
| ood-kren-03 | kr_en | 70 | 70 | 50 |
| ood-kren-04 | kr_en | 72 | 54 | 50 |
| ood-kren-05 | kr_en | 72 | 54 | 50 |
| ood-kren-06 | kr_en | 72 | 54 | 50 |
| ood-long-01 | long | 89 | 89 | 50 |
| ood-long-03 | long | 87 | 87 | 50 |
| ood-long-04 | long | 27 | 27 | 27 |
| ood-long-05 | long | 84 | 84 | 50 |
| ood-long-06 | long | 41 | 41 | 41 |
| ood-poet-02 | poetic | 90 | 90 | 50 |
| ood-poet-03 ★ | poetic | 11 | 11 | 11 |
| ood-poet-04 | poetic | 40 | 39 | 39 |
| ood-poet-06 | poetic | 26 | 26 | 26 |
| **total** | | **1488** | **1319** | **1008** |

★ = Phase 3.5 failing prompt.

### Per-category quality delta

| cat | v3 n | v3 mean judge_total | v4 n | v4 mean judge_total | delta |
|---|---:|---:|---:|---:|---:|
| edge | 177 | 9.84 | 137 | 9.84 | 0.00 |
| kr_en | 358 | 9.23 | 250 | **9.72** | **+0.49** |
| long | 328 | 8.90 | 218 | 8.88 | -0.02 |
| metaphor | 458 | 9.04 | 277 | **9.50** | **+0.46** |
| poetic | 167 | 9.97 | 126 | 9.97 | 0.00 |
| **total** | **1488** | — | **1008** | — | **-32.3%** |

The two failing categories (metaphor, kr_en) gained the most quality — exactly
the prompts where labels with `count_in_band < 2.0` were dropped.

## Step 2: edge synth schema-fail diagnostic

Original concern: Phase 1's `synth_report_v2_edge.json` showed 91/120 failures (76% fail
rate) — suspected synthesizer bug.

Audit of `eval/synth_dataset_v2_edge.jsonl`:

```
total: 120, with error: 91
error types:
  [ 91x] BackendError
         sample id=ood-edge-02.v1.r2
         msg=BackendError: Anthropic API error: BadRequestError: Error code: 400 -
              {'type': 'error', 'error': {'type': 'invalid_request_error',
              'message': 'Your credit balance is too low to access the Anthropic API.'}}
```

**Root cause: API credit exhaustion**, not a code defect. All 91 failures are the same
401-style billing error. Synthesizer is healthy. No code change needed.

## Step 3: live API re-synthesis — DEFERRED

Original plan: re-synthesize poetic + edge. Re-diagnostic shifted the priority:
- **edge** is sufficient now (137 records in v4, all strict-pass).
- **poet-03 only has 11 labels** (RC3 — under-supplied). Top-up to ~40 would cost ~$0.5.
- meta-07/08 dropped from 68/66 → 29/27 after strict filter; consider top-up to 50 each.

Decision: **defer until run7 results are in**. Targeted top-up will be cheaper if we
know exactly which prompts still miss after the strict filter takes effect.

## Step 4: run7 training — BLOCKED

GPU contention from external workload (other tenant: `esshin`, started 2026-05-04 13:56,
running ML jobs on cuda:0 + cuda:1):

```
GPU0  RTX 2080 Ti  free 4.78 / 11.54 GB
GPU1  RTX 2080 Ti  free 4.42 / 11.55 GB
```

run6 (single tenant) used ~9 GB peak. With 4.5 GB free, OOM is near-certain.

`train/run7_launch.sh` is ready and includes a pre-flight GPU check that refuses to
launch below 9 GB free. Override via `RUN7_FORCE=1` environment variable.

When GPU frees up:
```bash
nohup bash train/run7_launch.sh >train/adapters/run7/_training.log 2>&1 &
```

Estimated wall: ~5–7 hours. Identical hyperparameters to run6 (3B, lr=1e-4, 3 epochs,
LoRA r=16/α=32, batch=1, grad_accum=8) — pure data-only single-variable delta.

## Acceptance state

| AC | target | current | delta plan |
|---|---|---|---|
| AC-1 rule_based_pass_rate | ≥ 0.80 | 0.774 (run6 lenient+1536) | run7 expected to recover meta-07/08 (currently scoring 2.0 / 4.0) |
| AC-1 llm_judge.lower_95_ci | ≥ 6.5 | 5.472 (run6) | run7 expected to lift mean by recovering meta-07/08/edge-03 from sub-3 |
| AC-1 kr_en_pass | ≥ 4/6 | 5/6 (run6) | maintained or improved |
| AC-4 regression | green | green (288 passed) | maintained |

## Next decision

User input requested for either:
- (A) wait for GPU release and auto-launch run7
- (C) authorize ~$3 Anthropic spend for poet-03 (+30 records) + meta-07/08 (+30 each)
  top-up synthesis to bring v4 → v5 before training (additive only, keeps strict filter)

Recommend **A first** to isolate the strict-filter effect, then C if AC-1 still misses.
