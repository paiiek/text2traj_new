# v2 Phase 3.5 — Decoding sweep + repair-policy lenient (closure)

**Status**: Phase 3.5 EXHAUSTED — AC-1 still MISSED. Escalation per plan §6 Phase 3 → Option C (DPO smoke on run5 outputs).

**Adapter under test**: `train/adapters/run6/final_epoch3` (Qwen2.5-3B-Instruct + QLoRA r/α=16/32, 1488 records, 3 epochs).

## Sweep matrix

| run | decoding | max_new | repair | rule_pass | kr_en_pass | llm_lci | AC-1 |
|---|---|---:|---|---:|---:|---:|:---:|
| baseline (Phase 3) | greedy | 1024 | strict | 0.645 (20/31) | 4/6 | 5.235 | MISSED |
| sweep #1 | sample t=0.3 | 1024 | strict | regression (3/11) | — | — | killed early |
| sweep #2 | greedy | 1536 | strict | 0.677 (21/31) | 4/6 | (no judge) | MISSED |
| **sweep #3** (final) | **greedy** | **1536** | **lenient** | **0.774 (24/31)** | **5/6** | **5.472** | **MISSED** |

AC targets: rule ≥ 0.80, kr_en ≥ 4, llm_lci ≥ 6.5 (plan §4).

## Decoding sweep findings

- **Sampling at t=0.3** *regressed* 3 prompts that worked under greedy (long-01 schema fail, long-03 truncation, meta-03 score drop). Killed at 11/31 — fundamentally not the right knob for this adapter.
- **max_new_tokens 1024 → 1536** recovered exactly 1 prompt (edge-05, fail 4.0 → PASS 6.0). Prompts that loop in greedy (meta-02, meta-06) generate >1536 tokens of repetition before any termination — token budget alone cannot fix them.
- **temperature is not the bottleneck**; loop avoidance would need either a `repetition_penalty` (out of plan-allowed knobs) or model-level fix.

## Repair-policy lenient — root cause + patch

Probe (`/tmp/probe_meta02.py`) captured raw outputs at `max_new_tokens=2048` for the four ERROR prompts. Findings:

| prompt | raw len | keyframes | tail signature | repair gap |
|---|---:|---:|---|---|
| meta-02 | 399 | 5 | `…0.8}][]}]}` | stranded empty `[]` after `]` |
| meta-06 | 330 | 4 | `…0.8}][]}]}` | stranded empty `[]` after `]` |
| kren-01 | 177 | 2 | `…0.8}]方}}]` | non-ASCII `方` outside string + extra `}` |
| kren-06 | 244 | 3 | `…0.3}][]}]}` | stranded empty `[]` after `]` |

Patch (commit `8272d13`) adds two helpers to `claude_text2traj/backends/local.py`:

- `_strip_non_ascii_outside_strings`: drops codepoints > 127 outside JSON string literals.
- `_strip_stranded_empty_collections`: drops empty `[]` / `{}` whose previous non-whitespace token is also a close (`]` or `}`).

Both are string-aware and run as the *first* step of `_repair_json` before existing closer-completion logic. Regression: full non-live test suite green (288 passed, 1 skipped).

## Per-prompt deltas vs baseline (Phase 3.5 sweep #3)

| id | baseline | lenient+1536 | reason |
|---|---|---|---|
| meta-02 | ERROR | PASS 8.0 | lenient strip of `][]` |
| meta-06 | ERROR | PASS 8.0 | lenient strip of `][]` |
| kren-01 | ERROR | fail 0.0 | recovered (CJK strip), but only 2 keyframes — fails `count_in_band` |
| kren-06 | ERROR | PASS 9.0 | lenient strip of `][]` |
| edge-05 | fail 4.0 | PASS 6.0 | max_new=1536 lets full output emit |
| (all others) | unchanged | unchanged | greedy is deterministic |

Net: +4 PASS, +1 recovered (still fail by rule but LLM-judge scores 9.0).

## AC-1 verdict

| gate | target | result | status |
|---|---:|---:|:---:|
| rule_based_pass_rate | ≥ 0.80 | **0.774** (24/31) | FAIL (off by 6.5pp) |
| kr_en_pass | ≥ 4/6 | **5/6** | PASS |
| llm_judge.lower_95_ci | ≥ 6.5 | **5.472** (mean 6.597) | FAIL (off by 1.03) |
| **AC-1 overall** | | | **MISSED** |

## Per-category rule_pass after Phase 3.5

| cat | n | pass | rate | bottleneck |
|---|---:|---:|---:|---|
| poetic | 6 | 5 | 0.83 | poet-03 (sound that "feels purple") |
| long | 6 | 5 | 0.83 | long-02 (>30s shape) |
| edge | 5 | 4 | 0.80 | edge-03 (no signal text) |
| kr_en | 6 | 5 | 0.83 | kren-01 (only 2 keyframes — count fail; LLM=9.0) |
| metaphor | 8 | 5 | 0.625 | meta-05/07/08 (poor coherence; LLM=0–2) |

Metaphor remains the dominant failure driver (3/8 fails). LLM judge mean for failing metaphors is 0–2 — model genuinely unable to construct coherent trajectories for these prompts.

## Branch decision (per plan §6 Phase 3)

> If still MISS [after Phase 3.5], **STOP** and surface escalation:
> - Default escalation: Option C (DPO smoke on run5 outputs).
> - Option B (7B QLoRA) escalation only if Phase 0 GPU probe verdict was OK.
> - Do NOT proceed to Phase 4b/5 on a sub-AC model.

**Recommended next step**: Option C — DPO smoke on the run5 outputs that Phase 5a's LLM judge cache scored. Use `eval/cache_llm_judge.jsonl` (30 entries) as preference signal seeds; expand if needed. Smaller blast radius than 7B QLoRA on 11 GB VRAM.

**Out of scope until Option C**: Phase 4b (smoke), Phase 5 (web UI live demo authorization), Phase 6 (closure).

## Artifacts

- `eval/results_phase6_run6.json` — Phase 3 baseline (greedy n=1024, with LLM judge).
- `eval/results_phase6_run6_sweep_greedy_n1536.json` — sweep #2 (greedy n=1536, rule-only).
- `eval/results_phase6_run6_lenient_n1536.json` — sweep #3 (greedy n=1536 + lenient repair, with LLM judge). **Best**.
- `claude_text2traj/backends/local.py` (commit `8272d13`) — lenient repair helpers.
- `eval/logs/phase6_run6_*.log` — per-run stderr (untracked under `.gitignore`).
