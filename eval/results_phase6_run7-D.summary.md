# Phase 6 — v2 AC pass

- adapter: `train/adapters/run7-D/final_epoch3`
- base_model: `Qwen/Qwen2.5-3B-Instruct`
- wall: 286.2s

## Rule-based judge (AC-1)

- n_total: 31
- n_pass:  23
- pass_rate: 0.742  (target ≥ 0.8)
- kr_en_pass: 3/6  (target ≥ 4)

  - rule_based_pass_rate ≥ 0.8: FAIL
  - kr_en_pass ≥ 4: FAIL

## LLM judge (AC-1 optional)

- n:           31
- mean:        5.661
- lower_95_ci: 4.413  (target ≥ 6.5)
- pass@6.0:    17/31
  - lower_95_ci ≥ 6.5: FAIL

**AC-1 overall: MISSED**

## Per-call records

| id | category | rule_score | pass | az_mae |
|---|---|---:|:---:|---:|
| ood-meta-01 | metaphor | 8.00 | ✅ | 1.178 |
| ood-meta-02 | metaphor | 8.00 | ✅ | 0.722 |
| ood-meta-03 | metaphor | 6.00 | ✅ | 1.449 |
| ood-meta-04 | metaphor | 9.00 | ✅ | 0.225 |
| ood-meta-05 | metaphor | 2.00 | ❌ | 2.356 |
| ood-meta-06 | metaphor | 8.00 | ✅ | 2.270 |
| ood-meta-07 | metaphor | 2.00 | ❌ | 1.185 |
| ood-meta-08 | metaphor | 9.00 | ✅ | 1.206 |
| ood-long-01 | long | 9.00 | ✅ | 1.639 |
| ood-long-02 | long | 9.00 | ✅ | 2.118 |
| ood-long-03 | long | 9.00 | ✅ | 0.785 |
| ood-long-04 | long | 5.00 | ❌ | 1.655 |
| ood-long-05 | long | 8.50 | ✅ | 2.118 |
| ood-long-06 | long | 10.00 | ✅ | 0.614 |
| ood-kren-01 | kr_en | 0.00 | ❌ | 2.348 |
| ood-kren-02 | kr_en | 9.00 | ✅ | 1.778 |
| ood-kren-03 | kr_en | 9.00 | ✅ | 0.405 |
| ood-kren-04 | kr_en | 3.00 | ❌ | 1.142 |
| ood-kren-05 | kr_en | 6.00 | ✅ | 0.000 |
| ood-kren-06 | kr_en | 3.00 | ❌ | 0.715 |
| ood-poet-01 | poetic | 10.00 | ✅ | 1.035 |
| ood-poet-02 | poetic | 10.00 | ✅ | 2.356 |
| ood-poet-03 | poetic | 2.00 | ❌ | 0.015 |
| ood-poet-04 | poetic | 9.00 | ✅ | 0.342 |
| ood-poet-05 | poetic | 9.00 | ✅ | 1.344 |
| ood-poet-06 | poetic | 10.00 | ✅ | 0.524 |
| ood-edge-01 | edge | 10.00 | ✅ | 0.000 |
| ood-edge-02 | edge | 10.00 | ✅ | — |
| ood-edge-03 | edge | 3.00 | ❌ | 3.142 |
| ood-edge-04 | edge | 10.00 | ✅ | 0.262 |
| ood-edge-05 | edge | 6.00 | ✅ | 2.356 |

## Held-out subset (R1 contamination gate)

- IDs: 8 truly held-out (not in synth seed pool).
- run7 held_out_pass: **6/8**  (run6 baseline: 5/8; gate ≥ 6/8 → PASS)

| id | category | rule_score | pass |
|---|---|---:|:---:|
| ood-edge-02 | edge | 10.00 | PASS |
| ood-edge-04 | edge | 10.00 | PASS |
| ood-kren-02 | kr_en | 9.00 | PASS |
| ood-long-02 | long | 9.00 | PASS |
| ood-meta-05 | metaphor | 2.00 | fail |
| ood-poet-01 | poetic | 10.00 | PASS |
| ood-poet-03 | poetic | 2.00 | fail |
| ood-poet-05 | poetic | 9.00 | PASS |

**Held-out gate: PASS**
