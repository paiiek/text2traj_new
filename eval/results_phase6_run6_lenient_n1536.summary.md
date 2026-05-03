# Phase 6 — v2 AC pass

- adapter: `train/adapters/run6/final_epoch3`
- base_model: `Qwen/Qwen2.5-3B-Instruct`
- wall: 200.7s

## Rule-based judge (AC-1)

- n_total: 31
- n_pass:  24
- pass_rate: 0.774  (target ≥ 0.8)
- kr_en_pass: 5/6  (target ≥ 4)

  - rule_based_pass_rate ≥ 0.8: FAIL
  - kr_en_pass ≥ 4: PASS

## LLM judge (AC-1 optional)

- n:           31
- mean:        6.597
- lower_95_ci: 5.472  (target ≥ 6.5)
- pass@6.0:    21/31
  - lower_95_ci ≥ 6.5: FAIL

**AC-1 overall: MISSED**

## Per-call records

| id | category | rule_score | pass | az_mae |
|---|---|---:|:---:|---:|
| ood-meta-01 | metaphor | 8.00 | ✅ | 1.022 |
| ood-meta-02 | metaphor | 8.00 | ✅ | 0.722 |
| ood-meta-03 | metaphor | 7.00 | ✅ | 1.449 |
| ood-meta-04 | metaphor | 9.00 | ✅ | 0.225 |
| ood-meta-05 | metaphor | 2.00 | ❌ | 2.356 |
| ood-meta-06 | metaphor | 8.00 | ✅ | 2.270 |
| ood-meta-07 | metaphor | 2.00 | ❌ | 1.185 |
| ood-meta-08 | metaphor | 4.00 | ❌ | 2.051 |
| ood-long-01 | long | 10.00 | ✅ | 2.140 |
| ood-long-02 | long | 4.00 | ❌ | 1.830 |
| ood-long-03 | long | 7.33 | ✅ | 0.785 |
| ood-long-04 | long | 9.00 | ✅ | 1.580 |
| ood-long-05 | long | 9.00 | ✅ | 1.825 |
| ood-long-06 | long | 10.00 | ✅ | 0.614 |
| ood-kren-01 | kr_en | 0.00 | ❌ | 2.348 |
| ood-kren-02 | kr_en | 8.00 | ✅ | 1.802 |
| ood-kren-03 | kr_en | 8.00 | ✅ | 0.251 |
| ood-kren-04 | kr_en | 10.00 | ✅ | 1.242 |
| ood-kren-05 | kr_en | 9.00 | ✅ | 0.000 |
| ood-kren-06 | kr_en | 9.00 | ✅ | 1.788 |
| ood-poet-01 | poetic | 10.00 | ✅ | 0.785 |
| ood-poet-02 | poetic | 10.00 | ✅ | 2.356 |
| ood-poet-03 | poetic | 2.00 | ❌ | 0.015 |
| ood-poet-04 | poetic | 9.00 | ✅ | 0.342 |
| ood-poet-05 | poetic | 9.00 | ✅ | 1.357 |
| ood-poet-06 | poetic | 10.00 | ✅ | 0.524 |
| ood-edge-01 | edge | 10.00 | ✅ | 0.000 |
| ood-edge-02 | edge | 10.00 | ✅ | — |
| ood-edge-03 | edge | 3.00 | ❌ | 0.786 |
| ood-edge-04 | edge | 10.00 | ✅ | 0.524 |
| ood-edge-05 | edge | 6.00 | ✅ | 2.356 |
