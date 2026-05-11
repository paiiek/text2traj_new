# Phase 6 — v2 AC pass

- adapter: `train/adapters/run9/final_epoch3`
- base_model: `Qwen/Qwen2.5-3B-Instruct`
- wall: 84.2s

## Rule-based judge (AC-1)

- n_total: 20
- n_pass:  16
- pass_rate: 0.800  (target ≥ 0.8)
- kr_en_pass: 3/4  (target ≥ 4)

  - rule_based_pass_rate ≥ 0.8: PASS
  - kr_en_pass ≥ 4: FAIL

**AC-1 overall: MISSED**

## Per-call records

| id | category | rule_score | pass | az_mae |
|---|---|---:|:---:|---:|
| ood-r1exp-poet-01 | poetic | 9.00 | ✅ | — |
| ood-r1exp-poet-02 | poetic | 10.00 | ✅ | — |
| ood-r1exp-poet-03 | poetic | 10.00 | ✅ | — |
| ood-r1exp-poet-04 | poetic | 10.00 | ✅ | — |
| ood-r1exp-poet-05 | poetic | 7.00 | ✅ | — |
| ood-r1exp-poet-06 | poetic | 0.00 | ❌ | — |
| ood-r1exp-meta-01 | metaphor | 8.50 | ✅ | — |
| ood-r1exp-meta-02 | metaphor | 7.00 | ✅ | — |
| ood-r1exp-meta-03 | metaphor | 8.00 | ✅ | — |
| ood-r1exp-meta-04 | metaphor | 8.00 | ✅ | — |
| ood-r1exp-meta-05 | metaphor | 2.00 | ❌ | — |
| ood-r1exp-meta-06 | metaphor | 9.00 | ✅ | — |
| ood-r1exp-kren-01 | kr_en | 8.00 | ✅ | — |
| ood-r1exp-kren-02 | kr_en | 8.00 | ✅ | — |
| ood-r1exp-kren-03 | kr_en | — | ❌ | — |
| ood-r1exp-kren-04 | kr_en | 7.00 | ✅ | — |
| ood-r1exp-edge-01 | edge | 10.00 | ✅ | — |
| ood-r1exp-edge-02 | edge | 9.00 | ✅ | — |
| ood-r1exp-edge-03 | edge | 10.00 | ✅ | — |
| ood-r1exp-edge-04 | edge | 3.00 | ❌ | — |
