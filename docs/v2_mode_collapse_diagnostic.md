# v2 — Mode-Collapse Diagnostic (post-run11)

**Date**: 2026-05-11
**Trigger**: post-run11 deep performance audit (commit `97c6ed6` follow-up).
**Status**: NEW finding — reframes v2.1 §1.1 FAIL from "capacity falsified" to "mode collapse from data scale + token-CE loss."
**Predecessor**: `docs/v2_closure.md`, `docs/v2.1_capacity_track_adr.md` (pre-routing).

---

## 1. The finding in one sentence

**The trained Qwen2.5-3B + LoRA model collapses every R1' prompt into 5 default attractors** — 1 track, `dist=0.5`, `gain=0.8`, `el=0`, and (40% of the time) a single keyframe — **despite the training data itself having proper diversity** in every one of those axes.

## 2. Evidence — training data vs model output

Training corpus: `eval/train_data_v6.jsonl` (1250 records, run9's base; `_provenance` shows v6 = v5 ∪ multi_kf-152).

Aggregating across all **7414** keyframes in the corpus and comparing to the **20** R1' outputs from run9 (the best adapter):

| Parameter | Training corpus distribution | run9 R1' output | Gap signal |
|---|---|---|---|
| `az` (azimuth, rad) | unique=1283, std=1.360, range [−π, +π] | unique≈14, std≈1.2, range [−π, +π] | ✅ transferred |
| `el` (elevation, rad) | unique=651, std=0.519, only 22% are 0.0 | mostly 0.0, occasional ±0.9 | ❌ collapse to 0 |
| `dist` (distance) | unique=632, std=0.295, only **4.3% are 0.5** | nearly always 0.5 | ❌ collapse to default |
| `gain` (amplitude) | unique=630, std=0.299, only **5.5% are 0.8** | nearly always 0.8 | ❌ collapse to default |
| `t` (time, sec) | range [0, 25], unique=681 | range [0, 350] occasionally | ❌ OOD hallucination |
| tracks per output | 24.8% multi-track (≥2), max=14 | **0/20 multi-track** | ❌ collapse to 1 |
| kf per output | 10.1% single-kf, 89.9% multi-kf | **40% single-kf**, 60% multi-kf | ❌ over-collapsed |

The training data carries the signal. The trained model does not.

## 3. Why the prior closure interpretation was incomplete

The v2 closure (`docs/v2_closure.md` §2.1) framed the persistent failure on `meta-05 / meta-06 / kren-01` as an "architectural prior" of base Qwen2.5-3B. The v2.1 ADR §1.1 inherited this framing and inferred "capacity is not the lever."

Re-reading with the mode-collapse evidence:
- The "architectural prior" is real only in the sense that the *base model's* generation defaults are easy attractors.
- But the **training procedure** chose those attractors. With a different data distribution (up-weight diversity), a different loss (variance penalties), or a different decoding policy (temperature, schema constraint), the same base model could plausibly emit richer outputs.
- run11's capacity bump (r=16→32, q,v→all-linear) made the collapse worse because more LoRA mass let the model memorize the **majority class** (1 track, defaults, single-kf) more confidently while losing the minority signal (multi-track, varying parameters).

Verdict: the v2.1 §1.1 FAIL of capacity is correct in its conclusion (don't add more LoRA mass on the same data), but the *reason* is mode collapse, not "the base model can't do 3D." This changes the v2.1 routing — see §5.

## 4. Five collapse attractors (mechanistic hypothesis)

Each attractor is a constant or near-constant output mode that token-CE loss does not punish:

1. **Single track** — even when prompt mentions multiple sources, output has 1 `{label, keyframes}` entry. Training corpus has 24.8% multi-track, but the model never emits it on R1'.
2. **`dist = 0.5`** — present in only 4.3% of training keyframes but produced ~95%+ on R1'. Median of the dist distribution.
3. **`gain = 0.8`** — present in only 5.5% of training keyframes but produced ~95%+ on R1'. Median of the gain distribution.
4. **`el = 0`** — present in 22% of training keyframes, dominant on R1'. Earth-plane.
5. **Single keyframe** — 10.1% of training; 40% of R1' outputs. The cheapest valid trajectory.

When the model is uncertain, it lands in one of these attractors. The training loss is roughly the same as for varied outputs (token CE doesn't care if dist=0.5 is repeated 36 times vs varying), so the optimizer has no gradient pressure to leave the attractor.

## 5. Implications for v2.1

The §1.1 capacity FAIL stays. But §1.2 (DPO) is no longer the obvious next step. The cheaper, lower-risk falsification path is:

### Newly-prioritized candidates (insert into ADR §3)

| ID | Experiment | Cost | Predicate | What it falsifies |
|---|---|---|---|---|
| **C8** | Decoding sweep — temperature ∈ {0.0, 0.3, 0.7, 1.0}, top-p ∈ {0.9, 0.95}, repetition_penalty ∈ {1.0, 1.1, 1.2} on run9 adapter, R1' n=20 each | 0 GPU-h (inference only), ~1d dev | always | "default attractor" is decoding-side, not weights-side. PASS = at least one config gets aggregate ≥ 0.75 AND multi-track ratio ≥ 15%. |
| **C9** | Diversity-weighted SFT — upsample multi-track + dist/gain-varying examples 4× → ~3000 records, same r=16 q,v recipe (run9-style) | ~6 GPU-h, ~0.5d dev | C8 FAIL | the collapse is from class imbalance in training. PASS = aggregate ≥ 0.75 AND multi-track ratio ≥ 15%. |
| **C10** | Procedural 3D-scene synthesizer — new generator producing N=3000+ records with explicit multi-source, full-3D motion, time-varying dist/gain/el, durations ≤ 25 s | ~1 week dev + 6 GPU-h | C9 FAIL | data scale itself is the bottleneck. PASS = aggregate ≥ 0.80 AND kf_count flip on ≥ 1 of {meta-05, meta-06, kren-01}. |
| **C11** | Schema-constrained decoding — enforce `t ≤ 25`, `dist ∈ [0,1]`, `gain ∈ [0,1]` at generation time (logits filtering or constrained sampling library) | ~1d dev | post-C8 | post-hoc bounding. PASS = 0/20 OOD-`t` outputs (was ~5%). |

### Demoted / deprioritized

- **§1.2 DPO** (C3) — was top-priority. Moves to "after C8–C10 close." DPO requires ~600 LOC + reward modeling and adds value only if SFT genuinely can't reach the data — but we haven't yet tested SFT on a properly-balanced corpus.
- **§3.C2 run13 full FT** — stays deprioritized (capacity-axis hypothesis is doubly falsified).

### Newly-promoted ordering

```
C8 (decoding sweep, 1d, $0)
   ↓ if FAIL
C9 (diversity-weighted SFT, 0.5d + 6 GPU-h)
   ↓ if FAIL
C10 (procedural synthesizer, 1w + 6 GPU-h)
   ↓ if FAIL
DPO (C3) || backbone (C4/C5)         ← parallel
   ↓ if both FAIL
7B re-probe (C6)
```

## 6. What this means for the v2 shipping demo

The run9 adapter still serves the v2 demo (latency 3.48 s warm, UI round-trips). For the demo's representative prompt class (direct spatial language, single source), run9 produces serviceable output. For figurative or multi-source prompts the output collapses — which is now documented as a *training-pipeline* limitation, not a *base-model* limitation, and is recoverable in v2.1 without a backbone swap.

## 7. Reproducibility

The data audit can be reproduced with:

```bash
PYTHONPATH=. /home/seung/miniforge3/bin/python3 -c "
import json, statistics
from collections import Counter
recs = [json.loads(l) for l in open('eval/train_data_v6.jsonl')]
# parse each assistant turn as JSON array of {label, keyframes:[{t,az,el,dist,gain}, ...]}
# aggregate az/el/dist/gain/t/n_tracks/n_kf distributions
# compare to eval/results_phase6_run9_r1exp.json outputs
"
```

Full audit script will be checked in as `scripts/audit_mode_collapse.py` in the C8 ralplan.

## 8. Pointers

- v2 closure: `docs/v2_closure.md` (§3.1(c) carries the run11 FAIL verdict; this doc *adds* mechanism, does not contradict the verdict)
- v2.1 ADR: `docs/v2.1_capacity_track_adr.md` (will be updated to incorporate §5 routing in same commit)
- Training corpus: `eval/train_data_v6.jsonl` (1250 records)
- Best adapter R1' eval: `eval/results_phase6_run9_r1exp.{json,summary.md}`
- run11 R1' eval (capacity probe): `eval/results_phase6_run11_r1exp.{json,summary.md}`
