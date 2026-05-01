# claude_text2traj

Natural-language → spatial audio trajectory generator.

Given a short text prompt ("a thunderstorm rolling in from the left"), the library
produces a time-stamped keyframe sequence that specifies azimuth, elevation, distance,
and gain for one or more sound sources.  The trajectory can then be densified,
spatialised (binaural / FOA / HOA), and exported for use in any DAW.

---

## Overview

| Component | What it does |
|---|---|
| `ClaudeBackend` | Calls Anthropic Claude to infer keyframes from text |
| `LocalBackend` | Runs a fine-tuned Qwen2.5-1.5B LoRA adapter — **no API key needed** |
| `dsp` sub-package | Densify sparse keyframes, distance → gain/LPF, az wrap/unwrap |
| `render` sub-package | Binaural (HRTF/KEMAR), FOA (AmbiX ACN/SN3D order-1), HOA (order N) |
| `export` sub-package | CSV automation lanes (Reaper/PT-importable), OSC bundles, UDP stream |
| `eval` sub-package | Rule-based + LLM judge, az MAE benchmark, dataset synthesis runner |

---

## Installation

```bash
# Core (ClaudeBackend + DSP + renderers + export)
pip install -e ".[binaural,osc]"

# Add fine-tuned local inference (Phase 5)
pip install -e ".[distill]"

# Development / testing
pip install -e ".[dev]"
```

Requires Python ≥ 3.10.

---

## Quick Start

### ClaudeBackend (requires `ANTHROPIC_API_KEY`)

```python
from claude_text2traj import ClaudeBackend

backend = ClaudeBackend()

# Single-source trajectory
keyframes = backend.text_to_traj("a thunderstorm rolling in from the left")
# -> [{"t": 0.0, "az": -1.57, "el": 0.0, "dist": 0.9, "gain": 0.3}, ...]

# Multi-source (returns list of {label, keyframes} dicts)
sources = backend.text_to_sources(
    "rain pattering from above while thunder rumbles from the left"
)
```

### LocalBackend (offline, no API key)

```python
from claude_text2traj.local_backend import LocalBackend

backend = LocalBackend(adapter_path="train/adapters/run3/final_epoch6")

keyframes = backend.text_to_traj("footsteps approaching from behind")
sources   = backend.text_to_sources("wind from the right, voice from the front")
```

---

## DSP Pipeline

```python
from claude_text2traj.dsp import densify, distance_to_gain, smooth_one_pole

dense = densify(keyframes, fps=30.0)        # interpolate to per-frame rate
dense = distance_to_gain(dense)             # apply inverse-square gain + LPF model
dense = smooth_one_pole(dense, coeff=0.85)  # temporal smoothing
```

---

## Supported Output Formats

| Format | API | Notes |
|---|---|---|
| Binaural stereo | `render.encode_binaural(traj, mono, sofa_path=...)` | KEMAR SOFA (user-supplied) |
| FOA (AmbiX order-1) | `render.encode_foa(traj, mono)` | ACN channel order, SN3D normalisation |
| HOA (AmbiX order N) | `render.encode_hoa(traj, mono, order=N)` | Returns `(samples, (N+1)²)` float32 |
| CSV automation lanes | `export.to_csv(traj, path)` | Reaper / Pro Tools importable |
| OSC bundle file | `export.to_osc_file(traj, path)` | stdlib-only, no python-osc needed |
| OSC UDP stream | `export.stream_osc(traj, host, port)` | Requires `[osc]` extra |

---

## Phase 5 Status (as of 2026-05-01)

Phase 5 distils ClaudeBackend outputs into a compact local model so inference
requires no API key and runs on a consumer GPU (tested on RTX 2080 Ti).

| Sub-phase | Status | Notes |
|---|---|---|
| 5a — OOD eval harness | SHIPPED | 31 OOD prompts, rule-based + LLM judge |
| 5b — Dataset synthesis + training scaffold | SHIPPED | 690-record JSONL, QLoRA r=16 |
| 5c §0 — LocalBackend wiring | SHIPPED | `run_synth --resample` integration |
| 5c §1 — AC measurement | MISSED | mean_mae=1.56 rad (run3). Root cause: data volume + category imbalance. Option C (3000+ records) planned. |

**Tests**: `pytest tests/ -q -m 'not live'` → 283 passed, 1 skipped (all offline).

---

## Running Tests

```bash
# All offline tests
pytest tests/ -q -m 'not live'

# Single module
pytest tests/test_judge.py -v

# Live tests (require ANTHROPIC_API_KEY + budget)
pytest tests/ -m live
```

---

## Repository Layout

```
claude_text2traj/      # main package
  dsp/                 # densify, distance_to_gain, smooth_one_pole, unwrap_az
  render/              # binaural, foa, hoa
  export/              # csv, osc_file, stream_osc
  local_backend.py     # LocalBackend (Qwen2.5 + LoRA)
eval/                  # OOD eval, judge, az_mae, dataset synthesis
train/                 # QLoRA training scaffold + adapter checkpoints
tests/                 # 283 offline tests
  fixtures/            # ood_prompts.json (31 entries, 5 categories)
docs/                  # lab reports, ADRs
```

---

## License

MIT — see `LICENSE`.

KEMAR SOFA file is **not** bundled.  Point `sofa_path` at your local copy.
scipy, transformers, peft, and other dependencies carry their own licences.
