# Phase 5b — Distillation Infrastructure ADR

> Status: **DRAFT** — written 2026-04-30 once §0 / §1 / §2 offline foundations
> shipped (217 → 251 / 1 skip suite). The §3 "actually train a model" step is
> the next concrete deliverable; this doc decides how.

## Context

Phase 5a §2's first live judge pass (this same day, 2026-04-30) returned **AC
MISSED** — `lower_95_CI = 6.224 < 6.5`, `pass_rate@6.0 = 22/30 = 73.3% < 80%`.
That tells us:

1. The rule-based gate (Phase 5a §1) is too permissive — it green-lighted
   prompts the LLM judge later flagged as structurally broken
   (4 prompts scored 0.00 because az/el/dist/gain were out of range or
   t was non-monotonic, etc.).
2. ClaudeBackend itself isn't a perfect oracle — it produces structurally
   broken outputs ~13% of the time on this OOD slice.
3. The synthesized training set will inherit those flaws unless we filter
   on the *LLM judge*, not just the rule-based gate.

That third point shapes the data pipeline below.

## Decisions

### D1. Repo split — STAY IN MONOREPO

Options:
| | option | verdict |
|---|---|---|
| A | Stay in `claude_text2traj/` monorepo | ✓ |
| B | Sibling `text2traj_v4/` repo | ✗ for now |

Drivers:
- `eval.synth`, `eval.dataset_synth`, `eval.az_mae`, `eval.judge`,
  `eval.llm_judge`, `claude_text2traj.dsp.*`, `claude_text2traj.validate`,
  and the `BackendInterface` are all **shared** between the synth runner,
  the eventual training pipeline, and the eventual `LocalBackend`.
- A sibling repo has to either re-import these via `pip install -e ../claude_text2traj`
  (fragile, and `[render]`/`[osc]` extras complicate it), or duplicate them.
- The training step (LoRA on a 1.5 B model) is **GPU-bound, not code-bound**
  — repo separation gains ~nothing while costing an integration boundary.

Re-evaluate if any of the following becomes true:
- Training adds >300 MB of dependencies (torch + transformers can be that)
  AND `claude_text2traj` users start complaining about install bloat.
- A second model family (e.g., Llama-3-3B) is added.
- Release cadence diverges (e.g., distilled-model-only patch releases).

### D2. Base model — Qwen2.5-1.5B-Instruct

Options:
| | option | verdict |
|---|---|---|
| A | Qwen2.5-1.5B-Instruct | ✓ |
| B | Qwen2.5-3B-Instruct | ✗ — 2× VRAM, marginal-quality gain on this task |
| C | Llama-3.2-1B-Instruct | ✗ — weaker Korean, hurts `kr_en` slice |
| D | Phi-3.5-mini (3.8B) | ✗ — dense; LoRA still expensive; harder Korean |
| E | Distilled-from-scratch | ✗ — 1k training pairs is far below scratch-train budget |

Drivers:
- D2.a — Qwen2.5 has strong Korean coverage (matters for the
  `kr_en` 6/31 slice).
- D2.b — 1.5 B fits in a single 4090 / A10 / A100 with LoRA + 4-bit base
  (~6 GB peak).
- D2.c — Apache-2.0 weights — no licensing tangle for a research demo.
- D2.d — `Qwen2.5-1.5B-Instruct` already speaks the
  "user → assistant → tool_use-like JSON" idiom we need.

### D3. Training method — QLoRA (4-bit base, LoRA adapters)

Options:
| | option | verdict |
|---|---|---|
| A | Full SFT (16-bit) | ✗ — needs 24 GB+ VRAM continuous, slow |
| B | QLoRA (4-bit base, LoRA r=16, BF16 adapters) | ✓ |
| C | DPO / RLHF | ✗ — preference data not collected |
| D | RFT / GRPO with the LLM judge as reward | ✗ — interesting but V2 work |

Drivers:
- D3.a — QLoRA on 1.5B fits in 8 GB VRAM, ~30–60 min per epoch on 1k pairs.
- D3.b — Adapters are <100 MB; trivial to ship next to `LocalBackend`.
- D3.c — RFT-with-LLM-judge is an attractive **follow-up**, not a v1 plan.

### D4. Training stack — HF transformers + peft + accelerate

Stack:
- `transformers >= 4.45` — Qwen2.5 support
- `peft` — LoRA adapter wrapper
- `accelerate` — single-GPU launcher; future-proofs to multi-GPU
- `bitsandbytes` — 4-bit base quantization
- `datasets` — JSONL → tokenized iterator
- `torch >= 2.4`

Skipped:
- **unsloth** — faster but less mainstream; if standard stack proves too
  slow we can swap, but debugging is easier on the standard path.
- **pytorch-lightning** — adds a layer; raw `accelerate` is plenty for one
  short run.

All training deps live behind a `[distill]` extra in `pyproject.toml`. The
core import path stays clean — `import claude_text2traj` does not pull torch.

### D5. Data format — supervised JSONL of (user_text, target_json)

Each training record (one line of JSONL):
```json
{
  "id": "ood-meta-01.v3",
  "messages": [
    {"role": "user", "content": "Listen: a soul drifting from the heavens..."},
    {"role": "assistant", "content": "{\"sources\": [...]}"}
  ],
  "_provenance": {
    "seed_id": "ood-meta-01",
    "axis": 3,
    "category": "metaphor",
    "judge_total": 9.5,
    "llm_judge_score": 9.0,
    "_prompt_version": "2"
  }
}
```

Quality filter: keep only records where **both** `judge_total ≥ 6.0`
(rule-based gate) AND `llm_judge_score ≥ 7.0` (structural-validity backstop).
The Phase 5a §2 result above shows the rule-based gate alone is too lenient.

Loss: only on the assistant content tokens. Prompt is masked with `-100`.

### D6. Synthesis volume — 1000 records minimum, 10 000 target

Rationale:
- 31 OOD seeds × 14 (English) or 11 (Korean) paraphrase variants = up to
  ~430 prompts from `expand_seeds(factor=14)`. That's not enough.
- Layer **prompt-level synthesis on top of paraphrase**: re-run each
  expanded prompt **3–5× with `temperature=0.9`** to harvest different
  ClaudeBackend samples per prompt. Yields ~1.3k–2.2k records before
  quality filtering, ~1k after.
- For 10k target: also expand the seed set (new seeds in `ood_prompts.json`)
  and/or add an LLM-paraphrase axis at the same `expand_seed` API surface.

Cost estimate (Sonnet 4.6, ~1k tokens/call):
- 1k pairs: ~1k API calls ≈ $5–15
- 10k pairs: ~10k API calls ≈ $50–150

Budget gate: **kick off with 1k**, evaluate az MAE, decide whether 10k is
worth the spend.

### D7. Evaluation harness — reuse `eval.az_mae` + `eval.llm_judge`

After training:
1. Load LoRA adapter into Qwen2.5-1.5B-Instruct → `LocalBackend` (Phase 5c §0).
2. Generate OOD outputs via `LocalBackend.generate_sources(text)` over the
   31 held-out OOD seeds (NOT the synthesis set — held-out by construction).
3. Compute:
   - `aggregate_az_mae(local_outputs, claude_outputs)` — the AC metric.
   - `aggregate(llm_judge(p, local_output) for p in fixture)` — same rubric
     as Phase 5a §2, applied to the local model.
4. AC: `aggregate.mean_mae(local) ≤ 1.5 × aggregate.mean_mae(claude)`
   where `claude` is the *frozen* `eval/results_phase5a.json` ClaudeBackend
   output set, so the comparison is reproducible.

The "claude reference" stays frozen at a known `_PROMPT_VERSION` to make
this a stable target.

## Risks & Mitigations

| | risk | mitigation |
|---|---|---|
| R1 | 1k pairs too small → overfits / mode-collapses | (a) prompt-level resampling at `temperature=0.9` for diversity; (b) early-stopping on a held-out 10% slice; (c) LoRA r=16 (small adapter forces generalization) |
| R2 | Qwen-1.5B can't reliably emit valid JSON | post-decode `validate_keyframes` → retry up to 2× via the same `tool_result(is_error=True)` shape `ClaudeBackend` already uses; surfaces in `LocalBackend.generate_sources` |
| R3 | `kr_en` slice underperforms | dedicated AC sub-check: `aggregate_az_mae` restricted to `category == "kr_en"` ≤ 2× claude (looser, but enforced separately) |
| R4 | Structural-validity bugs from training data leak through | quality filter D5 raised to `llm_judge_score ≥ 7.0` (vs the rule-based 6.0); zero-scoring prompts already excluded |
| R5 | GPU not available / spot pre-empted mid-training | save adapter every 100 steps; resume support via `accelerate` |
| R6 | Multi-source prompts (Phase 1 introduced ≥ 2-source emit) underrepresented | when synthesizing, explicitly call `text_to_sources` (not `text_to_traj`) so multi-source structure is captured; current synth runner already does this |
| R7 | Budget overrun on synthesis | hard limit via `--limit=N` in `eval/run_synth.py`; dry-run with `--limit=10` first |
| R8 | Phase 5a §2 AC miss propagates — broken outputs end up in training set | filter by `llm_judge_score`, not just `rule_based_judge`; this requires running `llm_judge` on every kept record (≈ doubles per-record API cost). Acceptable. |

## Sequencing — what ships, in what order

1. **5b §3 — Phase 5a §1 gate hardening** (offline; no API)
   Tighten `_structural_validity` to catch the 4 cases where Claude's
   outputs fooled the rule-based gate. Use the 4 zero-scoring `prompts`
   from `eval/results_phase5a_llm.json` as regression tests.

2. **5b §4 — Live synthesis @ 1k** (live; ~$5–15)
   `python eval/run_synth.py --live --factor=14 --limit=200`
   then `--temperature=0.9 --resample=5` (a flag we'll add) for prompt-level
   diversity. Filter by `judge_total ≥ 6.0 AND llm_judge_score ≥ 7.0`.
   Expected yield: ~1k clean records.

3. **5b §5 — Training stack scaffold** (offline; ~200 LoC)
   `train/distill.py` (new top-level `train/` package) — QLoRA loop with
   `[distill]` extra. Covers: tokenization, packed-batches, LoRA injection,
   accelerate launcher, eval-on-OOD-each-epoch hook.

4. **5b §6 — Train run** (GPU-bound; ~30–60 min on a 4090 / A10)
   Single-epoch warm-up at lr=2e-4, then 3 epochs at lr=1e-4. Save adapter
   to `train/adapters/qwen2.5-1.5b-distill.<sha>/`.

5. **5c §0 — `LocalBackend` wiring** (offline; ~150 LoC)
   Replace the placeholder. Loads the adapter, exposes `generate_sources(text)`,
   reuses `validate_keyframes` + retry loop from `ClaudeBackend`. Stays under
   `[distill]` extra — vanilla install still works.

6. **5c §1 — AC pass** (offline; reuses existing eval)
   Run `aggregate_az_mae(local_outputs, claude_outputs)` and the LLM judge
   over the OOD slice. Decision gate.

## Hardware

Acceptable single-GPU configs:
- **NVIDIA A100 40 GB** — comfortable headroom; fastest
- **NVIDIA A10 / L4 (24 GB)** — fine
- **NVIDIA RTX 4090 (24 GB)** — fine; need to set `--bf16` not `--fp16`
- **NVIDIA RTX 3090 (24 GB)** — workable; will be slower

Spot-rentable on RunPod / Lambda / vast.ai for ~$0.30–1.20/hr. One full
training cycle ≈ 1 hr → ~$0.30–1.20 per attempt.

## Out of scope for Phase 5b

- RLHF / DPO / GRPO — interesting; v2.
- Multi-GPU distributed training — premature; 1.5B + LoRA is single-GPU.
- Quantizing the trained adapter for CPU inference — ship that with `5c §2`.
- A web demo / Gradio UI — vid2spatial / project-page lane, not this one.

## Open questions

1. Do we want a **second** OOD held-out fixture for the training-time
   eval-each-epoch hook, distinct from the 31-prompt fixture? (Yes, probably
   — write `tests/fixtures/ood_prompts_holdout.json` with another 10-15
   prompts before training begins. Cheap to author.)
2. Should the synthesizer **call `llm_judge` inline** (doubling per-record
   API cost but simplifying the pipeline) or write the dataset first then
   judge as a second pass? Recommendation: **two-pass** — synth → judge —
   so a quality threshold change doesn't require re-synthesis.
3. Once trained, do we **also expose `LocalBackend` over HTTP** for vid2spatial
   to call? (Out of scope here; flag for vid2spatial roadmap.)

## Sign-off

| reviewer | role | status |
|---|---|---|
| paiiek | author | ✅ drafted |
| code-reviewer agent | independent review | ⏳ pending — recommend running once D1–D7 are confirmed |
| live AC measurement | empirical verification | ⏳ pending §6 train run |
