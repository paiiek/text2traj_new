"""Evaluation harness — Phase 5a foundation + LLM-as-judge layer.

Public surface
--------------
``rule_based_judge(prompt_meta, output) -> JudgeResult``
    Score a backend output (keyframe list or sources payload) against a fixture
    entry's expectations on a 0–10 scale, with per-criterion breakdown. Pure
    Python, no API calls, deterministic.

``llm_judge(prompt_meta, output, *, client=None, model=..., cache_path=None) -> LLMJudgeResult``
    Phase 5a §2 LLM-as-judge layer. Forces a structured ``emit_judgment``
    tool_use call against Claude Sonnet, with one application-level retry on
    schema-validation failure and an append-only JSONL cache.

``aggregate(results) -> AggregateStats``
    Mean / sample-std / lower 95% CI / pass-rate@6.0 over a list of
    ``LLMJudgeResult``. AC: lower-95-CI ≥ 6.5 AND pass_rate ≥ 0.80.

The rule-based judge is the *gate* layer of Phase 5a. The LLM-as-judge layer
runs only on prompts that pass that gate, so its rubric must be reproducible
and cheap.
"""
from __future__ import annotations

from .az_mae import AggregateMAE, aggregate_az_mae, pairwise_az_mae
from .dataset_synth import SynthesisRecord, SynthesisReport, synthesize
from .judge import JudgeResult, rule_based_judge
from .llm_judge import (
    AggregateStats,
    LLMJudgeResult,
    aggregate,
    judge_prompt_hash,
    llm_judge,
)
from .synth import available_factor, expand_seed, expand_seeds

__all__ = [
    "JudgeResult",
    "rule_based_judge",
    "LLMJudgeResult",
    "AggregateStats",
    "llm_judge",
    "aggregate",
    "judge_prompt_hash",
    "expand_seed",
    "expand_seeds",
    "available_factor",
    "SynthesisRecord",
    "SynthesisReport",
    "synthesize",
    "AggregateMAE",
    "pairwise_az_mae",
    "aggregate_az_mae",
]
