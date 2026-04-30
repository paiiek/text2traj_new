"""Per-epoch evaluation hook for QLoRA distillation.

Importable without torch/transformers installed — torch is only needed
when eval_on_ood is actually called.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass


def eval_on_ood(
    model: Any,
    tokenizer: Any,
    fixtures_path: str | Path,
    *,
    n: int = 31,
    max_new_tokens: int = 512,
) -> dict:
    """Run model on OOD fixtures, return aggregate scores.

    Returns dict with keys: ``mean_score``, ``pass_rate``, ``n``.

    Calls ``eval.judge.rule_based_judge`` on each output and aggregates.
    """
    import json  # stdlib — always available

    # Heavy imports are deferred here; this function is only called during training.
    import torch  # noqa: F401 — ensure torch is present

    from eval.judge import rule_based_judge  # type: ignore[import]

    fixtures_path = Path(fixtures_path)
    with open(fixtures_path, encoding="utf-8") as fh:
        fixtures = json.load(fh)

    # Sample up to n fixtures
    fixtures = fixtures[:n]

    scores: list[float] = []
    pass_count = 0

    for fixture in fixtures:
        prompt = fixture.get("prompt", "")
        expected = fixture  # full fixture passed as context to judge

        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]

        # Move to same device as model if possible
        try:
            device = next(model.parameters()).device
            input_ids = input_ids.to(device)
        except Exception:  # noqa: BLE001
            pass

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated = output_ids[0][input_ids.shape[-1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = {}

        result = rule_based_judge(parsed, expected)
        score = result.total if hasattr(result, "total") else 0.0
        scores.append(score)
        if score >= 7.0:  # passing threshold (70% of max 10)
            pass_count += 1

    actual_n = len(scores)
    mean_score = sum(scores) / actual_n if actual_n else 0.0
    pass_rate = pass_count / actual_n if actual_n else 0.0

    return {"mean_score": mean_score, "pass_rate": pass_rate, "n": actual_n}
