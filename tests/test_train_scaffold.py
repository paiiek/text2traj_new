"""Tests for train/ package scaffold — all run without torch/transformers installed."""
from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


SAMPLE_RECORDS = [
    {
        "id": f"rec-{i}",
        "messages": [
            {"role": "user", "content": f"user text {i}"},
            {"role": "assistant", "content": f'{{"sources": [{{"az": {i * 0.1}}}]}}'},
        ],
        "_provenance": {},
    }
    for i in range(5)
]


class FakeTokenizer:
    """Space-split tokenizer stub — returns plain lists, no torch dependency."""

    pad_token = "<pad>"
    eos_token = "<eos>"

    def encode(self, text: str) -> list[int]:
        tokens = text.split()
        return list(range(len(tokens)))

    def __call__(
        self,
        text: str,
        truncation: bool = False,
        max_length: int = 512,
        return_tensors=None,
    ) -> dict:
        ids = self.encode(text)
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


# ---------------------------------------------------------------------------
# load_jsonl tests
# ---------------------------------------------------------------------------

def test_load_jsonl_happy_path(tmp_path):
    f = tmp_path / "data.jsonl"
    _write_jsonl(f, SAMPLE_RECORDS[:3])
    from train.data import load_jsonl
    records = load_jsonl(f)
    assert len(records) == 3
    assert "messages" in records[0]


def test_load_jsonl_skips_blank_lines(tmp_path):
    f = tmp_path / "data.jsonl"
    with open(f, "w") as fh:
        for r in SAMPLE_RECORDS[:3]:
            fh.write(json.dumps(r) + "\n")
            fh.write("\n")  # blank between records
    from train.data import load_jsonl
    records = load_jsonl(f)
    assert len(records) == 3


def test_load_jsonl_bad_json_raises(tmp_path):
    f = tmp_path / "bad.jsonl"
    with open(f, "w") as fh:
        fh.write('{"ok": 1}\n')
        fh.write("not json!!!\n")
    from train.data import load_jsonl
    with pytest.raises(ValueError):
        load_jsonl(f)


# ---------------------------------------------------------------------------
# DistillDataset tests  (require torch — skip if absent)
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch", reason="torch not installed")


def test_distill_dataset_len():
    from train.data import DistillDataset
    ds = DistillDataset(SAMPLE_RECORDS, FakeTokenizer(), max_length=512)
    assert len(ds) == 5


def test_distill_dataset_masks_user_tokens():
    from train.data import DistillDataset

    record = SAMPLE_RECORDS[0]
    tok = FakeTokenizer()

    ds = DistillDataset([record], tok, max_length=512)
    item = ds[0]
    labels = item["labels"].tolist()

    # Determine split: user portion text
    user_text = f"User: {record['messages'][0]['content']}\nAssistant: "
    split = len(tok.encode(user_text))

    # All labels before split must be -100
    assert all(v == -100 for v in labels[:split]), (
        f"Expected first {split} labels to be -100, got {labels[:split]}"
    )
    # At least one label after split should NOT be -100
    assert any(v != -100 for v in labels[split:]), "No non-masked labels found"


def test_collate_fn_pads_to_max_length():
    import torch as th
    from train.data import collate_fn

    batch = [
        {
            "input_ids": th.tensor([1, 2, 3]),
            "labels": th.tensor([1, 2, 3]),
            "attention_mask": th.tensor([1, 1, 1]),
        },
        {
            "input_ids": th.tensor([1, 2, 3, 4, 5]),
            "labels": th.tensor([1, 2, 3, 4, 5]),
            "attention_mask": th.tensor([1, 1, 1, 1, 1]),
        },
    ]
    out = collate_fn(batch)
    assert out["input_ids"].shape == (2, 5)
    assert out["labels"].shape == (2, 5)
    assert out["attention_mask"].shape == (2, 5)


def test_distill_dataset_truncates_to_max_length():
    """Record tokenized to > max_length should be truncated."""
    from train.data import DistillDataset

    # Make a record with lots of words so it exceeds 16 tokens
    long_user = " ".join([f"word{i}" for i in range(100)])
    long_assistant = " ".join([f"ans{i}" for i in range(100)])
    record = {
        "id": "long",
        "messages": [
            {"role": "user", "content": long_user},
            {"role": "assistant", "content": long_assistant},
        ],
    }
    ds = DistillDataset([record], FakeTokenizer(), max_length=16)
    item = ds[0]
    assert item["input_ids"].shape[0] <= 16


# ---------------------------------------------------------------------------
# Import-guard tests  (no torch needed — we mock it away)
# ---------------------------------------------------------------------------

def _import_without_torch(module_name: str) -> None:
    """Import module_name after removing torch from sys.modules and blocking it."""
    # Save state
    saved = {k: v for k, v in sys.modules.items() if k == "torch" or k.startswith("torch.")}

    # Remove torch-related entries
    for key in list(sys.modules.keys()):
        if key == "torch" or key.startswith("torch."):
            del sys.modules[key]

    # Also remove the target module so it re-imports
    if module_name in sys.modules:
        del sys.modules[module_name]

    # Install a blocker
    blocker = types.ModuleType("torch")
    blocker.__spec__ = None  # type: ignore[assignment]

    original_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else None  # type: ignore[union-attr]

    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError(f"Mocked: {name}")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = mock_import
    try:
        importlib.import_module(module_name)
    finally:
        builtins.__import__ = real_import
        # Restore torch
        for k in list(sys.modules.keys()):
            if k == "torch" or k.startswith("torch."):
                del sys.modules[k]
        sys.modules.update(saved)


def test_distill_importable_without_torch():
    _import_without_torch("train.distill")


def test_eval_hook_importable_without_torch():
    _import_without_torch("train.eval_hook")


# ---------------------------------------------------------------------------
# Callable check
# ---------------------------------------------------------------------------

def test_train_module_has_train_function():
    from train.distill import train as train_fn
    assert callable(train_fn)
