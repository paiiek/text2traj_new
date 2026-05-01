"""Training data utilities for QLoRA distillation.

Provides:
  - load_jsonl: read JSONL records from disk
  - DistillDataset: torch Dataset with user-token masking
  - collate_fn: left-pad batch to max length
"""
from __future__ import annotations

# Must match _SYSTEM_PROMPT in claude_text2traj/backends/local.py exactly
_SYSTEM_PROMPT = (
    "Output spatial audio trajectory JSON only. No text explanations.\n"
    'Required format: {"sources": [{"label": "name", "keyframes": '
    '[{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}]}]}\n'
    "az: azimuth radians [-π, π], el: elevation [-π/2, π/2], "
    "dist: [0,1], gain: [0,1], t: seconds ≥ 0, strictly increasing."
)

import json
from pathlib import Path
from typing import Any

# torch is a heavy optional dep; import lazily inside classes/functions
# so this module stays importable without torch installed.


def load_jsonl(path: str | Path) -> list[dict]:
    """Read JSONL file, skipping blank lines.

    Raises ValueError on malformed JSON lines.
    """
    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Bad JSON at {path}:{lineno}: {exc}"
                ) from exc
    return records


class DistillDataset:
    """torch.utils.data.Dataset for supervised distillation.

    Each record must have a ``messages`` key with at least two entries:
    ``[{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]``.

    Labels are masked to -100 for the user (prompt) portion so loss is
    computed only on the assistant reply.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: Any,
        max_length: int = 512,
    ) -> None:
        import torch  # lazy — only needed when Dataset is actually constructed

        self._torch = torch
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.items: list[dict] = []

        for record in records:
            messages = record["messages"]
            user_content = next(
                m["content"] for m in messages if m["role"] == "user"
            )
            assistant_content = next(
                m["content"] for m in messages if m["role"] == "assistant"
            )

            # Build prompt and full text using chat template when available
            prompt_messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                prompt_text = tokenizer.apply_chat_template(
                    prompt_messages, tokenize=False, add_generation_prompt=True
                )
                full_messages = prompt_messages + [
                    {"role": "assistant", "content": assistant_content}
                ]
                full_text = tokenizer.apply_chat_template(
                    full_messages, tokenize=False, add_generation_prompt=False
                )
            else:
                prompt_text = f"User: {user_content}\nAssistant: "
                full_text = prompt_text + assistant_content

            # Tokenize full sequence
            full_enc = tokenizer(
                full_text,
                truncation=True,
                max_length=max_length,
                return_tensors=None,  # plain lists
            )
            input_ids = full_enc["input_ids"]

            # Find split point by tokenizing just the prompt portion
            prompt_enc = tokenizer(
                prompt_text,
                truncation=True,
                max_length=max_length,
                return_tensors=None,
            )
            split = len(prompt_enc["input_ids"])

            labels = list(input_ids)
            # Mask prompt tokens
            for i in range(min(split, len(labels))):
                labels[i] = -100

            attention_mask = full_enc.get(
                "attention_mask", [1] * len(input_ids)
            )

            self.items.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "attention_mask": torch.tensor(
                        attention_mask, dtype=torch.long
                    ),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def collate_fn(batch: list[dict]) -> dict:
    """Left-pad input_ids, labels, attention_mask to max length in batch."""
    import torch  # lazy

    max_len = max(item["input_ids"].shape[0] for item in batch)

    padded_input_ids = []
    padded_labels = []
    padded_attention_mask = []

    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        padded_input_ids.append(
            torch.cat(
                [torch.zeros(pad_len, dtype=torch.long), item["input_ids"]]
            )
        )
        padded_labels.append(
            torch.cat(
                [
                    torch.full((pad_len,), -100, dtype=torch.long),
                    item["labels"],
                ]
            )
        )
        padded_attention_mask.append(
            torch.cat(
                [torch.zeros(pad_len, dtype=torch.long), item["attention_mask"]]
            )
        )

    return {
        "input_ids": torch.stack(padded_input_ids),
        "labels": torch.stack(padded_labels),
        "attention_mask": torch.stack(padded_attention_mask),
    }
