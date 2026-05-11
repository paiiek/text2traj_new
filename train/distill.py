"""QLoRA distillation training script.

Top-level imports: only stdlib + typing.
All heavy deps (torch, transformers, peft) are imported lazily inside functions
so that ``import train.distill`` works without any ML libraries installed.

CLI usage:
    python -m train.distill --data eval/train_data.jsonl \\
        --output-dir train/adapters/run1 --limit 100
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def build_model_and_tokenizer(
    model_id: str,
    *,
    lora_r: int = 16,
    lora_alpha: int = 32,
    target_modules: list[str] | str = ("q_proj", "v_proj"),
    device_map: str = "auto",
    resume_adapter: str | Path | None = None,
) -> tuple[Any, Any]:
    """Load 4-bit quantized base model and inject LoRA adapters.

    If ``resume_adapter`` is set, the LoRA weights are loaded from that path
    (trainable mode) instead of being initialised from scratch.

    Returns (model, tokenizer).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import]
    from peft import LoraConfig, get_peft_model, TaskType  # type: ignore[import]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    import torch
    n_gpus = torch.cuda.device_count()
    max_memory = {i: "10GiB" for i in range(n_gpus)}
    max_memory["cpu"] = "30GiB"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        max_memory=max_memory,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    if resume_adapter:
        from peft import PeftModel  # type: ignore[import]
        model = PeftModel.from_pretrained(
            model, str(resume_adapter), is_trainable=True
        )
        print(f"[distill] resumed LoRA from {resume_adapter}")
    else:
        if isinstance(target_modules, tuple):
            target_modules = list(target_modules)
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    return model, tokenizer


def train(
    data_path: str | Path,
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    *,
    output_dir: str | Path = "train/adapters",
    lora_r: int = 16,
    lora_alpha: int = 32,
    target_modules: list[str] | str = ("q_proj", "v_proj"),
    max_length: int = 512,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr_warmup: float = 2e-4,
    lr_main: float = 1e-4,
    epochs: int = 3,
    save_steps: int = 100,
    limit: int | None = None,
    seed: int = 42,
    resume_adapter: str | Path | None = None,
    start_epoch: int = 1,
    resume_step: int = 0,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> Path:
    """Full QLoRA training loop.

    Returns path to the final saved adapter directory.
    """
    import torch  # noqa: F401
    from torch.utils.data import DataLoader

    from train.data import load_jsonl, DistillDataset, collate_fn

    torch.manual_seed(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    records = load_jsonl(data_path)
    if limit is not None:
        records = records[:limit]

    if len(records) < 1:
        raise ValueError(f"No records loaded from {data_path}")

    # 2. Build model + tokenizer
    model, tokenizer = build_model_and_tokenizer(
        model_id,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        resume_adapter=resume_adapter,
    )

    # 2b. Optional W&B init (NOOP if wandb_project is None or wandb missing).
    wandb_run = None
    if wandb_project:
        try:
            import wandb  # type: ignore[import]
            wandb_run = wandb.init(
                project=wandb_project,
                name=wandb_run_name,
                config={
                    "model_id": model_id,
                    "data_path": str(data_path),
                    "n_records": len(records),
                    "lora_r": lora_r,
                    "lora_alpha": lora_alpha,
                    "target_modules": target_modules,
                    "max_length": max_length,
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "lr_warmup": lr_warmup,
                    "lr_main": lr_main,
                    "epochs": epochs,
                    "save_steps": save_steps,
                    "seed": seed,
                    "resume_adapter": str(resume_adapter) if resume_adapter else None,
                    "start_epoch": start_epoch,
                    "resume_step": resume_step,
                },
            )
            print(f"[distill] wandb run: {wandb_run.url}")
        except Exception as e:  # noqa: BLE001
            print(f"[distill] wandb init failed ({e!r}); continuing without wandb")
            wandb_run = None

    # 3. Dataset + DataLoader
    dataset = DistillDataset(records, tokenizer, max_length=max_length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    # 4. Optimizer — single param group; we swap lr per epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_warmup)

    global_step = int(resume_step)

    for epoch in range(start_epoch, epochs + 1):
        # Adjust LR: warmup lr for epoch 1, main lr after
        lr = lr_warmup if epoch == 1 else lr_main
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        accum_loss = torch.tensor(0.0)

        for step, batch in enumerate(loader, 1):
            # Move batch to model device
            try:
                device = next(model.parameters()).device
                batch = {k: v.to(device) for k, v in batch.items()}
            except Exception:  # noqa: BLE001
                pass

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss / grad_accum
            loss.backward()
            accum_loss = accum_loss + loss.detach()

            if step % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                step_loss = float(accum_loss.item()) * grad_accum
                accum_loss = torch.tensor(0.0)
                print(
                    f"[distill] step={global_step} epoch={epoch} loss={step_loss:.4f}",
                    flush=True,
                )

                if wandb_run is not None:
                    wandb_run.log(
                        {"train/loss": step_loss, "train/lr": lr, "epoch": epoch},
                        step=global_step,
                    )

                if global_step % save_steps == 0:
                    ckpt_dir = output_dir / f"step{global_step}"
                    model.save_pretrained(str(ckpt_dir))
                    print(f"[distill] saved checkpoint → {ckpt_dir}")

        print(f"[distill] epoch {epoch}/{epochs} done  lr={lr}")
        if wandb_run is not None:
            wandb_run.log({"epoch_done": epoch, "epoch_lr": lr}, step=global_step)

    # 5. Final save
    final_dir = output_dir / f"final_epoch{epochs}"
    model.save_pretrained(str(final_dir))
    print(f"[distill] final adapter saved → {final_dir}")

    if wandb_run is not None:
        wandb_run.summary["final_adapter"] = str(final_dir)
        wandb_run.summary["final_global_step"] = global_step
        wandb_run.finish()

    return final_dir


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QLoRA distillation trainer")
    p.add_argument("--data", required=True, help="Path to training JSONL")
    p.add_argument(
        "--model-id",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="HF model ID",
    )
    p.add_argument("--output-dir", default="train/adapters", help="Output dir for adapters")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument(
        "--target-modules",
        default="q_proj,v_proj",
        help=(
            "LoRA target modules. Comma-separated module names "
            "(e.g. 'q_proj,v_proj') or PEFT literal 'all-linear'."
        ),
    )
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-warmup", type=float, default=2e-4)
    p.add_argument("--lr-main", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-adapter", default=None,
                   help="Path to existing LoRA adapter; resumes weights instead of init.")
    p.add_argument("--start-epoch", type=int, default=1,
                   help="Skip epochs < start-epoch (for resume).")
    p.add_argument("--resume-step", type=int, default=0,
                   help="Initial global_step value (for unique checkpoint dirs).")
    p.add_argument("--wandb-project", default=None,
                   help="If set, log training to this W&B project.")
    p.add_argument("--wandb-run-name", default=None,
                   help="W&B run name (default: auto).")
    return p


def _parse_target_modules(raw: str) -> list[str] | str:
    """Parse --target-modules CLI value.

    "all-linear" passes through as the PEFT literal; comma-separated names
    become a list. Default "q_proj,v_proj" yields ["q_proj","v_proj"] —
    bit-identical to the prior hardcoded LoraConfig.
    """
    if raw == "all-linear":
        return "all-linear"
    return [m.strip() for m in raw.split(",") if m.strip()]


if __name__ == "__main__":
    args = _build_parser().parse_args()
    train(
        data_path=args.data,
        model_id=args.model_id,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=_parse_target_modules(args.target_modules),
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_warmup=args.lr_warmup,
        lr_main=args.lr_main,
        epochs=args.epochs,
        save_steps=args.save_steps,
        limit=args.limit,
        seed=args.seed,
        resume_adapter=args.resume_adapter,
        start_epoch=args.start_epoch,
        resume_step=args.resume_step,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )
