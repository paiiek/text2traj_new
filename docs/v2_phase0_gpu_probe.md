# v2 Phase 0 — GPU Memory Probe: Qwen2.5-7B-Instruct 4-bit

**Date**: 2026-05-02  
**Host**: 2× NVIDIA GeForce RTX 2080 Ti (11264 MiB each)  
**Test**: Load `Qwen/Qwen2.5-7B-Instruct` with BitsAndBytes 4-bit (nf4, double_quant, bfloat16) via `device_map="auto"` + `max_memory={0: "10GiB", 1: "10GiB", "cpu": "30GiB"}`

## Result: OOM

Peak VRAM observed on GPU 1: **10.71 GiB / 10.75 GiB** — 36 MiB remaining when attempting to allocate 130 MiB.

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 130.00 MiB.
GPU 1 has a total capacity of 10.75 GiB of which 36.69 MiB is free.
Including non-PyTorch memory, this process has 10.71 GiB memory in use.
```

Reproduced across 3 attempts (GPU0 single, GPU1 single, both GPUs with max_memory split). All OOM during tensor materialization.

## Analysis

4-bit quantized Qwen2.5-7B appears to load intermediate bf16 tensors before quantization, consuming ~10.7 GB — nearly the full card capacity before training memory (optimizer states, activations) is considered. The `low_cpu_mem_usage=True` flag did not prevent the OOM.

Training would require additional VRAM for:
- LoRA adapter layers (bf16): ~200 MB
- Optimizer states (AdamW on LoRA params): ~50 MB
- Activation memory (per batch): ~500 MB–2 GB

**Conclusion: 7B QLoRA training is NOT feasible on 2×RTX2080Ti (11 GB each).**

## Escape Valve Decision

**Active escape valve: Option C — DPO/ORPO on run5 outputs**

- run5 adapter (`train/adapters/run5/final_epoch3`) produces valid trajectories
- LLM judge scores exist in cache (`eval/results_phase5a_llm.json`)
- Preference pairs can be constructed: high-judge-score vs low-judge-score outputs
- DPO training on LoRA adapters is memory-efficient (same 3B base, same GPU budget)

Option B (7B QLoRA) is **ruled out** for v2. Option C is the escalation path if Phase 3 misses AC-1.
