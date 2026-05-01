# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Insight-V is a research project (CVPR 2025 Highlight) exploring long-chain visual reasoning with Multimodal Large Language Models (MLLMs). It introduces:
1. A scalable data generation pipeline for high-quality reasoning data
2. A multi-agent system decomposing visual reasoning into two specialized agents (reasoning + summarization)
3. A two-stage training pipeline (SFT + DPO) to enhance visual reasoning

The codebase is built on top of [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT). Model checkpoints are on HuggingFace: `THUdyh/insight-v-*`.

## Key Commands

### Training

**Stage 1 — SFT (Reason model):**
```bash
bash scripts/insight-v/llava_next_reason.sh
```

**Stage 1 — SFT (Summary model):**
```bash
bash scripts/insight-v/llava_next_summary.sh
```

**Stage 2 — DPO:**
```bash
bash scripts/insight-v/llava_dpo.sh
```

All training scripts use `torchrun` with DeepSpeed ZeRO-3 (`scripts/zero3.json`). Multi-node training is supported via `$MASTER_ADDR`, `$nnode`, and `$nrank` environment variables. The core training entrypoints are `llava/train/train_mem.py` (SFT) and `llava/train/train_dpo.py` (DPO).

### Inference

**Reason model only (produces `<thoughts>...</thoughts>` chain):**
```bash
python infer_reason_model.py
```

**Summary model only:**
```bash
python infer_summary_model.py
```

**Full multi-agent pipeline (reason → summarize):**
```bash
python infer_two_models.py
```

Before running inference, edit the `pretrained=` path in each script to point to your local checkpoint directory.

**Data generation** (requires Qwen2-VL via vLLM):
```bash
python data_generation/data_generation.py
```
Edit `MODEL_PATH` at the top of the file.

**Data quality assessment:**
```bash
python data_check.py
```
Edit `LLM_PATH` and `data_paths` at the top of the file.

## Architecture

### Model Architecture (`llava/model/`)

The model follows the LLaVA architecture: vision encoder → projector → LLM.

- **`llava_arch.py`** — `LlavaMetaModel` / `LlavaMetaForCausalLM`: base classes wiring vision tower, resampler, and projector together. All language-model backends inherit from these.
- **`language_model/`** — Per-LLM integrations: `llava_llama.py`, `llava_qwen.py`, `llava_mistral.py`, etc. Each file defines a `LlavaXxxConfig` and `LlavaXxxForCausalLM`.
- **`multimodal_encoder/`** — Vision encoder backends: CLIP, SigLIP, EVA-CLIP, OpenCLIP. `builder.py` selects the right encoder from model config.
- **`multimodal_projector/`** — MLP or pooler projectors mapping vision features to LLM token space.
- **`multimodal_resampler/`** — Optional resamplers (Perceiver, QFormer, spatial pooling) for reducing vision token count.
- **`builder.py`** — `load_pretrained_model()`: single entry point for loading any supported model; detects LoRA, 8-bit/4-bit quantization, and "insight"/"llava" model names.

### Multi-Agent System

The two-agent setup derives both agents from a single base model trained with different objectives:

- **Reason model** (`infer_reason_model.py`): prompted with `"...Only provide the reasoning process."` — outputs a `<thoughts>...</thoughts>` XML block.
- **Summary model** (`infer_summary_model.py` / `infer_two_models.py`): receives the original question plus the extracted reasoning chain and decides whether to trust it or answer independently.

The conversation template for both agents is `llava_llama_3` (defined in `llava/conversation.py`). Token preprocessing uses `preprocess_llama3()` in the inference scripts to handle LLaMA-3 chat format manually (avoids double-BOS issue with `apply_chat_template`).

### Training Pipeline

- **SFT** (`llava/train/train_mem.py`): standard supervised fine-tuning. Key flag `--mm_use_think_token True` enables the `<thoughts>` special token used by the reason model.
- **DPO** (`llava/train/train_dpo.py`): uses `LLaVADPOTrainer` and requires `DPO_FORWARD=1` env var. Data format: chosen/rejected reasoning pairs.
- **`mm_tunable_parts`**: controls which components are unfrozen. Typical setting for both stages: `"mm_mlp_adapter,mm_language_model"`.

### Data Generation (`data_generation/data_generation.py`)

Uses Qwen2-VL via vLLM to iteratively generate step-by-step reasoning in JSON format (`title`/`content`/`next_action`), looping up to 15 steps until `"final_answer"`. Output is scored by `data_check.py` using an LLM judge.

### Evaluation (`llava/eval/`)

- `model_vqa.py` — VQA benchmark runner
- `evaluate_interleave.py` — interleaved image-text evaluation

External evaluation is handled by [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).

## Important Notes

- `llava/conversation.py` auto-loads the LLaMA-3 tokenizer from `lmms-lab/llama3-llava-next-8b` at import time — this requires network access or a local cache on first use.
- All inference scripts hardcode `device='cuda'` and cast tensors to `bfloat16` — GPU is required.
- Model paths in inference scripts (`/path/to/reason_model`, `/path/to/summary_model`) and data paths in training scripts must be set manually before running.
