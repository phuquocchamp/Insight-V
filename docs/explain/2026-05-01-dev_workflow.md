# Insight-V: Developer Workflow Guide

## Overview

Insight-V (CVPR 2025 Highlight) is a multimodal visual reasoning system using a two-agent pipeline (Reason + Summary) trained via SFT then DPO. The codebase is built on LLaVA-NeXT.

---

## 1. Setup & Installation

### Hardware Requirements

- NVIDIA GPU(s) with CUDA 12.1+, bfloat16 support (e.g., A100/H100)
- For training: 8 GPUs per node minimum (scripts default to `--nproc_per_node 8`)

### Environment Setup

```bash
# 1. Clone repo
git clone <repo>
cd Insight-V

# 2. Create conda env (Python 3.10+ recommended)
conda create -n insight-v python=3.10 && conda activate insight-v

# 3. Install PyTorch first (CUDA 12.1)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

# 4. Install flash-attention (requires nvcc, compiled from source)
pip install flash-attn==2.5.7

# 5. Install remaining dependencies
pip install -r requirements.txt

# 6. For data generation only: install vLLM
pip install vllm
```

> **Note:** `requirements.txt` is a frozen full environment dump from ByteDance's internal cluster. It includes many internal `byted*` packages that won't install externally. Use it as a reference for key versions and install selectively.

### Key Pinned Versions

| Package | Version |
|---|---|
| `torch` | 2.1.2 |
| `transformers` | 4.40.0.dev0 |
| `deepspeed` | 0.12.2 |
| `flash-attn` | 2.5.7 |
| `accelerate` | 0.29.3 |
| `peft` | 0.4.0 |

---

## 2. Complete Development Flow

```
Raw VQA Data
     │
     ▼
[STAGE 0]  Data Generation        ← data_generation/data_generation.py
     │     (Qwen2-VL via vLLM)
     │     Produces: JSON with step-by-step reasoning chains
     │
     ▼
[STAGE 0b] Data Quality Check     ← data_check.py
     │     (LLM-as-judge via vLLM)
     │     Filters bad reasoning samples
     │
     ▼
[STAGE 1a] SFT — Reason Model     ← scripts/insight-v/llava_next_reason.sh
     │     Base: LLaMA-3 + LLaVA-NeXT weights
     │     Trains: MLP adapter + LLM (frozen vision tower)
     │     Output: checkpoints_new/llama3-llava-next-reason/
     │
     ▼
[STAGE 1b] SFT — Summary Model    ← scripts/insight-v/llava_next_summary.sh
     │     Same base model, different data
     │     Output: checkpoints_new/llama3-llava-next-summary/
     │
     ▼
[STAGE 2]  DPO — Reason Model     ← scripts/insight-v/llava_dpo.sh
     │     Input: SFT reason checkpoint + chosen/rejected pairs
     │     Output: checkpoints_new/llama3-llava-next-reason-dpo/
     │
     ▼
[INFERENCE] Two-Agent Pipeline    ← infer_two_models.py
            Reason model → Summary model
```

---

## 3. Stage-by-Stage Explanation

### Stage 0: Data Generation (`data_generation/data_generation.py`)

- Uses **Qwen2-VL** loaded via **vLLM** for fast batch inference
- Iteratively generates reasoning in JSON steps: `{title, content, next_action}` — up to 15 rounds until `next_action == "final_answer"`
- Output: structured reasoning chains attached to VQA samples
- **Edit before running:** set `MODEL_PATH` at the top of the file

### Stage 0b: Quality Assessment (`data_check.py`)

- Uses another LLM as a judge (text-only, via vLLM) to score generated answers
- Compares model's final answer vs. ground truth — outputs `[1]` (correct) or `[0]` (incorrect)
- Filters/labels data for DPO: correct = chosen, incorrect = rejected
- **Edit before running:** set `LLM_PATH` and `data_paths`

### Stage 1a: SFT — Reason Model (`llava_next_reason.sh`)

```bash
--num_train_epochs 2
--learning_rate 5e-6
--gradient_accumulation_steps 4   # effective batch = 2 * 8 GPUs * 4 = 64
--model_max_length 12288          # long context for reasoning chains
--mm_use_think_token True         # enables <thoughts> special token
--mm_vision_select_layer -1       # uses last layer of vision encoder
```

Trains the model to produce `<thoughts>...</thoughts>` chains. The `mm_vision_select_layer -1` (last layer) is specific to the reason model.

### Stage 1b: SFT — Summary Model (`llava_next_summary.sh`)

```bash
--num_train_epochs 1              # fewer epochs (simpler task)
--learning_rate 1e-5              # higher LR
--gradient_accumulation_steps 1   # no accumulation
--mm_vision_select_layer -2       # uses second-to-last vision layer
```

Trains the model to: receive a `<thoughts>` chain → judge its validity → produce a clean final answer.

### Stage 2: DPO (`llava_dpo.sh`)

```bash
export DPO_FORWARD=1              # enables DPO-specific forward pass
# Uses train_dpo.py instead of train_mem.py
# Input: SFT reason checkpoint
# Data: chosen/rejected reasoning pairs from Stage 0b
```

Refines the reason model using preference optimization — rewarding correct reasoning chains over incorrect ones.

### Inference: Reason Model Only (`infer_reason_model.py`)

```python
# Edit this line:
model = Llava(pretrained="/path/to/reason_model", device='cuda')

# Prompt appends: "...Only provide the reasoning process."
# Output: <thoughts>...</thoughts> block
```

### Inference: Full Two-Agent Pipeline (`infer_two_models.py`)

```python
# Edit these lines:
reason_model = Llava(pretrained="/path/to/reason_model")
summary_model = Llava(pretrained="/path/to/summary_model")

# Pipeline:
# 1. Reason model receives question + image → generates <thoughts> chain
# 2. Extract text between <thoughts>...</thoughts>
# 3. Summary model receives: original_question + reason_chain
# 4. Summary model judges validity of chain → outputs final answer
```

---

## 4. Variables to Edit Before Running

| Script | Variables to Set |
|---|---|
| `llava_next_reason.sh` | `--model_name_or_path`, `--data_path`, `VISION_TOWER` |
| `llava_next_summary.sh` | `--model_name_or_path`, `--data_path` |
| `llava_dpo.sh` | `--model_name_or_path` (SFT checkpoint), `--data_path` |
| `infer_reason_model.py` | `pretrained=` on line 144 |
| `infer_summary_model.py` | `pretrained=` on line 144 |
| `infer_two_models.py` | `pretrained=` on lines 143 & 148 |
| `data_generation/data_generation.py` | `MODEL_PATH` on line 15 |
| `data_check.py` | `LLM_PATH`, `data_paths` on lines 26 & 24 |

Pretrained checkpoints are available on HuggingFace at `THUdyh/insight-v-*`.

---

## 5. Multi-Node Training Setup

All training scripts support multi-node via environment variables:

```bash
export MASTER_ADDR=<head_node_ip>
export nnode=<num_nodes>
export nrank=<current_node_rank>

bash scripts/insight-v/llava_next_reason.sh
```

DeepSpeed ZeRO-3 (`scripts/zero3.json`) shards model parameters, gradients, and optimizer states across all GPUs — required for training 7B+ parameter models at this batch size.

---

## 6. Key Architectural Notes

- **Conversation template:** both agents use `llava_llama_3` (defined in `llava/conversation.py`)
- **Token preprocessing:** `preprocess_llama3()` in inference scripts handles LLaMA-3 chat format manually to avoid a double-BOS bug with `apply_chat_template`
- **`mm_tunable_parts`:** set to `"mm_mlp_adapter,mm_language_model"` in all training stages — the vision tower is always frozen
- **`llava/conversation.py`** auto-loads the LLaMA-3 tokenizer from `lmms-lab/llama3-llava-next-8b` at import time — requires network access or a local cache on first use
- All inference scripts hardcode `device='cuda'` and cast to `bfloat16` — a GPU is required
