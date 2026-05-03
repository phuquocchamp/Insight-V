# Insight-V

Long-chain visual reasoning with Multimodal Large Language Models (CVPR 2025 Highlight).

[![Paper](https://img.shields.io/badge/Insight_V-paper-green)](https://arxiv.org/abs/2411.14432)
[![Checkpoints](https://img.shields.io/badge/Insight_V-checkpoints-blue)](https://huggingface.co/collections/THUdyh/insight-v-673f5e1dd8ab5f2d8d332035)

## Contents

| Section | What you'll find |
|---|---|
| [Problem](#problem) | Why existing MLLMs fail at visual reasoning |
| [Solution](#solution) | Three contributions: data pipeline, multi-agent system, SFT + DPO |
| [Architecture](#architecture) | Mermaid diagrams: system overview, base model, inference pipeline, training flow |
| [Requirements](#requirements) | Python / CUDA versions and install commands |
| [Checkpoints](#checkpoints) | Download commands for pretrained model weights |
| [Inference](#inference) | Run the two-agent pipeline or individual agents |
| [Training](#training) | SFT and DPO training commands, multi-node setup |
| [Data Generation](#data-generation) | Generate your own reasoning chains with Qwen2-VL |
| [Docker](#docker) | Reproducible container-based setup for teammates |
| [Documentation](#documentation) | Links to detailed explainer docs and glossary |
| [Results](#results) | Benchmark result figures |
| [Citation](#citation) | BibTeX entry |

> **New to the terminology?** See the [Acronym Glossary](docs/explain/2026-05-01-glossary.md) for plain-English definitions of every abbreviation used in this project (MLLM, VQA, SFT, DPO, CLIP, ZeRO, etc.).

## Problem

Current Multimodal Large Language Models (MLLMs) struggle with complex visual reasoning for two reasons:

1. **No long-chain reasoning data.** Existing VQA datasets only provide short answers. There is no scalable way to produce high-quality, step-by-step visual reasoning chains at scale.
2. **Single-model bottleneck.** A single model is asked to both _reason deeply_ and _produce a clean answer_ — two objectives that conflict. Deep reasoning produces verbose, exploratory chains; clean answering requires concise, decisive output. Forcing one model to do both degrades performance on both.

## Solution

Insight-V addresses both problems with three contributions:

**1. Scalable data generation pipeline**
Uses Qwen2-VL (via vLLM) to iteratively generate structured reasoning chains in up to 15 steps, each producing `{title, content, next_action}` JSON. A separate LLM judge scores each sample against ground truth — only high-quality chains are kept for training.

**2. Multi-agent system — decompose the task**
Two agents are derived from the _same_ base model and trained with different objectives:

- **Reason agent** — trained to produce deep `<thoughts>…</thoughts>` chains
- **Summary agent** — trained to verify the chain and extract a clean final answer (or answer independently if the chain is wrong)

**3. Two-stage training — SFT then DPO**
Stage 1 (SFT) teaches each agent _how_ to behave. Stage 2 (DPO) refines the reason agent using chosen/rejected reasoning pairs — rewarding correct chains without needing additional labeled data.

## Architecture

### System Overview

```mermaid
flowchart TD
    A[Raw VQA Data] --> B[Data Generation Pipeline<br>Qwen2-VL via vLLM]
    B --> C[LLM Judge Quality Filter<br>data_check.py]
    C --> D1[SFT Reason Data<br>chosen/rejected pairs]
    C --> D2[SFT Summary Data]

    D1 --> E1[Stage 1-A — SFT<br>Reason Model]
    D2 --> E2[Stage 1-B — SFT<br>Summary Model]
    E1 --> F[Stage 2 — DPO<br>Reason Model]

    F --> G[Inference Pipeline]
    E2 --> G
```

### Base Model (LLaVA-NeXT)

```mermaid
flowchart TD
    IMG[Image Input] --> VE[Vision Encoder<br>CLIP ViT-L/14-336<br>frozen during training]
    VE -->|patch features| RS[Resampler<br>IdentityMap by default]
    RS --> PROJ[Multimodal Projector<br>mlp2x_gelu<br>Linear → GELU → Linear<br>trained]
    PROJ -->|vision tokens| LLM[Language Model<br>LLaMA-3 8B<br>trained]
    TXT[Text Tokens] --> LLM
    LLM --> OUT[Output]
```

> AnyRes tiling: input images are split into up to a 3×3 grid of sub-patches + one global thumbnail. Each patch is independently encoded, then merged with `spatial_unpad` to remove tiling-induced padding.

### Multi-Agent Inference Pipeline

```mermaid
sequenceDiagram
    participant U as User
    participant R as Reason Agent
    participant S as Summary Agent

    U->>R: image + question +<br>"Only provide the reasoning process."
    R->>R: generate step-by-step chain<br>temp=0.2, max_tokens=4096
    R-->>S: <thoughts> ... </thoughts>
    U->>S: image + original question +<br>extracted reasoning chain
    S->>S: verify chain correctness<br>if correct → summarise<br>if wrong  → answer directly
    S-->>U: Final Answer
```

### Training Pipeline

```mermaid
flowchart LR
    BASE[Base LLaVA-NeXT<br>LLaMA-3 8B] -->|SFT Stage 1-A<br>reasoning-chain data<br>2 epochs, lr=5e-6| RM_SFT[Reason Model<br>SFT checkpoint]
    BASE -->|SFT Stage 1-B<br>summarisation data<br>1 epoch, lr=1e-5| SM[Summary Model<br>final checkpoint]
    RM_SFT -->|DPO Stage 2<br>chosen / rejected pairs<br>2 epochs, lr=5e-6| RM_DPO[Reason Model<br>DPO checkpoint ✓]
```

Both SFT stages use DeepSpeed ZeRO-3, 8 GPUs, `model_max_length=12288`, Flash Attention 2, and freeze the vision tower — only the MLP projector and LLM weights are updated.

## Requirements

- Python 3.10, CUDA 12.1
- 1 GPU for inference, 8 GPUs per node for training

```bash
conda create -n insight-v python=3.10 && conda activate insight-v
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install flash-attn==2.5.7 --no-build-isolation
pip install transformers==4.40.0 deepspeed==0.12.2 accelerate==0.29.3 peft==0.4.0 \
    datasets==2.16.1 safetensors==0.4.3 sentencepiece==0.1.99 \
    einops==0.6.1 einops-exts==0.0.4 timm==0.9.16 open-clip-torch==2.24.0 \
    pillow==10.3.0 numpy==1.26.4 bitsandbytes==0.41.0
```

## Checkpoints

Download from HuggingFace before running inference or training:

```bash
huggingface-cli download THUdyh/insight-v-reason  --local-dir models/insight-v-reason
huggingface-cli download THUdyh/insight-v-summary --local-dir models/insight-v-summary
```

## Inference

Edit the `pretrained=` paths at the top of each script before running.

**Two-agent pipeline (recommended):**

```bash
# Edit pretrained= paths in infer_two_models.py first
python infer_two_models.py
```

**Reason agent only** (outputs raw `<thoughts>` chain):

```bash
python infer_reason_model.py
```

**Summary agent only:**

```bash
python infer_summary_model.py
```

## Training

Edit `--model_name_or_path` and `--data_path` in each script before running.

**Stage 1 — SFT Reason model:**

```bash
bash scripts/insight-v/llava_next_reason.sh
```

**Stage 1 — SFT Summary model:**

```bash
bash scripts/insight-v/llava_next_summary.sh
```

**Stage 2 — DPO (starts from the SFT reason checkpoint):**

```bash
bash scripts/insight-v/llava_dpo.sh
```

All scripts use `torchrun` with DeepSpeed ZeRO-3. For multi-node runs:

```bash
export MASTER_ADDR=<head_node_ip>
export nnode=<num_nodes>
export nrank=<current_node_rank>
bash scripts/insight-v/llava_next_reason.sh
```

## Data Generation

Requires Qwen2-VL served via vLLM. Edit `MODEL_PATH` at the top of the file.

```bash
python data_generation/data_generation.py   # generates reasoning chains
python data_check.py                        # LLM-judge quality scoring
```

## Docker

Build and run any stage without manual environment setup:

```bash
docker compose build train
docker compose run --rm train bash scripts/insight-v/llava_next_reason.sh

docker compose build infer
docker compose run --rm infer python infer_two_models.py
```

See [`docs/explain/2026-05-01-docker_for_insight_v.md`](docs/explain/2026-05-01-docker_for_insight_v.md) for the full guide.

## Documentation

| File                                                                                                                       | Contents                                   |
| -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [`docs/explain/2026-05-01-glossary.md`](docs/explain/2026-05-01-glossary.md)                                               | Acronym glossary — plain-English definitions for every abbreviation |
| [`docs/explain/2026-05-01-sft-and-dpo-explained.md`](docs/explain/2026-05-01-sft-and-dpo-explained.md)                     | SFT and DPO explained from basics to Insight-V |
| [`docs/explain/2026-05-01-dev_workflow.md`](docs/explain/2026-05-01-dev_workflow.md)                                       | Full setup and pipeline walkthrough        |
| [`docs/explain/2026-05-01-docker_for_insight_v.md`](docs/explain/2026-05-01-docker_for_insight_v.md)                       | Docker setup and troubleshooting           |
| [`docs/explain/2026-05-01-project_structure_refactor.md`](docs/explain/2026-05-01-project_structure_refactor.md)           | Structure analysis and refactor proposal   |
| [`docs/explain/2026-04-30-insight-v-architecture-and-code.md`](docs/explain/2026-04-30-insight-v-architecture-and-code.md) | Model and system architecture reference    |
| [`docs/explain/2026-05-01-insight-v-pipeline-as-benchmark-wrapper.md`](docs/explain/2026-05-01-insight-v-pipeline-as-benchmark-wrapper.md) | Using Insight-V as a standalone benchmark wrapper with any pretrained VLM |
| [`ARCHITECTURES.MD`](ARCHITECTURES.MD)                                                                                     | Architecture diagrams and design decisions |

## Results

<div align=center>
<img src="docs/figures/visual_reasoning_benchmark.png" width="600px">
</div>
<div align=center>
<img src="docs/figures/general_benchmark.png" width="600px">
</div>

## Citation

```bibtex
@article{dong2024insight,
  title={Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models},
  author={Dong, Yuhao and Liu, Zuyan and Sun, Hai-Long and Yang, Jingkang and Hu, Winston and Rao, Yongming and Liu, Ziwei},
  journal={arXiv preprint arXiv:2411.14432},
  year={2024}
}
```

## Acknowledgements

Built on [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT). Data generation adapted from [g1](https://github.com/bklieger-groq/g1). Evaluation via [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).
