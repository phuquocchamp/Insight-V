# Insight-V

Long-chain visual reasoning with Multimodal Large Language Models (CVPR 2025 Highlight).

[![Paper](https://img.shields.io/badge/Insight_V-paper-green)](https://arxiv.org/abs/2411.14432)
[![Checkpoints](https://img.shields.io/badge/Insight_V-checkpoints-blue)](https://huggingface.co/collections/THUdyh/insight-v-673f5e1dd8ab5f2d8d332035)

## What is Insight-V

Insight-V decomposes visual reasoning into two specialized agents derived from the same base model:

1. **Reason agent** — generates a step-by-step `<thoughts>…</thoughts>` chain given an image + question
2. **Summary agent** — verifies the chain and produces a clean final answer (ignores the chain if it is wrong)

<div align=center>
<img src="docs/figures/multi-agent.png" width="600px">
</div>

Training uses a two-stage pipeline: **SFT** (supervised fine-tuning) followed by **DPO** (direct preference optimization) on the reason model.

<div align=center>
<img src="docs/figures/data-generation.png" width="600px">
</div>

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

| File | Contents |
|---|---|
| [`docs/explain/2026-05-01-dev_workflow.md`](docs/explain/2026-05-01-dev_workflow.md) | Full setup and pipeline walkthrough |
| [`docs/explain/2026-05-01-docker_for_insight_v.md`](docs/explain/2026-05-01-docker_for_insight_v.md) | Docker setup and troubleshooting |
| [`docs/explain/2026-05-01-project_structure_refactor.md`](docs/explain/2026-05-01-project_structure_refactor.md) | Structure analysis and refactor proposal |
| [`docs/explain/2026-04-30-insight-v-architecture-and-code.md`](docs/explain/2026-04-30-insight-v-architecture-and-code.md) | Model and system architecture reference |
| [`ARCHITECTURES.MD`](ARCHITECTURES.MD) | Architecture diagrams and design decisions |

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
