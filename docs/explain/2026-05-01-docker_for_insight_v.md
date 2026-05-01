# Docker for Insight-V: Production-Ready Setup

## Why Docker for This Project

Insight-V has one of the most fragile dependency stacks possible for a teammate to reproduce:

| Layer | Exact requirement |
|---|---|
| CUDA toolkit | 12.1.x |
| PyTorch | 2.1.2 |
| flash-attn | 2.5.7 (compiled against torch + CUDA) |
| transformers | 4.40.0.dev0 |
| DeepSpeed | 0.12.2 |
| Python | 3.10 |

A mismatch at any layer causes a silent or cryptic crash. Docker packages all of it into one image that is identical on every machine.

> **Reference:** This setup follows the patterns in [Docker for AI](https://github.com/phuquocchamp/ai-engineering-from-scratch/blob/main/phases/00-setup-and-tooling/07-docker-for-ai/docs/en.md).

---

## Files Added to the Repo

```
Insight-V/
├── Dockerfile.train       ← multi-stage image for SFT + DPO training
├── Dockerfile.infer       ← lighter image for inference
├── docker-compose.yml     ← orchestrates train / infer / datagen services
└── .dockerignore          ← excludes models, data, caches from build context
```

---

## 1. Prerequisites

### Install Docker

```bash
# Ubuntu
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# log out and back in
```

### Install NVIDIA Container Toolkit (Linux with NVIDIA GPU)

```bash
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify GPU access inside a container:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

---

## 2. Image Design

### Two-container strategy

| Image | File | Purpose |
|---|---|---|
| `insight-v-train` | `Dockerfile.train` | SFT + DPO training via torchrun + DeepSpeed |
| `insight-v-infer` | `Dockerfile.infer` | Two-agent inference, data generation, data checking |

### Why separate images?

The training image requires `nvcc` (the CUDA compiler) to build `flash-attn` and `deepspeed`. That compiler adds ~2.5 GB to the image and is useless at inference time. The inference image uses `nvidia/cuda:12.1.1-runtime` (no compiler) and is significantly smaller.

### Multi-stage build in `Dockerfile.train`

```
Stage 1 (builder) — nvidia/cuda:12.1.1-devel
  ↓ compile flash-attn, install all packages
Stage 2 (runtime) — nvidia/cuda:12.1.1-runtime
  ↓ copy only /usr/local/lib and /usr/local/bin from builder
  → final image has no compiler bloat
```

---

## 3. Volume Mount Strategy

Model weights are 14–28 GB. They must **never** be baked into the image — they are mounted at runtime from the host:

```
Host filesystem          Container path     Purpose
─────────────────────    ───────────────    ───────────────────────────────
./                    →  /workspace         Project source code (live mount)
./models/             →  /models            Base + fine-tuned checkpoints
./data/               →  /data              Training / generation data
./checkpoints/        →  /checkpoints       DeepSpeed training output
```

The live mount of `.:/workspace` means you can edit Python files on the host and they take effect immediately inside the container — no rebuild required.

---

## 4. Usage

### Build images

```bash
# Build training image (takes ~20 min first time — compiles flash-attn)
docker compose build train

# Build inference image (faster, no compiler)
docker compose build infer
```

### Prepare model directory

Download checkpoints from HuggingFace into `./models/` before running:

```bash
mkdir -p models/
# Example using huggingface-cli (install with: pip install huggingface_hub)
huggingface-cli download THUdyh/insight-v-reason  --local-dir models/insight-v-reason
huggingface-cli download THUdyh/insight-v-summary --local-dir models/insight-v-summary
```

### Run inference (two-agent pipeline)

```bash
# Edit pretrained= paths in infer_two_models.py first:
#   reason_model  → /models/insight-v-reason
#   summary_model → /models/insight-v-summary

docker compose run --rm infer python infer_two_models.py
```

### Run inference (reason model only)

```bash
docker compose run --rm infer python infer_reason_model.py
```

### Run SFT training (Stage 1 — Reason model)

```bash
# Edit --model_name_or_path and --data_path in the script first
docker compose run --rm train bash scripts/insight-v/llava_next_reason.sh
```

### Run SFT training (Stage 1 — Summary model)

```bash
docker compose run --rm train bash scripts/insight-v/llava_next_summary.sh
```

### Run DPO training (Stage 2)

```bash
docker compose run --rm train bash scripts/insight-v/llava_dpo.sh
```

### Run data generation

```bash
# Edit MODEL_PATH in data_generation/data_generation.py first
docker compose run --rm datagen python data_generation/data_generation.py
```

### Interactive shell inside a container

```bash
# Training container shell (useful for debugging)
docker compose run --rm train bash

# Then inside:
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
```

### Multi-node training

```bash
# On each node, set the required env vars before running compose
export MASTER_ADDR=<head_node_ip>
export nnode=2
export nrank=0   # 0 on head node, 1 on worker node

docker compose run --rm train bash scripts/insight-v/llava_next_reason.sh
```

---

## 5. Key Configuration Details

### `docker-compose.yml` — GPU passthrough

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

This is the Compose v3 equivalent of `--gpus all`. The inference service uses `count: 1` since it only needs one GPU.

### `docker-compose.yml` — shared memory for DeepSpeed

```yaml
shm_size: "16gb"
```

DeepSpeed ZeRO-3 uses NCCL for gradient communication across GPUs. NCCL uses shared memory (`/dev/shm`) for intra-node transfers. The Docker default of 64 MB causes silent hangs or OOM errors during multi-GPU training. `16gb` gives enough headroom for 8-GPU nodes.

### `.dockerignore` — keeping the build context small

The `./models/` and `./data/` directories are excluded from the build context. Without this, every `docker build` would send potentially hundreds of gigabytes of model weights to the Docker daemon, making builds extremely slow.

---

## 6. Troubleshooting Common Errors

| Error | Cause | Fix |
|---|---|---|
| `CUDA not available` inside container | NVIDIA Container Toolkit not installed or not configured | Run `nvidia-ctk runtime configure --runtime=docker && systemctl restart docker` |
| `OSError: libcuda.so.1: cannot open shared object file` | Using `-runtime` image but accessing CUDA ops | Switch base to `nvidia/cuda:12.1.1-devel` |
| `flash_attn` import fails | Compiled against wrong torch/CUDA version | Rebuild image from scratch: `docker compose build --no-cache train` |
| `RuntimeError: NCCL error` during multi-GPU training | `/dev/shm` too small | Ensure `shm_size: "16gb"` is set in compose file |
| `HuggingFace tokenizer network error` | `llava/conversation.py` auto-downloads LLaMA-3 tokenizer | Mount a pre-downloaded HF cache: add `-v ~/.cache/huggingface:/root/.cache/huggingface` |
| Training crashes after `saving checkpoint` | Output directory inside container, not on host | Ensure `./checkpoints:/checkpoints` volume is mounted and `--output_dir /checkpoints/...` in training script |

### Fix for HuggingFace cache (important)

`llava/conversation.py` attempts a network download at import time. Add this volume to avoid re-downloading on every container start:

```yaml
# In docker-compose.yml, under any service's volumes:
volumes:
  - ~/.cache/huggingface:/root/.cache/huggingface
```

Or set the cache directory explicitly:

```yaml
environment:
  - HF_HOME=/models/hf_cache
```

---

## 7. Recommended Directory Layout on Host

```
Insight-V/
├── models/
│   ├── clip-vit-large-patch14-336/   ← vision tower (set as VISION_TOWER)
│   ├── insight-v-reason/             ← downloaded from THUdyh/insight-v-reason
│   ├── insight-v-summary/            ← downloaded from THUdyh/insight-v-summary
│   └── hf_cache/                     ← HuggingFace cache (avoids re-downloads)
├── data/
│   ├── reason_data.json              ← SFT training data for reason model
│   ├── summary_data.json             ← SFT training data for summary model
│   └── dpo_data.json                 ← DPO chosen/rejected pairs
├── checkpoints/                      ← DeepSpeed training output
│   ├── llama3-llava-next-reason/
│   └── llama3-llava-next-reason-dpo/
├── Dockerfile.train
├── Dockerfile.infer
├── docker-compose.yml
└── .dockerignore
```

---

## 8. Concept Summary

```
Without Docker                         With Docker
──────────────────────────────────     ──────────────────────────────────────
Teammate clones repo                   Teammate clones repo
  ↓ installs wrong CUDA                  ↓ docker compose build train
  ↓ pip install fails on flash-attn      ↓ (20 min, once)
  ↓ transformers version mismatch        ↓ docker compose run --rm infer \
  ↓ crashes with cryptic error               python infer_two_models.py
                                          ✓ works identically
```

**Key principle:** models and data live on the host (mounted as volumes) — the image only contains code and dependencies. Rebuild the image as often as needed without re-downloading 28 GB of weights.
