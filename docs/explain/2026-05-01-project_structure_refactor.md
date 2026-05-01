# Project Structure Analysis & Refactor Proposal

## Current State Assessment

### What the current tree looks like

```
Insight-V/                          ← research repo, upstream LLaVA-NeXT fork
│
├── infer_reason_model.py           ← script (flat, root-level)
├── infer_summary_model.py          ← script (flat, root-level)
├── infer_two_models.py             ← script (flat, root-level)
├── data_check.py                   ← script (flat, root-level)
├── data_generation/
│   └── data_generation.py          ← single file, lonely directory
├── example.png                     ← test image at root
├── ARCHITECTURES.MD                ← uppercase, inconsistent naming
├── requirements.txt                ← frozen ByteDance cluster dump
├── Dockerfile.train                ← added by us
├── Dockerfile.infer                ← added by us
├── docker-compose.yml              ← added by us
│
├── llava/                          ← upstream fork (do not rename)
│   ├── model/
│   │   ├── multimodal_encoder/
│   │   │   ├── eva_clip/           ← duplicate of dev_eva_clip
│   │   │   └── dev_eva_clip/       ← another eva_clip copy ("dev"?)
│   │   ...
│   ├── serve/                      ← Gradio server (unused by this project)
│   └── train/
│       ├── train.py
│       └── train_mem.py            ← is just: `from llava.train.train import train`
│
├── scripts/
│   ├── insight-v/                  ← only 3 training shell scripts
│   ├── zero2.json                  ← 5 deepspeed configs, only zero3.json used
│   ├── zero2_fused_adamw.json
│   ├── zero2_offload.json
│   ├── zero3.json                  ← actually used
│   ├── zero3_offload.json
│   └── zero3pp.json
│
└── docs/
    ├── explain/                    ← our added reports
    ├── figures/                    ← figures referenced by README
    ├── papers/
    └── report/
```

---

## Problems Identified

### P1 — Scripts scattered at root level (High impact)

`infer_*.py` and `data_check.py` sit at the repository root alongside `README.md`, `requirements.txt`, and Docker files. A new teammate cannot tell what is a library file vs. a runnable entry point.

### P2 — `data_generation/` is an orphan directory

`data_generation/data_generation.py` is the only file there. `data_check.py` is its logical companion but lives at root. They belong together.

### P3 — Duplicate EVA-CLIP implementations

`llava/model/multimodal_encoder/eva_clip/` and `llava/model/multimodal_encoder/dev_eva_clip/` are two near-identical copies of the EVA-CLIP encoder. The `dev_` prefix suggests one is an experiment that was never cleaned up.

### P4 — `train_mem.py` is a 2-line wrapper with no purpose as a separate file

```python
# train_mem.py — entire file:
from llava.train.train import train
if __name__ == "__main__":
    train()
```

The shell scripts call `train_mem.py` but it just delegates to `train.py`. This is confusing — readers must trace through two files to find the actual entrypoint.

### P5 — DeepSpeed configs mixed with training scripts

`scripts/zero*.json` configs are peer files with shell scripts. Five configs exist; only `zero3.json` is actually referenced. The others are unused upstream variants.

### P6 — `llava/serve/` is dead weight for this project

The `serve/` module contains a Gradio web UI and model worker infrastructure (inherited from LLaVA-NeXT). Insight-V does not use any of it — inference runs via the `infer_*.py` scripts. It adds ~10 files of noise.

### P7 — `example.png` at root, no `assets/` or `examples/` directory

Test images have no home. The infer scripts hardcode `Image.open('example.png')` which only works when run from the repo root.

### P8 — `requirements.txt` is an internal ByteDance cluster dump

Contains `byted*` packages that cannot be installed externally. Teammates will see dozens of pip errors. There is no minimal `requirements.txt` for external users.

### P9 — `ARCHITECTURES.MD` is uppercase + inconsistent casing

All other docs use `.md` (lowercase). This file is also at root instead of in `docs/`.

### P10 — `.gitignore` is nearly empty

Only ignores `__pycache__/` and `.env`. Does not ignore `*.pyc`, model weights, checkpoints, data directories, or OS files. This leads to accidental commits of large files.

---

## Proposed Refactored Structure

```
Insight-V/
│
├── scripts/                        ← all runnable entry points
│   ├── train/                      ← training shell scripts
│   │   ├── sft_reason.sh           (renamed from llava_next_reason.sh)
│   │   ├── sft_summary.sh          (renamed from llava_next_summary.sh)
│   │   └── dpo_reason.sh           (renamed from llava_dpo.sh)
│   └── deepspeed/                  ← configs separated from scripts
│       ├── zero3.json              (primary — used by all training scripts)
│       ├── zero3_offload.json
│       ├── zero3pp.json
│       ├── zero2.json
│       ├── zero2_fused_adamw.json
│       └── zero2_offload.json
│
├── src/                            ← all Python source
│   ├── llava/                      ← upstream library (unchanged internally)
│   │   ├── constants.py
│   │   ├── conversation.py
│   │   ├── mm_utils.py
│   │   ├── utils.py
│   │   ├── model/
│   │   │   ├── llava_arch.py
│   │   │   ├── builder.py
│   │   │   ├── language_model/
│   │   │   ├── multimodal_encoder/
│   │   │   │   ├── builder.py
│   │   │   │   ├── clip_encoder.py
│   │   │   │   ├── siglip_encoder.py
│   │   │   │   ├── open_clip_encoder.py
│   │   │   │   ├── hf_vision.py
│   │   │   │   ├── imagebind.py
│   │   │   │   └── eva_clip/       ← keep ONE copy (remove dev_eva_clip)
│   │   │   ├── multimodal_projector/
│   │   │   └── multimodal_resampler/
│   │   ├── train/
│   │   │   ├── train.py            ← SFT entrypoint
│   │   │   ├── train_dpo.py        ← DPO entrypoint
│   │   │   ├── llava_trainer.py
│   │   │   └── llama_flash_attn_monkey_patch.py
│   │   └── eval/
│   │       ├── model_vqa.py
│   │       └── evaluate_interleave.py
│   │
│   ├── data/                       ← all data pipeline code
│   │   ├── generate.py             (renamed from data_generation.py)
│   │   └── check_quality.py        (renamed from data_check.py)
│   │
│   └── inference/                  ← all inference entry points
│       ├── reason_only.py          (renamed from infer_reason_model.py)
│       ├── summary_only.py         (renamed from infer_summary_model.py)
│       └── pipeline.py             (renamed from infer_two_models.py)
│
├── assets/
│   └── example.png                 (moved from root)
│
├── docker/                         ← all container files
│   ├── Dockerfile.train
│   ├── Dockerfile.infer
│   └── docker-compose.yml
│
├── docs/
│   ├── figures/                    ← images for README
│   ├── papers/                     ← PDF references
│   ├── explain/                    ← our explanatory reports
│   └── architecture.md             (ARCHITECTURES.MD → renamed + moved)
│
├── requirements/
│   ├── requirements.txt            ← minimal external install (new)
│   └── requirements.full.txt       (renamed from requirements.txt — full frozen env)
│
├── .gitignore                      ← expanded (see below)
├── .dockerignore
└── README.md
```

---

## Change-by-Change Rationale

### 1. `infer_*.py` + `data_check.py` → `src/inference/` and `src/data/`

**Before:** 4 scripts dumped at root, no indication they are entry points vs. library code.

**After:** Entry points are explicitly in `src/inference/` and `src/data/`. Any developer opening the repo understands the directory names without reading code.

Rename table:

| Old | New |
|---|---|
| `infer_reason_model.py` | `src/inference/reason_only.py` |
| `infer_summary_model.py` | `src/inference/summary_only.py` |
| `infer_two_models.py` | `src/inference/pipeline.py` |
| `data_generation/data_generation.py` | `src/data/generate.py` |
| `data_check.py` | `src/data/check_quality.py` |

### 2. Remove `dev_eva_clip/` — keep only `eva_clip/`

`dev_eva_clip/` and `eva_clip/` are two copies of the same encoder. The `dev_` prefix was likely a working copy from upstream development. Only `eva_clip/` is referenced by `builder.py`. The `dev_` copy can be deleted.

**Risk:** low — grep confirms `dev_eva_clip` has zero imports in the active codebase.

### 3. Remove `train_mem.py` — point scripts directly at `train.py`

`train_mem.py` is:
```python
from llava.train.train import train
if __name__ == "__main__":
    train()
```

The shell scripts should call `llava/train/train.py` directly. The file adds a confusing layer of indirection with no functionality.

**Change in shell scripts:**
```bash
# Before
llava/train/train_mem.py

# After
llava/train/train.py
```

### 4. Separate DeepSpeed configs from shell scripts

`scripts/zero*.json` and `scripts/insight-v/*.sh` currently live side-by-side. Scripts are executable entry points; JSON configs are configuration. Moving configs to `scripts/deepspeed/` makes the distinction clear.

**Update scripts:**
```bash
# Before
--deepspeed ./scripts/zero3.json

# After
--deepspeed ./scripts/deepspeed/zero3.json
```

### 5. Move Docker files to `docker/`

Three Docker files at root alongside `README.md` adds visual clutter. `docker/` gives them a home without changing the build context (Docker Compose context path is adjusted to `..`).

**Update `docker/docker-compose.yml`:**
```yaml
build:
  context: ..          # one level up from docker/
  dockerfile: docker/Dockerfile.train
```

### 6. Move `example.png` to `assets/`

```python
# Before (works only if CWD is repo root)
image = Image.open('example.png')

# After (works from any directory)
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image = Image.open(os.path.join(REPO_ROOT, 'assets', 'example.png'))
```

### 7. Split `requirements.txt`

Create a minimal external requirements file so teammates don't see `byted*` pip errors:

**`requirements/requirements.txt`** (what teammates actually need):
```
torch==2.1.2
torchvision==0.16.2
transformers==4.40.0
tokenizers==0.15.2
accelerate==0.29.3
deepspeed==0.12.2
peft==0.4.0
flash-attn==2.5.7
datasets==2.16.1
safetensors==0.4.3
sentencepiece==0.1.99
einops==0.6.1
einops-exts==0.0.4
timm==0.9.16
open-clip-torch==2.24.0
pillow==10.3.0
numpy==1.26.4
bitsandbytes==0.41.0
```

**`requirements/requirements.full.txt`**: rename the current `requirements.txt` here for reference.

### 8. Expand `.gitignore`

```gitignore
# Python
__pycache__/
*.pyc
*.pyo
*.egg-info/
dist/
build/
.env

# Models and data (never commit large binary files)
models/
data/
datasets/
checkpoints/
checkpoints_new/
playground/

# Training artifacts
wandb/
runs/
outputs/
*.log

# Jupyter
.ipynb_checkpoints/

# OS
.DS_Store
Thumbs.db
```

---

## Migration Priority

| Priority | Change | Risk | Effort |
|---|---|---|---|
| 1 | Expand `.gitignore` | None | 5 min |
| 2 | Create `requirements/requirements.txt` (minimal) | None | 10 min |
| 3 | Move `infer_*.py` → `src/inference/`, `data_check.py` + `data_generation/` → `src/data/` | Low — update imports | 30 min |
| 4 | Move `example.png` → `assets/`, fix hardcoded paths | Low | 15 min |
| 5 | Rename/move `ARCHITECTURES.MD` → `docs/architecture.md` | None | 2 min |
| 6 | Move Docker files → `docker/`, adjust compose context | Low | 15 min |
| 7 | Separate DeepSpeed configs to `scripts/deepspeed/` | Low — update script paths | 10 min |
| 8 | Remove `train_mem.py`, update script references | Low | 5 min |
| 9 | Delete `dev_eva_clip/` after confirming zero imports | Medium — confirm first | 5 min |
| 10 | Suppress or remove `llava/serve/` from this repo | Medium — upstream diff concern | 20 min |

---

## What NOT to Change

- **`llava/` internal structure** — this is an upstream fork of LLaVA-NeXT. Renaming internals creates an unmergeable divergence from upstream. Keep it as-is except for removing `dev_eva_clip/` and `train_mem.py`.
- **Training script argument names** — `--mm_tunable_parts`, `--mm_use_think_token`, etc. are consumed by `train.py` via argparse. Do not rename them.
- **`conversation.py` template names** — `llava_llama_3` is referenced by inference scripts as a string. Renaming breaks inference silently.

---

## Before vs. After at a Glance

```
BEFORE (current)                    AFTER (proposed)
─────────────────────────────────   ────────────────────────────────────────
Insight-V/                          Insight-V/
├── infer_reason_model.py           ├── src/
├── infer_summary_model.py          │   ├── inference/
├── infer_two_models.py             │   │   ├── reason_only.py
├── data_check.py                   │   │   ├── summary_only.py
├── data_generation/                │   │   └── pipeline.py
│   └── data_generation.py          │   ├── data/
├── example.png                     │   │   ├── generate.py
├── ARCHITECTURES.MD                │   │   └── check_quality.py
├── requirements.txt (bloated)      │   └── llava/  (unchanged internally)
├── Dockerfile.train                ├── assets/
├── Dockerfile.infer                │   └── example.png
├── docker-compose.yml              ├── docker/
├── scripts/                        │   ├── Dockerfile.train
│   ├── insight-v/                  │   ├── Dockerfile.infer
│   │   ├── llava_next_reason.sh    │   └── docker-compose.yml
│   │   ├── llava_next_summary.sh   ├── scripts/
│   │   └── llava_dpo.sh            │   ├── train/
│   ├── zero2.json                  │   │   ├── sft_reason.sh
│   ├── zero2_fused_adamw.json      │   │   ├── sft_summary.sh
│   ├── zero2_offload.json          │   │   └── dpo_reason.sh
│   ├── zero3.json                  │   └── deepspeed/
│   ├── zero3_offload.json          │       ├── zero3.json
│   └── zero3pp.json                │       └── ...others
└── llava/                          ├── requirements/
    └── model/                      │   ├── requirements.txt (minimal)
        └── multimodal_encoder/     │   └── requirements.full.txt
            ├── eva_clip/           ├── docs/
            └── dev_eva_clip/ ✗     │   ├── architecture.md
                                    │   └── ...
                                    ├── .gitignore (expanded)
                                    └── README.md
```
