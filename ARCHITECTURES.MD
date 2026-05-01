# ARCHITECTURES.MD

Architecture reference for **Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models** (CVPR 2025 Highlight).

---

## 1. System Overview

Insight-V is built around three tightly-coupled contributions that together enable long-chain visual reasoning:

```
┌─────────────────────────────────────────────────────────────────┐
│                        Insight-V System                         │
│                                                                 │
│  ┌──────────────────┐    ┌──────────────────────────────────┐   │
│  │  Data Generation │───▶│        Training Pipeline         │   │
│  │    Pipeline      │    │  Stage 1: SFT  │  Stage 2: DPO   │   │
│  └──────────────────┘    └───────────────────────────────── ┘   │
│                                      │                          │
│                                      ▼                          │
│                        ┌─────────────────────────┐             │
│                        │  Multi-Agent Inference   │             │
│                        │  Reason ──▶ Summarize    │             │
│                        └─────────────────────────┘             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Base Model Architecture (LLaVA-NeXT)

Insight-V is built on top of LLaVA-NeXT. Every model variant follows the same three-component pipeline.

```
Image Input
    │
    ▼
┌─────────────────────────────────┐
│         Vision Encoder          │  (frozen during SFT/DPO)
│  CLIP ViT-L/14-336 (default)    │
│  or SigLIP / EVA-CLIP / HF      │
└────────────────┬────────────────┘
                 │  patch features  [N_patches × D_vision]
                 ▼
┌─────────────────────────────────┐
│    Vision Resampler (optional)  │  IdentityMap by default
│  MaskedDrop / SpatialPool /     │
│  PerceiverResampler / QFormer   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│      Multimodal Projector       │  trained during SFT/DPO
│   mlp2x_gelu (default):         │
│   Linear → GELU → Linear        │
│   maps D_vision → D_llm         │
└────────────────┬────────────────┘
                 │  vision tokens in LLM space
                 ▼
┌─────────────────────────────────┐
│    Language Model Backbone      │  trained during SFT/DPO
│  LLaMA-3 (LlavaLlamaForCausalLM)│
│  or Qwen / Mistral / Mixtral /  │
│  Gemma / MPT                    │
└─────────────────────────────────┘
```

### 2.1 Image Tokenisation — AnyRes

Input images are split into spatial sub-patches (up to 3×3 grid) plus one global thumbnail. Each sub-patch is independently encoded by the vision tower. Sub-patches are then merged by the `spatial_unpad` strategy:

1. Features are arranged in a `(num_patch_h, num_patch_w, H, W, D)` tensor.
2. Aspect-ratio padding introduced during tiling is removed (`unpad_image`).
3. A learned `image_newline` embedding is appended to each row to preserve spatial layout.
4. The global thumbnail features are prepended as the base view.

This is controlled by `image_aspect_ratio=anyres` + `image_grid_pinpoints=(1x1),...,(3x3)` + `mm_patch_merge_type=spatial_unpad`.

### 2.2 Token Embedding Merging

`LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal` replaces `IMAGE_TOKEN_INDEX` (-200) placeholders in the token sequence with the corresponding projected vision features before the LLM forward pass.

### 2.3 Special Tokens (Insight-V addition)

Four special tokens are added to the vocabulary when `--mm_use_think_token True`:

| Token | Constant | Role |
|---|---|---|
| `<thoughts>` | `THINK_START_TOKEN` | Opens the reasoning chain |
| `</thoughts>` | `THINK_END_TOKEN` | Closes the reasoning chain |
| `<output>` | `OUTPUT_START_TOKEN` | Opens final answer |
| `</output>` | `OUTPUT_END_TOKEN` | Closes final answer |

New token embeddings are initialised to the mean of all existing embeddings.

---

## 3. Multi-Agent System

The core Insight-V contribution derives **two specialised agents from a single base model** by fine-tuning with different objectives. At inference they collaborate in a sequential pipeline.

```
                        ┌───────────────────────────────┐
    Image + Question ──▶│       Reasoning Agent         │
                        │  (Reason Model — SFT Stage 1) │
                        │  Prompt: "...Only provide the  │
                        │   reasoning process."          │
                        └──────────────┬────────────────┘
                                       │  <thoughts>
                                       │    step-by-step chain
                                       │  </thoughts>
                                       ▼
                        ┌───────────────────────────────┐
    Image + Question ──▶│     Summarisation Agent        │
    + Reasoning Chain   │  (Summary Model — SFT Stage 1) │
                        │  Prompt: "Determine whether    │
                        │   the reasoning is correct.    │
                        │   If correct, summarise; if    │
                        │   incorrect, ignore and answer."│
                        └──────────────┬────────────────┘
                                       │  Final Answer
                                       ▼
```

### 3.1 Reasoning Agent

- Receives: `<image> + question + "\n\nPerform step-by-step reasoning of the problem. Only provide the reasoning process."`
- Outputs: a `<thoughts>…</thoughts>` block containing multi-step reasoning.
- Generation: temperature=0.2, top_p=0.95, max_new_tokens=4096.
- The reasoning chain is extracted from the output via: `text.split("<thoughts>")[-1].split("</thoughts>")[0]`.

### 3.2 Summarisation Agent

- Receives: original image + a prompt that includes the original question, the extracted reasoning chain, and instructions to verify correctness.
- Decision logic (encoded in prompt): if reasoning is correct → summarise into a final answer; if incorrect → answer the question directly, ignoring the chain.
- Generation: temperature=0.2, top_p=0.95, max_new_tokens=4096.
- This design makes the system robust to hallucinated or erroneous reasoning chains.

### 3.3 Conversation Template

Both agents use the `llava_llama_3` conversation mode (LLaMA-3 chat format). Tokenisation uses `preprocess_llama3()` instead of raw `apply_chat_template` to avoid the double-BOS token introduced by newer LLaMA-3 tokenizer versions.

---

## 4. Data Generation Pipeline

The pipeline generates long-chain, high-quality visual reasoning data using Qwen2-VL as the generator (served via vLLM).

```
Visual Question
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│                  Iterative Reasoning Loop                │
│                                                         │
│  Round 1 ──▶ {title, content, next_action: "continue"} │
│  Round 2 ──▶ {title, content, next_action: "continue"} │
│   ...                                                   │
│  Round N ──▶ {title, content, next_action:"final_answer"}│
│  (max 15 rounds)                                        │
└──────────────────────────┬──────────────────────────────┘
                           │  All steps collected
                           ▼
              ┌────────────────────────┐
              │   Final Answer Request │
              │  (separate API call)   │
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  Multi-Granularity     │
              │  Assessment (data_check│
              │  .py via LLM judge)    │
              └────────────────────────┘
```

**Generator prompt design** (`data_generation/data_generation.py`):
- System prompt requires JSON output with `title`, `content`, `next_action`.
- On parse failure: up to 3 retries with corrective user message.
- At `next_action == "final_answer"` or after 15 steps: a separate final-answer call is made.

**Quality Assessment** (`data_check.py`):
- An LLM judge (served via vLLM) compares the generated final answer against ground truth.
- Outputs a binary score (0/1) per sample; results are batched (batch_size=32) for efficiency.

---

## 5. Training Pipeline

### 5.1 Stage 1 — Supervised Fine-Tuning (SFT)

Two models are fine-tuned independently from the same LLaVA-NeXT base. Both use `llava/train/train_mem.py`.

| | Reason Model | Summary Model |
|---|---|---|
| Script | `scripts/insight-v/llava_next_reason.sh` | `scripts/insight-v/llava_next_summary.sh` |
| Training data | Reasoning-chain data (generated by pipeline) | Summarisation data |
| `mm_vision_select_layer` | -1 (last layer) | -2 (second-to-last layer) |
| Epochs | 2 | 1 |
| Learning rate | 5e-6 | 1e-5 |
| `gradient_accumulation_steps` | 4 | 1 |
| `mm_use_think_token` | True | True |
| Tuned parts | `mm_mlp_adapter, mm_language_model` | `mm_mlp_adapter, mm_language_model` |

Common settings for both:
- DeepSpeed ZeRO-3 (`scripts/zero3.json`)
- 8 GPUs per node, multi-node via `torchrun`
- `model_max_length=12288`
- `image_aspect_ratio=anyres`, `mm_patch_merge_type=spatial_unpad`
- bf16 + tf32, Flash Attention 2, gradient checkpointing

### 5.2 Stage 2 — Direct Preference Optimisation (DPO)

Starting from the Stage 1 Reason Model, DPO further aligns reasoning quality using chosen/rejected pairs.

- Script: `scripts/insight-v/llava_dpo.sh`
- Entrypoint: `llava/train/train_dpo.py`
- Trainer: `LLaVADPOTrainer` (extends `trl.DPOTrainer`)
- Required env var: `export DPO_FORWARD=1`
- Same hardware config as Stage 1 Reason Model (8 GPUs, ZeRO-3, 2 epochs, lr=5e-6)

```
Base LLaVA-NeXT
      │
      │  Stage 1-A SFT          Stage 1-B SFT
      ├──────────────────────────────────────────▶  Summary Model
      │        (reasoning-chain data)               (separate checkpoint)
      │
      ▼
  Reason Model (SFT)
      │
      │  Stage 2 DPO
      │  (chosen/rejected reasoning pairs)
      ▼
  Reason Model (DPO) ◀── final Insight-V Reasoning checkpoint
```

---

## 6. Code Structure Map

```
Insight-V/
│
├── llava/                          Core library (forked from LLaVA-NeXT)
│   ├── constants.py                Special token definitions
│   ├── conversation.py             Conversation templates (llava_llama_3, etc.)
│   ├── mm_utils.py                 Image preprocessing, anyres tiling
│   │
│   ├── model/
│   │   ├── llava_arch.py           LlavaMetaModel + LlavaMetaForCausalLM
│   │   │                           (image–text fusion, token merging)
│   │   ├── builder.py              load_pretrained_model() entry point
│   │   │
│   │   ├── language_model/         One file per LLM backbone
│   │   │   ├── llava_llama.py      LlavaLlamaForCausalLM (primary)
│   │   │   ├── llava_qwen.py
│   │   │   ├── llava_mistral.py
│   │   │   └── ...
│   │   │
│   │   ├── multimodal_encoder/     Vision tower backends
│   │   │   ├── builder.py          Selects encoder from config
│   │   │   ├── clip_encoder.py     CLIP ViT (default)
│   │   │   ├── siglip_encoder.py
│   │   │   ├── open_clip_encoder.py
│   │   │   └── eva_clip/           EVA-CLIP implementation
│   │   │
│   │   ├── multimodal_projector/   Vision→LLM dimension adapters
│   │   │   └── builder.py          linear / mlpNx_gelu / pooler
│   │   │
│   │   └── multimodal_resampler/   Optional token-count reducers
│   │       ├── builder.py          Selects resampler from config
│   │       ├── perceiver.py        Perceiver Resampler
│   │       ├── qformer.py          Q-Former
│   │       ├── spatial_pool.py     2D spatial pooling
│   │       └── masked_drop.py      Random token dropping
│   │
│   ├── train/
│   │   ├── train.py / train_mem.py SFT training entrypoint + data pipeline
│   │   ├── train_dpo.py            DPO training entrypoint
│   │   └── llava_trainer.py        LLaVATrainer + LLaVADPOTrainer
│   │
│   ├── eval/
│   │   ├── model_vqa.py            VQA benchmark runner
│   │   └── evaluate_interleave.py  Interleaved evaluation
│   │
│   └── serve/                      Gradio / model worker servers
│
├── data_generation/
│   └── data_generation.py          Iterative reasoning data generator (Qwen2-VL + vLLM)
│
├── data_check.py                   LLM-judge quality scorer
│
├── infer_reason_model.py           Standalone reasoning agent demo
├── infer_summary_model.py          Standalone summarisation agent demo
├── infer_two_models.py             Full two-agent pipeline demo
│
└── scripts/insight-v/
    ├── llava_next_reason.sh        Stage 1 SFT — Reason Model
    ├── llava_next_summary.sh       Stage 1 SFT — Summary Model
    └── llava_dpo.sh                Stage 2 DPO — Reason Model
```

---

## 7. Key Design Decisions

### Why two separate agents from one base model?

The paper observes that a single MLLM struggles to simultaneously perform deep multi-step reasoning AND produce a clean, concise final answer. Decomposing the task forces each agent to specialise: the Reason Agent maximises reasoning depth; the Summary Agent acts as a verifier and answer extractor. Crucially, both are derived from the same LLaVA-NeXT checkpoint, avoiding the cost of training two completely different model families.

### Why DPO on top of SFT?

SFT teaches the Reason Model *how* to reason via supervised chain-of-thought. DPO then teaches the model *which* reasoning chains are preferred by optimising on chosen/rejected pairs — improving quality without requiring additional labelled data format beyond preference annotations.

### `<thoughts>` / `</thoughts>` tokens

The explicit XML-like delimiters make it trivial to parse the reasoning chain out of free-form generation (`text.split("<thoughts>")[-1].split("</thoughts>")[0]`) before passing it to the Summary Agent, without needing any regex or heuristic extraction.

### AnyRes image handling

Using up to a 3×3 grid of sub-patches (9 × 576 = 5184 tokens) plus a global view, combined with `spatial_unpad` to remove tiling-induced padding, allows the model to handle high-resolution images without a fixed resolution bottleneck while keeping the token sequence tractable.
