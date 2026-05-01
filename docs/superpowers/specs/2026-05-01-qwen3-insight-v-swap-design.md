# Replacing Insight-V's LLM Backbone with Qwen3 — Analysis & Design

**Date:** 2026-05-01  
**Goals:** Run on low-VRAM hardware · Reproduce the full SFT+DPO pipeline cheaply · Prototype a Qwen3-based research variant

---

## 1. Problem Statement

The original Insight-V paper uses **LLaVA-NeXT-LLaMA3-8B** as its base model. Running inference requires ~16 GB VRAM; full SFT+DPO training requires 8× A100 (80 GB each). This makes the project inaccessible for:

- Developers with a single consumer GPU (8–16 GB)
- Teams reproducing the pipeline on cloud spot instances
- Researchers wanting to publish a lightweight variant

**Proposed solution:** Replace the LLaMA-3 8B backbone with **Qwen3** (0.6B or 1.7B), keeping the entire Insight-V architecture (vision encoder, MLP projector, multi-agent pipeline, SFT+DPO training) unchanged.

---

## 2. Architecture Compatibility Analysis

### 2.1 How the backbone is wired in the codebase

The Insight-V repo already supports Qwen2 via `llava/model/language_model/llava_qwen.py`:

```python
class LlavaQwenConfig(Qwen2Config): ...
class LlavaQwenModel(LlavaMetaModel, Qwen2Model): ...
class LlavaQwenForCausalLM(Qwen2ForCausalLM, LlavaMetaForCausalLM): ...
```

`builder.py` detects the backbone by string matching on the model name:

```python
elif "qwen" in model_name.lower():
    model = LlavaQwenForCausalLM.from_pretrained(...)
```

**Key finding: Qwen3 uses the same `Qwen2` transformer architecture internally.** Qwen3-0.6B and Qwen3-1.7B are released as `Qwen2ForCausalLM`-compatible models under the HuggingFace `transformers` library. This means `llava_qwen.py` works for Qwen3 with **zero code changes** — only the model path changes.

### 2.2 What stays the same

| Component                                  | Changes needed                                                                        |
| ------------------------------------------ | ------------------------------------------------------------------------------------- |
| Vision encoder (CLIP ViT-L/14-336)         | None — frozen, independent of LLM backbone                                            |
| MLP projector (mlp2x_gelu)                 | None — input is vision features; output dimensionality adapts to `config.hidden_size` |
| Vision resampler                           | None — IdentityMap, no backbone dependency                                            |
| `LlavaMetaForCausalLM` (token merge logic) | None — replaces `IMAGE_TOKEN_INDEX` placeholders before LLM forward pass              |
| Training loop (`train.py`, `train_dpo.py`) | None — backbone-agnostic                                                              |
| DeepSpeed ZeRO-3 config                    | None — framework-level, not model-specific                                            |
| Inference scripts (`infer_two_models.py`)  | Model path change only                                                                |
| `<thoughts>` special tokens                | None — added to tokenizer vocabulary dynamically                                      |

### 2.3 What changes

| Component                                  | Change                                                                   |
| ------------------------------------------ | ------------------------------------------------------------------------ |
| `--model_name_or_path` in training scripts | Point to Qwen3 checkpoint                                                |
| `--vision_tower` (optional)                | Can keep CLIP; optionally upgrade to SigLIP for better small-model perf  |
| Conversation template                      | Switch from `llava_llama_3` to `qwen_1_5` (already in `conversation.py`) |
| `preprocess_llama3()` in inference scripts | Replace with Qwen3's `apply_chat_template` — no double-BOS issue         |
| `--mm_vision_select_layer`                 | May need tuning (paper uses -1 for reason, -2 for summary)               |
| `model_max_length`                         | Reduce from 12288 to 8192 for Qwen3-0.6B (saves memory)                  |
| Batch size / accumulation                  | Increase batch size since model is smaller                               |

### 2.4 The one real risk: hidden_size mismatch

The MLP projector maps `D_vision → D_llm`. With LLaMA-3 8B, `D_llm = 4096`. With Qwen3:

| Model      | hidden_size (D_llm) | VRAM (inference, BF16) |
| ---------- | ------------------- | ---------------------- |
| LLaMA-3 8B | 4096                | ~16 GB                 |
| Qwen3-1.7B | 2048                | ~4 GB                  |
| Qwen3-0.6B | 1024                | ~1.5 GB                |

The projector is randomly initialized and trained from scratch during SFT Stage 1 — it learns the correct `D_vision → D_llm` mapping automatically. **There is no weight compatibility problem.** The projector must be trained; you cannot reuse LLaMA-3 projector weights with Qwen3.

---

## 3. Model Size Options

### Option A — Qwen3-0.6B (minimum viable)

```
Inference VRAM:  ~3–4 GB (model + vision encoder + activations)
SFT training:    1–2× consumer GPUs (RTX 3090/4090, 24 GB)
DPO training:    same
Expected quality: significantly below paper results; useful for pipeline testing
Context length:  32K tokens (sufficient for reasoning chains)
```

**Best for:** Verifying the pipeline works end-to-end on a laptop. Not for reporting benchmark numbers.

### Option B — Qwen3-1.7B (recommended for research)

```
Inference VRAM:  ~6–8 GB
SFT training:    1–2× RTX 4090 (24 GB) or 1× A10G (24 GB)
DPO training:    same
Expected quality: reasonable visual reasoning; publishable as a "lightweight variant"
Context length:  32K tokens
```

**Best for:** Reproducing the full pipeline, running evals, writing a report or paper section on efficiency.

### Option C — Qwen3-4B (closer to paper quality)

```
Inference VRAM:  ~10–12 GB
SFT training:    2–4× RTX 4090 or 1× A100 40 GB
DPO training:    same
Expected quality: close to original 8B paper results
Context length:  32K tokens
```

**Best for:** Actual research comparison — close enough to paper quality to draw meaningful conclusions.

---

## 4. Feasibility Verdict

| Question                                                      | Answer                                                                      |
| ------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Does the Insight-V architecture support Qwen2-family models?  | **Yes** — `llava_qwen.py` already exists and works                          |
| Is Qwen3 compatible with the existing `llava_qwen.py`?        | **Yes** — Qwen3 uses `Qwen2ForCausalLM` internals                           |
| Does the vision encoder need to change?                       | **No** — CLIP ViT-L/14-336 is backbone-independent                          |
| Does the training pipeline need to change?                    | **No** — `train.py` and `train_dpo.py` are backbone-agnostic                |
| Do inference scripts need to change?                          | **Minimal** — model path + conversation template                            |
| Can the projector weights be reused from LLaMA-3 checkpoints? | **No** — must retrain from scratch (projector is dimension-specific)        |
| Can the `<thoughts>` special tokens still be used?            | **Yes** — dynamically added to any tokenizer                                |
| Is the quality reduction acceptable?                          | **Depends on goal** — fine for pipeline testing; notable gap for benchmarks |

**Overall: the swap is architecturally straightforward and low-risk.**

---

## 5. Implementation Plan

### Phase 1 — Inference (1–2 hours)

1. Download Qwen3-1.7B: `huggingface-cli download Qwen/Qwen3-1.7B --local-dir models/qwen3-1.7b`
2. Edit `infer_two_models.py`:
   - Change `pretrained=` paths to the Qwen3 checkpoint
   - Change `conv_mode = "qwen_1_5"` (already defined in `conversation.py`)
   - Replace `preprocess_llama3()` with standard `apply_chat_template`
3. Run: `python infer_two_models.py`

This validates that the model loads, vision tokens are merged correctly, and `<thoughts>` generation works.

### Phase 2 — SFT Training (Stage 1)

Create `scripts/insight-v/llava_next_reason_qwen3.sh`:

```bash
EXP_NAME="qwen3-1.7b-insight-v-reason"
VISION_TOWER='/path/to/clip-vit-large-patch14-336'

torchrun --nproc_per_node 2 \
    llava/train/train_mem.py \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path /path/to/qwen3-1.7b \
    --version qwen_1_5 \
    --data_path /path/to/reason_data \
    --image_folder ./playground/data \
    --mm_tunable_parts="mm_mlp_adapter,mm_language_model" \
    --vision_tower $VISION_TOWER \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -1 \
    --mm_use_think_token True \
    --image_aspect_ratio anyres \
    --image_grid_pinpoints "(1x1),...,(3x3)" \
    --mm_patch_merge_type spatial_unpad \
    --bf16 True \
    --output_dir ./checkpoints_new/$EXP_NAME \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-6 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --tf32 True \
    --report_to none
```

Key differences vs. LLaMA-3 script:

- `--version qwen_1_5` instead of `llava_llama_3`
- `--model_max_length 8192` (reduced from 12288 — saves memory)
- `--per_device_train_batch_size 4` (can increase since model is smaller)
- `--nproc_per_node 2` (only 2 GPUs needed instead of 8)

### Phase 3 — DPO Training (Stage 2)

Same changes as Phase 2, using `train_dpo.py` and the SFT checkpoint from Phase 2 as the starting point.

### Phase 4 — Evaluation

Run the standard eval suite via `lmms-eval`:

```bash
python -m lmms_eval --model llava --model_args ... --tasks mmmu,chartqa,mathvista,mmstar
```

Compare against the paper's Table 1 numbers to quantify the quality gap.

---

## 6. Conversation Template Mapping

The current inference scripts use `preprocess_llama3()` — a manual tokenization function that works around a LLaMA-3 double-BOS bug. Qwen3 does not have this bug. The correct approach:

```python
# Old (LLaMA-3 specific)
input_ids = preprocess_llama3(sources, tokenizer, has_image=True)

# New (Qwen3 — use standard API)
conv = conv_templates["qwen_1_5"].copy()
conv.append_message(conv.roles[0], question)
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()
input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
```

The `qwen_1_5` conversation template is already registered in `llava/conversation.py`.

---

## 7. Expected Quality Gap

Based on general MLLM scaling behavior:

| Model                            | MMMU   | ChartQA | MathVista | Notes                              |
| -------------------------------- | ------ | ------- | --------- | ---------------------------------- |
| Insight-V LLaMA-3 8B (paper)     | 42.0   | 81.5    | 49.8      | Full paper result                  |
| Insight-V Qwen3-4B (estimated)   | ~38–40 | ~75–78  | ~44–47    | Close — publishable comparison     |
| Insight-V Qwen3-1.7B (estimated) | ~32–36 | ~65–72  | ~38–44    | Reasonable for pipeline validation |
| Insight-V Qwen3-0.6B (estimated) | ~25–30 | ~55–65  | ~28–36    | Pipeline testing only              |

> These are rough estimates based on Qwen3 base model benchmarks scaled against typical multimodal fine-tuning gains. Actual numbers require running eval.

The key research claim — that **multi-agent decomposition + DPO improves over single-model SFT baseline** — is likely to hold regardless of backbone size. This is the more interesting finding to demonstrate with a small model.

---

## 8. Risks and Mitigations

| Risk                                                  | Likelihood                  | Mitigation                                             |
| ----------------------------------------------------- | --------------------------- | ------------------------------------------------------ |
| Qwen3 reasoning chains too short (small context)      | Low — Qwen3 has 32K context | Set `model_max_length=8192` minimum                    |
| `<thoughts>` token generation unstable on small model | Medium                      | Fine-tune longer (3 epochs instead of 2)               |
| AnyRes tiling produces too many tokens for 0.6B model | Medium for 0.6B             | Reduce grid to `(1x1),(2x2)` for 0.6B                  |
| Conversation template mismatch causes garbled output  | Low                         | Test with `python infer_two_models.py` before training |
| projector fails to converge on small hidden_size      | Low                         | Standard MLP projector handles varying D_llm by design |

---

## 9. Recommended Approach

**Start with Qwen3-1.7B.** It fits on a single RTX 4090 for inference and 2× for training. It is large enough to produce coherent reasoning chains while being 5× lighter than LLaMA-3 8B.

Upgrade to Qwen3-4B if benchmark numbers matter (e.g. paper submission). Use 0.6B only for rapid pipeline debugging.

The entire swap can be validated in a single afternoon:

1. Load Qwen3-1.7B into the existing `LlavaQwenForCausalLM` wrapper (30 min)
2. Run `infer_two_models.py` on `example.png` (10 min)
3. Run a 100-step SFT smoke test to verify loss decreases (1 hour)
4. Full SFT training on your data (2–4 hours on 2× RTX 4090)
