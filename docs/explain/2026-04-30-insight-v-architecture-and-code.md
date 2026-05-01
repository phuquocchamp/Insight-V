# Insight-V — Full Architecture & Code Explanation

> Paper: *Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models* (CVPR 2025 Highlight)  
> Date: 2026-04-30

---

## 1. The Everyday Analogy

Imagine you are a **student sitting an exam** and you are allowed to bring a study partner.

- **Study Partner A (Reasoning Agent)** reads the question and the diagram carefully. They work out loud — "OK first let's count the figures in the foreground… now the background… carry the 3…" — producing a detailed scratchpad. Their *only job* is to reason; they do not write the final answer.

- **Study Partner B (Summary Agent)** watches Partner A work. When Partner A is done, B reads the scratchpad. If the logic looks sound, B summarises it into a clean answer. If it looks wrong, B ignores the scratchpad and answers directly from their own knowledge.

That is literally the Insight-V system. Two fine-tuned copies of the same base MLLM, each specialised for one half of the job.

The paper's key insight: **one model doing both jobs (reasoning + answering) simultaneously degrades performance**, because long reasoning chains introduce errors that the model then blindly follows. Splitting the responsibility makes the whole system more robust.

---

## 2. Overall System Diagram

```mermaid
---
config:
  theme: default
---
flowchart TD
    subgraph DataPipeline["Data Generation Pipeline"]
        A[Raw VQA Dataset<br>image + question + GT] --> B[Qwen2-VL Generator<br>Progressive JSON reasoning]
        B --> C{next_action?}
        C -->|continue| B
        C -->|final_answer| D[N candidate chains per question]
        D --> E[LLM Judge<br>Answer Filtering]
        E --> F[MLLM Scorer<br>Path scoring 1-100]
        F --> G[Reason Dataset<br>top-scored chains]
        F --> H[Summary Dataset<br>good + flawed chains + QA pairs]
    end

    subgraph Training["Two-Stage Training"]
        I[Base LLaVA-NeXT / Qwen-2.5-7B] --> J[SFT: Reasoning Agent<br>200K imgs, 2 epochs, lr=5e-6]
        I --> K[SFT: Summary Agent<br>1.2M imgs, 1 epoch, lr=1e-5]
        G --> J
        H --> K
        J --> L[Iterative DPO<br>3 rounds, 15K prefs/round, lr=5e-7]
        L --> M[Reasoning Agent - Final]
    end

    subgraph Inference["Multi-Agent Inference"]
        N[Image + Question] --> M
        M --> O[reasoning chain<br>wrapped in thoughts tags]
        O --> P[Summary Agent]
        N --> P
        P --> Q{Is reasoning correct?}
        Q -->|yes| R[Summarise chain into answer]
        Q -->|no| S[Answer directly, ignore chain]
    end

    G -.-> Training
    H -.-> Training
```

---

## 3. Component-by-Component Walkthrough

### 3.1 The Base Model — LLaVA Architecture

**Analogy:** Think of the base model as a **translator with glasses**. The glasses (vision encoder) convert the image into a description; the translator (LLM) reads both the glasses' report and the text question to produce an answer. Between them is a small adapter (projector) that converts the glasses' language into the translator's language.

```mermaid
---
config:
  theme: default
---
flowchart LR
    IMG[Input Image] --> VT[Vision Tower<br>CLIP ViT-L/14-336<br>patch features]
    VT --> VR[Vision Resampler<br>optional token reduction<br>Perceiver / QFormer / Pool]
    VR --> MP[MLP Projector<br>mlp2x_gelu<br>D_vision → D_llm]
    TXT[Text Tokens] --> EMB[Token Embeddings]
    MP --> MERGE[Token Merge<br>replace IMAGE_TOKEN_INDEX<br>with vision features]
    EMB --> MERGE
    MERGE --> LLM[LLM Backbone<br>LLaMA-3 / Qwen-2.5<br>LlavaLlamaForCausalLM]
    LLM --> OUT[Generated Text]
```

**Code location:** `llava/model/llava_arch.py` — `LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal()` is the function that does the token merge. It finds every `-200` (`IMAGE_TOKEN_INDEX`) in the input token stream and replaces it with the projected vision features.

**`LlavaLlamaForCausalLM` class hierarchy** (`llava/model/language_model/llava_llama.py`):

```
LlamaForCausalLM  ──┐
                    ├──▶  LlavaLlamaForCausalLM  (the actual model class)
LlavaMetaForCausalLM ──┘

LlamaModel  ──┐
              ├──▶  LlavaLlamaModel  (the inner model, adds vision modules)
LlavaMetaModel ──┘
```

The `dpo_forward=True` flag in `forward()` switches the model from returning loss (SFT mode) to returning raw `(logits, labels)` (DPO mode), because DPO needs access to log-probabilities for both the chosen and rejected sequences.

---

### 3.2 AnyRes — How High-Resolution Images Are Handled

**Analogy:** Imagine scanning a giant map with a small magnifying glass. You scan it square by square (sub-patches), plus take one wide-angle photo for context (the global thumbnail). The model sees all the close-up squares AND the overview.

```mermaid
---
config:
  theme: default
---
flowchart LR
    IM[Original Image<br>arbitrary resolution] --> TILE[Tiling<br>up to 3x3 grid<br>+ 1 global thumbnail]
    TILE --> VT[Vision Encoder<br>each tile encoded independently]
    VT --> UNPAD[spatial_unpad<br>remove aspect-ratio padding<br>per tile]
    UNPAD --> NEWLINE[append image_newline<br>embedding per row]
    NEWLINE --> CAT[concatenate<br>global thumbnail first<br>then all tile patches]
    CAT --> PROJ[MLP Projector]
```

**Code:** `llava/mm_utils.py` — `process_anyres_image()` does the tiling. `llava/model/llava_arch.py` lines 349–411 do the spatial unpadding and re-assembly of patch features in `prepare_inputs_labels_for_multimodal`.

Max token budget: 9 sub-patches × 576 tokens + 576 global = 5,760 vision tokens per image.

---

### 3.3 Special Tokens — The Reasoning Chain Delimiters

`llava/constants.py` defines four new tokens added to the vocabulary:

| Token | Constant | Purpose |
|---|---|---|
| `<thoughts>` | `THINK_START_TOKEN` | Opens the reasoning scratchpad |
| `</thoughts>` | `THINK_END_TOKEN` | Closes the reasoning scratchpad |
| `<output>` | `OUTPUT_START_TOKEN` | Opens the final answer |
| `</output>` | `OUTPUT_END_TOKEN` | Closes the final answer |

Initialized via `initialize_vision_tokenizer()` in `llava_arch.py` when `--mm_use_think_token True`. Their embeddings are set to the mean of all existing token embeddings so they start in a "neutral" position in the embedding space.

At inference (`infer_two_models.py`, line 201), the reasoning chain is extracted with:
```python
reason_chain = text.split("<thoughts>")[-1].split("</thoughts>")[0]
```

---

### 3.4 Data Generation Pipeline

**Analogy:** Teaching a student to think step by step by having them write a "think-aloud" protocol. A teacher watches, scores each attempt, and only keeps the best-reasoned solutions for the study guide.

```mermaid
---
config:
  theme: default
---
flowchart TD
    Q[Question + Image] --> GEN[Qwen2-VL<br>via vLLM]
    GEN --> STEP[JSON Step<br>title / content / next_action]
    STEP --> CONT{next_action = continue?}
    CONT -->|yes, step++ ≤15| GEN
    CONT -->|no or step>15| FINAL[Final Answer Call]
    FINAL --> COLLECT[N complete chains collected]
    COLLECT --> FILTER[LLM Judge<br>Qwen2 text-only<br>correct answer? 1/0]
    FILTER -->|correct| SCORE[MLLM Scorer<br>Qwen2-VL<br>score 1-100 per chain]
    FILTER -->|wrong| DISCARD[Discarded]
    SCORE --> BEST[Highest-score chain<br>→ Reason Dataset]
    SCORE --> MIXED[Good + Flawed chains<br>→ Summary Dataset]
```

**Code:** `data_generation/data_generation.py` — `generate_response()` implements the loop. `data_check.py` implements the LLM judge scoring.

**Why multiple chains per question?** Different temperature/sampling runs produce different reasoning paths. Scoring all of them lets the system pick the most accurate one for the reasoning dataset, and deliberately keep some flawed ones for the summary dataset (so the summary agent learns to be critical, not just copy).

---

### 3.5 Multi-Agent Inference

The two agents run sequentially. Both use the `llava_llama_3` conversation template.

**Reasoning Agent prompt** (`infer_two_models.py`, line 159):
```
<image>
{original_question}

Perform step-by-step reasoning of the problem. Only provide the reasoning process.
```

**Summary Agent prompt** (line 204):
```
I will give you a reasoning process of the question. You should determine whether 
the reasoning process is correct about the question. If it is correct, please 
summarize the answer based on the reasoning process. If it is incorrect, answer 
the question and ignore the reasoning process...

QUESTION: {original_question}
REASON PROCESS: {extracted_chain}
```

The summary agent receives the image too — this is important because it can verify the reasoning chain against the actual visual content.

---

### 3.6 Training Pipeline

```mermaid
---
config:
  theme: default
---
stateDiagram-v2
    [*] --> Pretraining: 558K caption data<br>connector only unfrozen
    Pretraining --> BaseSFT: 4M image-text pairs<br>lr=2e-5, full finetune
    BaseSFT --> ReasonSFT: 200K reasoning chains<br>lr=5e-6, 2 epochs
    BaseSFT --> SummarySFT: 1.2M mixed pairs<br>lr=1e-5, 1 epoch
    ReasonSFT --> DPO_R1: 15K preference pairs<br>lr=5e-7, 1 epoch
    DPO_R1 --> GenPrefs1: Generate new prefs<br>with updated model
    GenPrefs1 --> DPO_R2: 15K new pairs<br>lr=5e-7, 1 epoch
    DPO_R2 --> GenPrefs2: Generate new prefs
    GenPrefs2 --> DPO_R3: Final round
    DPO_R3 --> [*]: Insight-V Reasoning Agent
    SummarySFT --> [*]: Insight-V Summary Agent
```

**Stage 1 SFT** (`llava/train/train_mem.py`): Standard cross-entropy loss. Only `mm_mlp_adapter` and `mm_language_model` are unfrozen (`--mm_tunable_parts`). The vision encoder stays frozen.

**Stage 2 DPO** (`llava/train/train_dpo.py`): Uses `LLaVADPOTrainer` which extends `trl.DPOTrainer`. The key addition is multimodal support — the trainer needs to handle image inputs for both chosen and rejected sequences. The `dpo_forward=True` flag in `LlavaLlamaForCausalLM.forward()` bypasses the standard loss computation and returns raw logits so the DPO trainer can compute its own loss.

**Iterative DPO logic:** After each round, the current model generates new (chosen, rejected) pairs by sampling multiple completions for a set of questions and using the LLM judge (`data_check.py`) to label them. This keeps the preference data distribution aligned with the current model's generation distribution — solving the stale-data problem of offline DPO.

---

### 3.7 Training Infrastructure

All training scripts use **DeepSpeed ZeRO-3** for distributed training across 8 GPUs per node. The `LLaVATrainer` class (`llava/train/llava_trainer.py`) extends HuggingFace's `Trainer` with:
- **Modality-length-grouped batch sampling**: batches are grouped by sequence length AND modality type (image vs text-only) to reduce padding waste.
- **ZeRO-3-aware parameter saving**: `maybe_zero_3()` and `get_mm_adapter_state_maybe_zero_3()` gather parameters that may be partitioned across GPUs before saving checkpoints.

---

## 4. Key Files Reference

| File | Role |
|---|---|
| `llava/constants.py` | All special tokens including `<thoughts>`, `</thoughts>` |
| `llava/model/llava_arch.py` | Core token-merge logic; `prepare_inputs_labels_for_multimodal` |
| `llava/model/language_model/llava_llama.py` | LLaVA-LLaMA class; DPO forward mode |
| `llava/model/multimodal_encoder/builder.py` | Vision encoder factory (CLIP / SigLIP / EVA-CLIP) |
| `llava/model/multimodal_projector/builder.py` | MLP projector factory |
| `llava/model/multimodal_resampler/builder.py` | Optional resampler factory |
| `llava/mm_utils.py` | AnyRes image tiling, patch extraction |
| `llava/train/train_mem.py` | SFT entry point |
| `llava/train/train_dpo.py` | DPO entry point |
| `llava/train/llava_trainer.py` | LLaVATrainer + LLaVADPOTrainer |
| `data_generation/data_generation.py` | Iterative chain generation via Qwen2-VL + vLLM |
| `data_check.py` | LLM-judge quality scorer |
| `infer_reason_model.py` | Standalone reasoning agent demo |
| `infer_summary_model.py` | Standalone summary agent demo |
| `infer_two_models.py` | Full two-agent pipeline demo |
| `scripts/insight-v/llava_next_reason.sh` | Train reasoning agent (SFT) |
| `scripts/insight-v/llava_next_summary.sh` | Train summary agent (SFT) |
| `scripts/insight-v/llava_dpo.sh` | Train reasoning agent (DPO) |

---

## 5. The Gotcha — Common Misconception

> **"The two agents are different models."**

They are not. They start from the **exact same base model checkpoint** and are fine-tuned with different datasets and objectives. Architecturally they are identical — same vision encoder, same projector, same LLM weights as starting point. The differentiation comes entirely from the training data:

- The reasoning agent only ever sees data where the correct output is a long reasoning chain.
- The summary agent sees both correct and *intentionally flawed* reasoning chains, so it learns to be a critic, not a parrot.

A closely related misconception: **the summary agent does not always use the reasoning chain**. It is explicitly trained to decide whether to trust the chain or ignore it. If you pass a hallucinated reasoning chain to it, a well-trained summary agent should override it and answer directly. This robustness is by design, achieved by including flawed-reasoning examples in the summary training data at multiple score levels (High / Mid / Low quality).

---

## 6. Performance Results (from paper, Table 1)

| Model | MMMU | ChartQA | MathVista | MMStar | Avg |
|---|---|---|---|---|---|
| LLaVA-NeXT (baseline) | 36.9 | 75.7 | 45.9 | 57.0 | 40.2 |
| + Multi-Agent | 40.8 | 81.2 | 47.4 | 58.6 | 44.5 |
| + Iterative DPO (Insight-V-LLaVA) | 42.0 | 81.5 | 49.8 | 61.5 | **47.2 (+7.0%)** |
| Our Base Model | 47.1 | 81.2 | 56.9 | 57.0 | 48.7 |
| + Iterative DPO (Insight-V) | 50.2 | 81.5 | 59.9 | 61.5 | **51.6 (+2.9%)** |
