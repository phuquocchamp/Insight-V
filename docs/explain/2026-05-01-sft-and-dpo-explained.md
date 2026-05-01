# SFT and DPO Explained — From Basics to Insight-V

This document explains Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO) from the ground up, then shows exactly how Insight-V uses both.

---

## Background: How a Language Model Learns

Before explaining SFT and DPO, it helps to understand the two-phase life of any modern language model.

### Phase 1 — Pre-training

A model like LLaMA-3 is trained on hundreds of billions of tokens scraped from the internet. The only task: **predict the next token**. After this, the model has broad world knowledge but behaves like an autocomplete engine — it will happily complete a question with more questions, or generate harmful text if the internet contained harmful text.

```mermaid
flowchart LR
    DATA[Internet text<br>trillions of tokens] --> PT[Pre-training<br>next-token prediction]
    PT --> BASE[Base Model<br>'knows a lot,<br>behaves randomly']
```

### Phase 2 — Alignment

The base model is then "aligned" to behave the way humans want: helpful, honest, following instructions. This is where **SFT** and **DPO** come in. They are both alignment techniques — different tools for the same goal.

```mermaid
flowchart LR
    BASE[Base Model] --> SFT[SFT<br>teach correct behavior]
    SFT --> INST[Instruction-following<br>Model]
    INST --> DPO[DPO<br>prefer better behavior]
    DPO --> ALIGNED[Aligned Model ✓]
```

---

## Supervised Fine-Tuning (SFT)

### The core idea

SFT is the simplest form of teaching: **show the model examples of correct behavior and have it imitate them**.

You collect a dataset of `(input → correct output)` pairs written or curated by humans, then train the model to reproduce those exact outputs given those inputs. The training signal is a standard cross-entropy loss — the same mathematics as pre-training, just on a much smaller, carefully-chosen dataset.

```mermaid
flowchart TD
    subgraph Dataset
        D1["Q: What is the capital of France?<br>A: Paris."]
        D2["Q: Summarize this paragraph.<br>A: The paragraph discusses..."]
        D3["Q: &lt;image&gt; Describe what you see.<br>A: The image shows a dog..."]
    end

    Dataset --> LOSS[Cross-entropy loss<br> model output vs. correct answer]
    LOSS --> UPDATE[Gradient update<br>adjust model weights]
    UPDATE --> MODEL[Model learns to<br>produce correct outputs]
```

### What SFT teaches

SFT teaches the model **what to say** and **how to format** responses. After SFT, the model:

- Follows the instruction format you defined
- Produces outputs that look like your training examples
- Has learned the "style" of correct behavior for your task

### What SFT cannot teach

SFT only trains on chosen correct outputs. It has no mechanism to:

- Distinguish _better_ correct answers from _worse_ correct answers
- Learn from negative examples (bad responses, hallucinations, wrong reasoning)
- Understand relative quality — "this answer is good, but that one is better"

### SFT data format

```json
{
  "input": "<image><br>Which method performs best?<br>A. Baseline  B. CoT  C. Insight-V",
  "output": "<thoughts><br>Step 1: Look at the benchmark table...<br>Step 2: Compare the scores...<br>Step 3: Insight-V has the highest score.<br></thoughts>"
}
```

---

## Direct Preference Optimization (DPO)

### The problem SFT leaves unsolved

Imagine you teach a student by showing only perfect essays. The student learns to write essays that _look_ like the examples — but they have never been corrected when they write something wrong, and they have never been shown two essays side by side and asked "which is better?"

DPO solves this by training on **preference pairs**: for the same input, you have a _chosen_ (better) response and a _rejected_ (worse) response.

### Where DPO came from: RLHF

To understand DPO, you first need to know what it replaced.

The previous approach was **RLHF** (Reinforcement Learning from Human Feedback):

```mermaid
flowchart TD
    SFT_MODEL[SFT Model] --> GEN[Generate many responses<br>for each prompt]
    GEN --> HUMAN[Human annotators<br>rank responses]
    HUMAN --> RM[Train a Reward Model<br>to predict human preferences]
    RM --> PPO[PPO Reinforcement Learning<br>optimize SFT model against reward]
    PPO --> ALIGNED[Aligned Model]

    style RM fill:#f9a,stroke:#333
    style PPO fill:#f9a,stroke:#333
```

RLHF works well but is **very complex**: it requires training a separate reward model, running a full RL loop with PPO, careful hyperparameter tuning to avoid the model "gaming" the reward signal, and significant compute overhead.

### DPO: the same goal, much simpler

DPO (Rafailov et al., 2023) proved mathematically that you can skip the reward model and the RL loop entirely. You can train directly on preference pairs using a simple classification-style loss:

> "Given this input, make the _chosen_ response more likely and the _rejected_ response less likely."

```mermaid
flowchart TD
    subgraph Preference Pair
        direction LR
        P["Input: &lt;image&gt; + question"]
        C["Chosen ✓<br>correct reasoning chain<br>leads to right answer"]
        R["Rejected ✗<br>wrong reasoning chain<br>leads to wrong answer"]
    end

    P --> LOSS["DPO Loss<br>increase P(chosen | input)<br>decrease P(rejected | input)"]
    LOSS --> UPDATE[Gradient update]
    UPDATE --> MODEL[Model learns to<br>prefer correct reasoning]
```

### The DPO loss (intuition, no math required)

DPO compares two probabilities:

- How much more likely is the _chosen_ response vs. _rejected_ response **under the current model**?
- How much more likely was it under the **reference model** (the SFT checkpoint before DPO)?

If the current model already strongly prefers the chosen response, the loss is small (nothing to fix). If it still assigns similar probability to both, the loss is large (push them apart). A reference model is used as an anchor to prevent the model from drifting too far from what SFT taught it.

```mermaid
flowchart LR
    REF[Reference Model<br>SFT checkpoint<br>frozen] --> RATIO[Log probability ratio<br>chosen vs. rejected]
    CURR[Current Model<br>being trained] --> RATIO
    RATIO --> LOSS[DPO Loss]
    LOSS --> UPDATE[Update current model only]
```

### DPO data format

```json
{
  "input": "<image><br>Which method performs best?<br>A. Baseline  B. CoT  C. Insight-V",
  "chosen": "<thoughts><br>Step 1: Examine the scores carefully...<br>Insight-V scores 72.3, highest.<br></thoughts><br>The answer is C.",
  "rejected": "<thoughts><br>Baseline looks similar to the others.<br></thoughts><br>The answer is A."
}
```

### SFT vs. DPO: side by side

|                        | SFT                                  | DPO                                                                |
| ---------------------- | ------------------------------------ | ------------------------------------------------------------------ |
| Data format            | `(input, correct output)`            | `(input, chosen output, rejected output)`                          |
| Training signal        | Imitate correct examples             | Prefer chosen over rejected                                        |
| What it teaches        | _What_ the right behavior looks like | _Which_ behavior is relatively better                              |
| Analogy                | Showing a student model essays       | Showing a student two essays and asking "which is better and why?" |
| Compute                | One model forward+backward pass      | Two model passes per step (current + reference)                    |
| Requires RL loop?      | No                                   | No                                                                 |
| Requires reward model? | No                                   | No                                                                 |

---

## How Insight-V Uses SFT and DPO

### The two-stage training flow

```mermaid
flowchart TD
    BASE["Base Model<br>LLaVA-NeXT LLaMA-3 8B<br>pre-trained + pre-aligned"]

    BASE --> SFT_R["SFT Stage 1-A<br>Reason Model<br>llava_next_reason.sh<br>2 epochs, lr=5e-6"]
    BASE --> SFT_S["SFT Stage 1-B<br>Summary Model<br>llava_next_summary.sh<br>1 epoch, lr=1e-5"]

    SFT_R --> RM_SFT["Reason Model<br>SFT checkpoint<br>Can produce &lt;thoughts&gt; chains"]
    SFT_S --> SM["Summary Model ✓<br>final checkpoint<br>Can verify + summarise"]

    RM_SFT --> DPO_STAGE["DPO Stage 2<br>llava_dpo.sh<br>2 epochs, lr=5e-6<br>DPO_FORWARD=1"]
    RM_SFT --> REF["Reference Model<br>frozen copy of SFT checkpoint<br>anchors DPO training"]
    REF --> DPO_STAGE

    DPO_STAGE --> RM_DPO["Reason Model ✓<br>DPO checkpoint<br>Produces higher-quality chains"]
```

### Stage 1: Why SFT first?

The base model has never seen `<thoughts>…</thoughts>` chains. It does not know what format to produce, what "step-by-step visual reasoning" looks like, or how to use the `<thoughts>` special token.

SFT solves this: it shows the model thousands of examples of correct reasoning chains and correct summaries. After Stage 1, both agents know _how_ to perform their role.

Key difference between the two SFT models:

|                   | Reason Model SFT                                           | Summary Model SFT                                     |
| ----------------- | ---------------------------------------------------------- | ----------------------------------------------------- |
| Training data     | Long reasoning chains with `<thoughts>`                    | `(question + reasoning chain → final answer)` triples |
| Vision layer used | Last layer (`-1`) — richer features for detailed reasoning | Second-to-last layer (`-2`) — slightly more abstract  |
| Epochs            | 2                                                          | 1                                                     |
| Learning rate     | 5e-6                                                       | 1e-5                                                  |
| Goal              | Learn to reason step-by-step                               | Learn to verify and summarise                         |

### Stage 2: Why DPO on top of SFT?

After SFT, the reason model can produce reasoning chains — but it doesn't know which chains are _good_ vs. _bad_. Both a correct chain and a hallucinated chain look plausible to it.

DPO uses the quality scores from `data_check.py` (the LLM judge) to create preference pairs:

- **Chosen**: reasoning chain that led to the correct final answer
- **Rejected**: reasoning chain that led to the wrong final answer

Training on these pairs pushes the model to prefer the style, structure, and logic of correct chains — without needing to label every single reasoning step by hand.

```mermaid
flowchart LR
    DC["data_check.py<br>LLM judge scores<br>each generated chain"]
    DC -->|score=1 correct| CH["Chosen samples"]
    DC -->|score=0 wrong| RJ["Rejected samples"]
    CH --> PAIR["Preference pairs<br>(input, chosen, rejected)"]
    RJ --> PAIR
    PAIR --> DPO["DPO training<br>llava_dpo.sh"]
```

### Where each stage lives in the code

| Concept                       | File                                                               |
| ----------------------------- | ------------------------------------------------------------------ |
| SFT training loop             | `llava/train/train.py`                                             |
| SFT entrypoint                | `llava/train/train_mem.py`                                         |
| DPO training loop             | `llava/train/train_dpo.py`                                         |
| SFT + DPO trainer classes     | `llava/train/llava_trainer.py` (`LLaVATrainer`, `LLaVADPOTrainer`) |
| DPO library (used internally) | `trl.trainer.DPOTrainer`                                           |
| Data quality scoring          | `data_check.py`                                                    |
| SFT reason script             | `scripts/insight-v/llava_next_reason.sh`                           |
| SFT summary script            | `scripts/insight-v/llava_next_summary.sh`                          |
| DPO script                    | `scripts/insight-v/llava_dpo.sh`                                   |

---

## Key Hyperparameters Explained

These appear in the training scripts — here is what each one actually controls.

| Parameter                                             | What it does                                                                                                                                           |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--num_train_epochs`                                  | How many times the model sees the full dataset                                                                                                         |
| `--learning_rate`                                     | How large each weight update step is. Too high → unstable. Too low → slow.                                                                             |
| `--gradient_accumulation_steps`                       | Simulate a larger batch by accumulating gradients across N steps before updating. Effective batch = `per_device_batch × num_gpus × accumulation_steps` |
| `--model_max_length 12288`                            | Maximum token sequence length. Must be long to fit full reasoning chains.                                                                              |
| `--mm_use_think_token True`                           | Adds `<thoughts>` and `</thoughts>` as special tokens to the vocabulary                                                                                |
| `--mm_tunable_parts mm_mlp_adapter,mm_language_model` | Only train the projector and LLM — keep the vision encoder frozen                                                                                      |
| `--mm_vision_select_layer -1`                         | Use the **last** layer of the vision encoder (richer, task-specific features)                                                                          |
| `--mm_vision_select_layer -2`                         | Use the **second-to-last** layer (slightly more abstract features — used for summary model)                                                            |
| `--bf16 True`                                         | Use bfloat16 precision — same dynamic range as float32, half the memory                                                                                |
| `--gradient_checkpointing True`                       | Trade compute for memory: recompute activations on backward pass instead of storing them                                                               |
| `DPO_FORWARD=1` (env var)                             | Enables the DPO-specific two-model forward pass inside `LLaVADPOTrainer`                                                                               |

---

## Summary

```
Pre-training     → model learns world knowledge (next-token prediction on internet)
      ↓
SFT (Stage 1)   → model learns correct behavior by imitating labeled examples
      ↓
DPO (Stage 2)   → model learns to prefer better behavior by comparing chosen vs. rejected pairs
      ↓
Aligned model   → produces high-quality, correct visual reasoning chains
```

SFT is the foundation — you cannot do DPO without it, because DPO needs a working model to generate preference pairs from, and uses the SFT checkpoint as its reference anchor. DPO is the refinement layer — it takes a model that already knows _how_ to reason and teaches it _which_ reasoning is actually good.
