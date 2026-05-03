# Using Insight-V as a Standalone Benchmarking Pipeline

This document explains how to use Insight-V's **Reason → Summary pipeline** as a drop-in benchmarking wrapper around any pretrained vision-language model — without retraining anything.

---

## The Core Idea

The original Insight-V paper fine-tunes LLaVA-NeXT to create specialized agents, then benchmarks the result. That requires 8× A100 GPUs and weeks of training.

**This approach is different.** You use the pipeline structure — the two-agent decomposition and prompts — but plug in an *already pretrained* natively multimodal model (e.g. Qwen2.5-VL-3B). No LLaVA, no CLIP, no projector training, no custom tokenization code.

```
Question + Image
      │
      ▼
┌─────────────────────────────────┐
│        Reason Agent             │
│  (pretrained VLM, no finetune)  │
│  prompt: "think step by step"   │
└───────────────┬─────────────────┘
                │ reasoning chain
                ▼
┌─────────────────────────────────┐
│        Summary Agent            │
│  (same pretrained VLM)          │
│  prompt: "verify + answer"      │
└───────────────┬─────────────────┘
                │
                ▼
          Final Answer
```

The research question this answers: **does the Reason → Summary decomposition improve a pretrained VLM's benchmark scores compared to asking it directly?**

This is a valid, reproducible experiment that requires only one GPU and an afternoon.

---

## What You Replace vs. What You Keep

| Component | Original Insight-V | This Approach |
|---|---|---|
| Vision encoder | CLIP ViT-L/14-336 (separate, frozen) | Built into the VLM |
| MLP projector | Trained from scratch in Stage 1 | Does not exist |
| LLM backbone | LLaMA-3 8B (fine-tuned) | Qwen2.5-VL-3B (pretrained, unchanged) |
| Reason Agent | Fine-tuned with SFT+DPO | Same pretrained VLM, reasoning prompt only |
| Summary Agent | Fine-tuned with SFT | Same pretrained VLM, summary prompt only |
| `preprocess_llama3()` | LLaMA-3 double-BOS workaround | Replaced by `processor()` from HuggingFace |
| `load_pretrained_model()` | Loads CLIP + projector + LLM | Replaced by `from_pretrained()` |
| Training pipeline | `train_mem.py`, `train_dpo.py`, DeepSpeed | Not needed |
| `llava/` directory | Required | Not needed |

---

## Recommended Model

**Qwen2.5-VL-3B-Instruct** (`Qwen/Qwen2.5-VL-3B-Instruct`)

| Property | Value |
|---|---|
| Parameters | ~3B total (built-in ViT + LLM) |
| VRAM (inference, BF16) | ~6–8 GB |
| MMMU | 53.1 (vs. original Insight-V 42.0) |
| MathVista | 61.6 (vs. original Insight-V 49.8) |
| Chat template | Native (`apply_chat_template`) — no workarounds |
| Training frameworks | ms-swift, LLaMA-Factory (if you later want to fine-tune) |

The base model scores already exceed the original Insight-V paper results on MMMU and MathVista before any pipeline is applied. This makes it a strong starting point.

---

## How the Two Prompts Work

Both agents use the **same pretrained model**. What changes is only the prompt.

### Reason Agent prompt

The model is told to think step-by-step and only output its reasoning process, not a final answer.

```
<image>
{question}

Perform step-by-step reasoning about the problem. Only provide the reasoning process.
```

The model produces a reasoning chain. You parse it out of the response text.

### Summary Agent prompt

The model receives the original question plus the reasoning chain. It is told to judge whether the chain is correct — if yes, summarize the answer; if no, answer independently.

```
<image>
I will give you a reasoning process of the question. You should determine whether the
reasoning process is correct about the question. If it is correct, please summarize the
answer based on the reasoning process. If it is incorrect, answer the question and ignore
the reasoning process. You should directly give the summarization or answer as if you are
directly answering the QUESTION without saying your judgement about the reasoning process.

QUESTION: {question}

REASON PROCESS: {reasoning_chain}
```

These prompt templates come directly from `infer_reason_model.py` and `infer_summary_model.py` in the original codebase. Nothing changes except the model that receives them.

---

## Standalone Inference Script

Below is a self-contained script — no `llava/` imports, no CLIP, no projector. Drop this next to your existing scripts.

```python
# infer_insight_v_qwen.py
# Insight-V Reason->Summary pipeline using Qwen2.5-VL-3B
# Requires: pip install transformers>=4.45.0 pillow torch

import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info  # pip install qwen-vl-utils

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# ── Load model (shared between both agents) ─────────────────────────────────
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()


def run_agent(image: Image.Image, prompt: str, max_new_tokens: int = 4096) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.2,
            top_p=0.95,
        )

    # Strip the prompt tokens from the output
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def insight_v_pipeline(image: Image.Image, question: str) -> dict:
    # ── Stage 1: Reason Agent ────────────────────────────────────────────────
    reason_prompt = (
        f"{question}\n\n"
        "Perform step-by-step reasoning about the problem. "
        "Only provide the reasoning process."
    )
    reasoning_chain = run_agent(image, reason_prompt, max_new_tokens=4096)

    # ── Stage 2: Summary Agent ───────────────────────────────────────────────
    summary_prompt = (
        "I will give you a reasoning process of the question. You should determine "
        "whether the reasoning process is correct about the question. If it is correct, "
        "please summarize the answer based on the reasoning process. If it is incorrect, "
        "answer the question and ignore the reasoning process. You should directly give "
        "the summarization or answer as if you are directly answering the QUESTION "
        "without saying your judgement about the reasoning process.\n\n"
        f"QUESTION: {question}\n\n"
        f"REASON PROCESS: {reasoning_chain}"
    )
    final_answer = run_agent(image, summary_prompt, max_new_tokens=512)

    return {
        "reasoning_chain": reasoning_chain,
        "final_answer": final_answer,
    }


# ── Example usage ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    image = Image.open("example.png")
    question = (
        "Which method is best among the benchmarks?\n"
        "A. Baseline\n"
        "B. Chain-of-Thought\n"
        "C. Insight-V\n"
        "Answer the question with the options provided."
    )

    result = insight_v_pipeline(image, question)
    print("=== Reasoning Chain ===")
    print(result["reasoning_chain"])
    print("\n=== Final Answer ===")
    print(result["final_answer"])
```

Install dependencies:

```bash
pip install transformers>=4.45.0 qwen-vl-utils pillow torch
```

Run:

```bash
python infer_insight_v_qwen.py
```

VRAM usage: ~7 GB (one model instance shared between both agents).

---

## Batch Benchmark Script

For running over a dataset (e.g. MMMU, ChartQA, MathVista in JSONL format):

```python
# benchmark_insight_v_qwen.py
import json, argparse
from pathlib import Path
from PIL import Image
from infer_insight_v_qwen import insight_v_pipeline  # reuse the script above

def run_benchmark(data_path: str, image_root: str, output_path: str):
    results = []
    with open(data_path) as f:
        samples = [json.loads(line) for line in f]

    for sample in samples:
        image = Image.open(Path(image_root) / sample["image"])
        out = insight_v_pipeline(image, sample["question"])
        results.append({
            "id":             sample["id"],
            "question":       sample["question"],
            "ground_truth":   sample.get("answer", ""),
            "reasoning_chain": out["reasoning_chain"],
            "final_answer":   out["final_answer"],
        })

    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(results)} results to {output_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",   required=True, help="Path to JSONL benchmark file")
    p.add_argument("--images", required=True, help="Root directory of images")
    p.add_argument("--output", default="results.jsonl")
    args = p.parse_args()
    run_benchmark(args.data, args.images, args.output)
```

Run:

```bash
python benchmark_insight_v_qwen.py \
    --data   /path/to/mmmu_val.jsonl \
    --images /path/to/mmmu_images/ \
    --output results_mmmu.jsonl
```

---

## Using lmms-eval (Full Benchmark Suite)

[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) can run MMMU, ChartQA, MathVista, and MMStar with one command. To wrap the Insight-V pipeline inside it, create a custom model class:

```python
# lmms_eval_insight_v.py  — place in your project root
from lmms_eval.api.model import lmms
from PIL import Image
from infer_insight_v_qwen import insight_v_pipeline

class InsightVQwen(lmms):
    def __init__(self, **kwargs):
        super().__init__()
        # Model is loaded once in infer_insight_v_qwen.py at import time

    def generate_until(self, requests):
        results = []
        for request in requests:
            context, gen_kwargs, doc_to_visual, doc_id, task, split = (
                request.args
            )
            visuals = doc_to_visual(self.task_dict[task][split][doc_id])
            image = visuals[0] if visuals else Image.new("RGB", (224, 224))
            out = insight_v_pipeline(image, context)
            results.append(out["final_answer"])
        return results
```

Run the evaluation:

```bash
python -m lmms_eval \
    --model  insight_v_qwen \
    --tasks  mmmu_val,chartqa,mathvista \
    --output_path results/
```

---

## Comparison: What You Are Actually Testing

Running this benchmark answers a specific question:

| Comparison | What it measures |
|---|---|
| **Baseline** — direct Qwen2.5-VL-3B answer | Base model quality without any pipeline |
| **Insight-V pipeline** — Reason → Summary with same model | Whether the two-agent prompt structure helps |
| **Original Insight-V** (paper) — fine-tuned LLaVA-NeXT 8B | Full system with trained agents |

To get the baseline number, call `run_agent(image, question, max_new_tokens=512)` directly — skipping the pipeline — and score those answers separately.

The difference between the baseline and pipeline scores is the contribution of the Insight-V **prompt structure** alone, isolated from model quality.

---

## Limitations of This Approach

| Limitation | Notes |
|---|---|
| Agents are not specialized | Both agents use the same model weights; the original paper fine-tunes them separately with different objectives |
| No `<thoughts>` token training | The model never learned to structure reasoning this way; some answers may be unstructured |
| Two inference passes per sample | Doubles latency vs. direct answering; plan for ~2× time budget |
| Quality ceiling | Without SFT+DPO fine-tuning, the pipeline improvement may be smaller than the paper reports. This is expected and still worth measuring. |
| Memory for two instances | If you load two separate model instances (one per agent), VRAM doubles to ~14 GB. The script above reuses one instance. |

---

## If You Later Want to Fine-Tune

If benchmarking shows that the pipeline helps but quality is not high enough, the upgrade path is:

1. **Generate training data** — use `data_generation/data_generation.py` with Qwen2-VL (already supported) to produce reasoning chains
2. **SFT with ms-swift** — fine-tune Qwen2.5-VL-3B as the Reason Agent on reasoning chain data
3. **DPO with ms-swift** — refine the Reason Agent using chosen/rejected pairs from `data_check.py`
4. **SFT the Summary Agent** — separately fine-tune on `(question + chain → answer)` triples

This is the full Insight-V pipeline but applied to a lightweight model instead of LLaVA-NeXT. See `docs/superpowers/specs/2026-05-01-qwen3-insight-v-swap-design.md` for the detailed swap plan.
