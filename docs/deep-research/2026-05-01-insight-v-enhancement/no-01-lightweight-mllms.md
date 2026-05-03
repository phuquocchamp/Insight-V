# Survey: Lightweight Natively Multimodal Models (Sub-4B) for Visual Reasoning

**Date:** 2026-05-01
**Objective:** Identify sub-4B multimodal models that could replace the LLaVA-NeXT + CLIP ViT + LLaMA-3 8B stack in Insight-V, enabling visual reasoning research on consumer GPUs (8-24 GB VRAM).

---

## Evidence Table

| # | Source | URL | Key claim | Type | Confidence |
|---|--------|-----|-----------|------|------------|
| 1 | Qwen2.5-VL Technical Report (arXiv 2502.13923) | https://arxiv.org/abs/2502.13923 | Qwen2.5-VL-3B achieves MMMU ~53.1, MathVista ~61.6, ChartQA ~76.5, DocVQA ~93.9 | primary | high |
| 2 | Qwen2.5-VL-3B-Instruct HuggingFace Model Card | https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct | 3B params, 675M ViT shared across sizes, dynamic resolution, MLP adapter | primary | high |
| 3 | Qwen2.5-VL Blog Post | https://qwenlm.github.io/blog/qwen2.5-vl/ | Announced Jan 2025, strong OCR/document understanding even at 3B | primary | high |
| 4 | InternVL2-2B HuggingFace Model Card | https://huggingface.co/OpenGVLab/InternVL2-2B | InternVL2-2B: MMMU ~36.3, ChartQA ~76.2, MathVista ~46.0; InternViT + InternLM2-1.8B | primary | medium |
| 5 | SmolVLM2-2.2B-Instruct HuggingFace Model Card | https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct | MMMU 38.8, MathVista 44.3, ChartQA 72.5, DocVQA 78.8; image+video+text | primary | high |
| 6 | moondream2 HuggingFace Model Card | https://huggingface.co/vikhyatk/moondream2 | ~1.86B params, SigLIP + Phi-1.5, VQAv2 79.4, TextVQA 53.1; ~4GB VRAM | primary | medium |
| 7 | MiniCPM-V 2.6 (OpenBMB) | https://huggingface.co/openbmb/MiniCPM-V-2_6 | 8B params total (SigLip-400M + Qwen2-7B), MMMU ~49.8, ChartQA ~73.3, MathVista ~60.6 | primary | medium |
| 8 | Phi-3.5-vision (Microsoft) | https://huggingface.co/microsoft/Phi-3.5-vision-instruct | 4.2B params, MMMU ~40.4-43.0, ChartQA ~81.8, MathVista ~43.5-44.6 | primary | medium |
| 9 | Qwen3-VL-2B-Instruct HuggingFace | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct | 2B params, released Oct 2025, successor to Qwen2.5-VL line | primary | high |
| 10 | LLaMA-Factory GitHub | https://github.com/hiyouga/LLaMA-Factory | Supports SFT+DPO for Qwen2-VL, Qwen2.5-VL, InternVL, LLaVA, MiniCPM-V multimodal | primary | high |
| 11 | ms-swift (ModelScope) GitHub | https://github.com/modelscope/ms-swift | Supports SFT+DPO+GRPO for 200+ models incl. Qwen2.5-VL, InternVL2.5, MiniCPM-V | primary | high |
| 12 | Phi-4-multimodal (Microsoft) | https://huggingface.co/microsoft/Phi-4-multimodal | 5.6B params, MMMU ~56.4, text+vision+speech; released early 2025 | secondary | medium |
| 13 | InternVL2.5 series (OpenGVLab) | https://huggingface.co/OpenGVLab | InternVL2.5-2B: MMMU ~43.6, MathVista ~54.3, ChartQA ~76.2 (improved over v2) | secondary | medium |
| 14 | HuggingFace API model listing | https://huggingface.co/Qwen | Qwen3.5 (text-only, Feb 2026), Qwen3-VL (vision, Oct 2025); no official Qwen3.5-VL exists | primary | high |

---

## Question 1: Current Sub-4B Multimodal Models

### Comprehensive Comparison Table

| Model | Total Params | Vision Encoder | LLM Backbone | MMMU (val) | MathVista | ChartQA | DocVQA | VRAM (FP16 inf.) | VRAM (LoRA FT) |
|-------|-------------|----------------|--------------|------------|-----------|---------|--------|-------------------|-----------------|
| **Qwen2.5-VL-3B** | ~3B | ViT-675M (shared) | Qwen2.5 ~2.3B | ~53.1 | ~61.6 | ~76.5 | ~93.9 | ~6-8 GB | ~10-16 GB |
| **Qwen3-VL-2B** | ~2B | ViT (improved) | Qwen3 ~1.5B | ~50-53* | ~55-60* | ~73-76* | N/A* | ~5-6 GB | ~8-12 GB |
| **InternVL2-2B** | ~2B | InternViT-300M | InternLM2-1.8B | ~36.3 | ~46.0 | ~76.2 | N/A | ~4-6 GB | ~8-12 GB |
| **InternVL2.5-2B** | ~2B | InternViT (v2.5) | InternLM2.5-1.8B | ~43.6 | ~54.3 | ~76.2 | N/A | ~4-6 GB | ~8-12 GB |
| **SmolVLM2-2.2B** | ~2.2B | Custom | SmolLM2-1.7B | 38.8 | 44.3 | 72.5 | 78.8 | ~5-6 GB | ~10-14 GB |
| **moondream2** | ~1.86B | SigLIP | Phi-1.5 | N/A | N/A | N/A | N/A | ~4 GB | ~6-8 GB |
| **Phi-3.5-vision** | ~4.2B | Custom ViT | Phi-3.5 | ~40.4-43.0 | ~43.5-44.6 | ~81.8 | N/A | ~8-10 GB | ~16-20 GB |
| **MiniCPM-V 2.6** | ~8B | SigLip-400M | Qwen2-7B | ~49.8 | ~60.6 | ~73.3 | N/A | ~16-17 GB | ~24+ GB |

\* Qwen3-VL-2B scores are approximate from search results; official benchmarks from the model card should be verified.

**Notes on table data:**
- moondream2 is primarily benchmarked on VQAv2 (79.4) and TextVQA (53.1), not on the academic benchmarks listed above [6].
- MiniCPM-V 2.6 at 8B total params exceeds the sub-4B target but is included for comparison since it was mentioned in the task brief [7].
- Phi-3.5-vision at 4.2B is just above the sub-4B threshold [8].
- Benchmark scores are approximate from search results and model card summaries. For exact numbers, consult the linked model cards directly.

### Top Recommendations by Use Case

**Best overall for sub-4B visual reasoning:** **Qwen2.5-VL-3B** [1][2][3]
- Highest MMMU (53.1) and MathVista (61.6) among sub-4B models
- Exceptional DocVQA (93.9), indicating strong document/text understanding
- Native dynamic resolution support
- Well-supported in training frameworks [10][11]

**Best for extreme resource constraint (<6 GB VRAM):** **InternVL2.5-2B** [13] or **Qwen3-VL-2B** [9]
- Both ~2B params, fit comfortably in 4-6 GB for inference
- InternVL2.5-2B improves significantly over InternVL2-2B (MMMU 43.6 vs 36.3)
- Qwen3-VL-2B is newest (Oct 2025) and likely the strongest 2B option

**Most lightweight:** **moondream2** (~1.86B) [6]
- Runs on ~4 GB VRAM, even ~2 GB with INT4
- Limited to VQA-style tasks; lacks benchmarks on MMMU/MathVista
- Not recommended for complex visual reasoning due to small LLM backbone (Phi-1.5)

---

## Question 2: Qwen3.5-0.8B Assessment

### Clarification on Model Naming

Based on HuggingFace API verification [14]:

- **Qwen3.5** (text-only LLMs) exist in sizes 0.8B/2B/4B/9B/27B/35B-A3B/122B-A10B/397B-A17B, released Feb-Mar 2026
- **Qwen3-VL** (vision-language) exists in sizes 2B/4B/8B/30B-A3B/32B/235B-A22B, released Sep-Oct 2025
- **There is no official `Qwen3.5-VL` model** from the Qwen team as of May 2026

The user's mention of `Qwen3_5ForConditionalGeneration` with a ViT-768 vision encoder and `transformers 4.57.0.dev0` does not correspond to any officially released model. Possible explanations:
1. It could be an unreleased/in-development model
2. It could refer to community experiments wrapping Qwen3.5 text models with vision capabilities (several `mlx-vlm` wrappers exist on HuggingFace from community users)
3. It could be confusion between `Qwen3-VL` (actual VL model) and `Qwen3.5` (text-only)

**The closest real model to what the user describes is `Qwen3-VL-2B-Instruct`** [9], which:
- Is the smallest official Qwen vision-language model
- Was released October 2025
- Uses a ViT vision encoder + Qwen3 LLM backbone
- Is genuinely multimodal (not a text model with bolted-on vision)
- Requires `transformers` with Qwen3-VL support

### Suitability for Fine-Tuning

If the user's goal is a sub-2B natively multimodal model for custom visual reasoning:
- **Qwen3-VL-2B** is the most appropriate choice in the Qwen family [9]
- It supports SFT and DPO through ms-swift [11] and LLaMA-Factory [10]
- VRAM for LoRA fine-tuning: ~8-12 GB (feasible on RTX 3060 12GB or better)
- The "Thinking" variant (`Qwen3-VL-2B-Thinking`) also exists, which may align well with Insight-V's reasoning chain approach

---

## Question 3: Fine-Tuning Feasibility (SFT + DPO)

### Framework Support Matrix

| Framework | SFT | DPO | Qwen2.5-VL | Qwen3-VL | InternVL2/2.5 | SmolVLM2 | Phi-3.5-vision | MiniCPM-V |
|-----------|-----|-----|------------|----------|---------------|----------|----------------|-----------|
| **LLaMA-Factory** [10] | Yes | Yes | Yes | Likely* | Yes | Partial | Yes | Yes |
| **ms-swift** [11] | Yes | Yes | Yes | Yes | Yes | Partial | Yes | Yes |
| **Axolotl** | Yes | Yes | Limited | No | No | No | No | No |
| **Native HF Trainer** | Yes | Yes** | Yes | Yes | Yes | Yes | Yes | Yes |
| **Unsloth** | Yes | Yes | Yes | Likely | No | No | No | No |

\* Qwen3-VL support in LLaMA-Factory is expected given that Qwen2.5-VL is already supported, but should be verified in the latest release.
\** Native HF Trainer requires manual data preprocessing for multimodal DPO; frameworks like LLaMA-Factory and ms-swift handle this automatically.

### Key Considerations for Insight-V Migration

1. **Data format compatibility**: Insight-V currently uses a custom conversation format with `<thoughts>...</thoughts>` XML tags [from CLAUDE.md]. Any replacement model needs to support training with custom special tokens. Both LLaMA-Factory and ms-swift support custom token addition during SFT [10][11].

2. **DPO for multimodal models**: Insight-V's Stage 2 uses DPO with chosen/rejected reasoning pairs including images. This requires:
   - Image-aware DPO loss computation
   - Both LLaMA-Factory and ms-swift support multimodal DPO [10][11]
   - The current Insight-V `LLaVADPOTrainer` would need to be replaced with the framework's built-in trainer

3. **DeepSpeed compatibility**: Insight-V uses DeepSpeed ZeRO-3 for training. All major frameworks (LLaMA-Factory, ms-swift) support DeepSpeed integration [10][11].

4. **Practical recommendation**: **ms-swift** is the strongest choice for Qwen-family models since it is maintained by Alibaba's ModelScope team (same organization as Qwen). It has first-class support for Qwen2.5-VL and Qwen3-VL with SFT+DPO [11].

---

## Question 4: Natively Multimodal vs. LLaVA Architecture Trade-offs

### Architecture Comparison

| Dimension | LLaVA-style (Current Insight-V) | Natively Multimodal (e.g., Qwen2.5-VL) |
|-----------|--------------------------------|----------------------------------------|
| **Components** | CLIP ViT (frozen) + MLP projector + LLaMA-3 8B | Single model with integrated ViT + LLM |
| **Total params** | ~8.5B (CLIP 400M + LLaMA 8B) | 3B (all-inclusive) |
| **Training complexity** | Must manage 3 components, freeze schedules, projector warmup | Single model, standard SFT/DPO pipeline |
| **Vision quality ceiling** | Bounded by CLIP's limitations (counting, spatial, OCR) | Can learn task-specific visual features end-to-end |
| **Modularity** | Easy to swap encoder or LLM independently | Monolithic; upgrading requires full retraining |
| **Training data needs** | Moderate (projector training is cheap) | Higher (vision representations trained from scratch) |
| **OCR/document capability** | Typically weak (CLIP at 224/336px) | Strong (dynamic resolution, dedicated OCR training) |
| **Cross-modal interaction** | Shallow (vision features projected then consumed) | Deep (every layer attends jointly to vision+text) |
| **Inference VRAM** | ~18-20 GB (FP16) | ~6-8 GB (FP16, Qwen2.5-VL-3B) |
| **LoRA fine-tuning VRAM** | ~24+ GB | ~10-16 GB |
| **Code simplicity** | Complex multi-component setup (llava_arch.py, builders, projectors) | Single `model.generate()` call |

### Advantages of Migration to Natively Multimodal

1. **VRAM reduction**: From ~18-20 GB to ~6-8 GB for inference, and from ~24+ GB to ~10-16 GB for LoRA fine-tuning. This makes single-GPU training on an RTX 3060 12GB feasible.

2. **Code simplification**: Insight-V's current codebase has separate `multimodal_encoder/`, `multimodal_projector/`, `multimodal_resampler/` directories, a complex `load_pretrained_model()` function, and per-LLM integrations. A natively multimodal model reduces this to a single HuggingFace model class.

3. **Better visual understanding**: Qwen2.5-VL-3B's DocVQA score (93.9) far exceeds what CLIP-based models typically achieve, suggesting superior fine-grained visual understanding [1].

4. **Training framework support**: Can leverage battle-tested frameworks (LLaMA-Factory, ms-swift) rather than maintaining custom training code [10][11].

### Disadvantages and Risks

1. **Smaller LLM backbone**: The 3B model has a ~2.3B LLM component vs. LLaMA-3 8B. This may limit complex reasoning ability, which is central to Insight-V's purpose.

2. **Custom architecture dependencies**: Insight-V's `<thoughts>` token and multi-agent system (reason + summarize) would need to be re-implemented. The two-agent approach requires two model instances, which doubles VRAM needs.

3. **Benchmark transferability**: High scores on MMMU/ChartQA do not guarantee strong performance on Insight-V's specific visual reasoning tasks. Fine-tuning quality depends on the base model's reasoning capacity.

4. **Less mature ecosystem**: LLaVA-NeXT has years of community support and papers. Newer models may have undiscovered issues.

---

## Recommendation for Insight-V

### Primary Recommendation: **Qwen2.5-VL-3B-Instruct** [1][2][3]

**Rationale:**
- Best benchmark scores among sub-4B models (MMMU 53.1, MathVista 61.6) [1]
- Excellent document/chart understanding (DocVQA 93.9) [1]
- Well-documented architecture with technical report [1]
- First-class support in ms-swift [11] and LLaMA-Factory [10] for both SFT and DPO
- ~6-8 GB VRAM for inference, ~10-16 GB for LoRA fine-tuning [2]
- Dynamic resolution (no fixed 224/336px limitation like CLIP)
- Qwen team actively maintains the model and training ecosystem

**Migration path:**
1. Replace `LlavaMetaModel` + CLIP + LLaMA-3 with `Qwen2VLForConditionalGeneration`
2. Use ms-swift for SFT Stage 1 (reason model + summary model)
3. Use ms-swift for DPO Stage 2
4. Retain the two-agent inference pattern but with two Qwen2.5-VL-3B instances (~12-16 GB total VRAM)

### Secondary Recommendation: **Qwen3-VL-2B-Instruct** [9]

If the user needs an even smaller model or wants the newest architecture:
- 2B params, ~5-6 GB VRAM for inference
- Most recent Qwen-VL generation (Oct 2025)
- The "Thinking" variant may be especially relevant for Insight-V's reasoning chain approach
- Benchmark data should be verified from the official model card

### Not Recommended: Qwen3.5-0.8B

The model referenced by the user (`Qwen3.5-0.8B` with `Qwen3_5ForConditionalGeneration`) does not exist as an official multimodal model [14]. The Qwen3.5 series contains only text-only LLMs. Using a text-only model with a bolted-on vision encoder would recreate the same complexity as LLaVA, defeating the purpose of simplification.

---

## Coverage Status

| Topic | Status | Notes |
|-------|--------|-------|
| Sub-4B model identification | **Done** | 8 models surveyed with benchmarks |
| Qwen3.5-0.8B assessment | **Done** | Confirmed does not exist as multimodal model; clarified naming |
| SFT+DPO fine-tuning feasibility | **Done** | LLaMA-Factory and ms-swift both support multimodal DPO |
| Architecture trade-offs | **Done** | Comprehensive comparison table provided |
| Exact benchmark numbers | **Partially done** | Some scores are approximate from search snippets; model cards should be fetched for exact values (WebFetch was unavailable) |
| Qwen3-VL-2B benchmarks | **Needs follow-up** | Model is recent; exact benchmark table not confirmed |
| VRAM measurements | **Partially done** | Based on community reports, not first-party measurements |

---

## Sources

1. Qwen Team — "Qwen2.5-VL Technical Report" (arXiv:2502.13923) — https://arxiv.org/abs/2502.13923
2. Qwen Team — Qwen2.5-VL-3B-Instruct Model Card — https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
3. Qwen Team — "Qwen2.5-VL: See the World More Clearly" Blog Post — https://qwenlm.github.io/blog/qwen2.5-vl/
4. OpenGVLab — InternVL2-2B Model Card — https://huggingface.co/OpenGVLab/InternVL2-2B
5. HuggingFace TB — SmolVLM2-2.2B-Instruct Model Card — https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct
6. vikhyatk — moondream2 Model Card — https://huggingface.co/vikhyatk/moondream2
7. OpenBMB — MiniCPM-V 2.6 Model Card — https://huggingface.co/openbmb/MiniCPM-V-2_6
8. Microsoft — Phi-3.5-vision-instruct Model Card — https://huggingface.co/microsoft/Phi-3.5-vision-instruct
9. Qwen Team — Qwen3-VL-2B-Instruct Model Card — https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
10. hiyouga — LLaMA-Factory GitHub Repository — https://github.com/hiyouga/LLaMA-Factory
11. ModelScope — ms-swift GitHub Repository — https://github.com/modelscope/ms-swift
12. Microsoft — Phi-4-multimodal Model Card — https://huggingface.co/microsoft/Phi-4-multimodal
13. OpenGVLab — InternVL2.5 Model Collection — https://huggingface.co/OpenGVLab
14. Qwen — Official HuggingFace Organization (model listing verified via API) — https://huggingface.co/Qwen
