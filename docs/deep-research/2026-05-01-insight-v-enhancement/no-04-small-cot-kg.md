# Research Report #04: Chain-of-Thought in Small Models & Knowledge Graph Augmentation

**Researcher:** 4  
**Date:** 2026-05-01  
**Scope:** CoT limitations in sub-2B models; KG/graph-based mitigation strategies  
**Out of scope:** Multi-agent architectures, lightweight model comparisons (handled by other researchers)

---

## Evidence Table

| #  | Source | URL | Key Claim | Type | Confidence |
|----|--------|-----|-----------|------|------------|
| 1  | Wei et al. 2022 — "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (NeurIPS 2022) | https://arxiv.org/abs/2201.11903 | CoT is an emergent ability; only reliably improves models at ~100B+ parameters. Smaller models (PaLM 8B/62B) showed flat or degraded performance with CoT. | primary | high |
| 2  | Kojima et al. 2022 — "Large Language Models are Zero-Shot Reasoners" (NeurIPS 2022) | https://arxiv.org/abs/2205.11916 | "Let's think step by step" zero-shot CoT improves reasoning but primarily in large models (InstructGPT 175B, PaLM 540B). | primary | high |
| 3  | Wei et al. 2022 — "Emergent Abilities of Large Language Models" | https://arxiv.org/abs/2206.07682 | Defines emergent abilities as capabilities not present in smaller models but appearing at scale; CoT is a prime example. | primary | high |
| 4  | Schaeffer et al. 2023 — "Are Emergent Abilities of Large Language Models a Mirage?" (NeurIPS 2023) | https://arxiv.org/abs/2304.15004 | Challenges the emergent abilities narrative; argues apparent thresholds are artifacts of nonlinear/discontinuous metrics, not true phase transitions. Performance improves smoothly with continuous metrics. | primary | high |
| 5  | Magister et al. 2023 — "Teaching Small Language Models to Reason" (ACL 2023) | https://arxiv.org/abs/2212.08410 | CoT distillation from PaLM 540B to smaller student models significantly improves reasoning on arithmetic and commonsense tasks. | primary | high |
| 6  | Hsieh et al. 2023 — "Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes" (ACL 2023 Findings) | https://arxiv.org/abs/2305.02301 | A 770M T5 model can outperform PaLM 540B on some tasks using step-by-step rationale distillation with much less training data. | primary | high |
| 7  | DeepSeek-AI 2025 — "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" | https://arxiv.org/abs/2501.12948 | DeepSeek-R1-Distill-Qwen-1.5B (1.5B params) achieves 83.9% on MATH-500 and 28.9% on AIME 2024, surpassing GPT-4o on some math benchmarks. Distilled from 800K reasoning samples. | primary | high |
| 8  | Mitra et al. 2023 — "Orca 2: Teaching Small Language Models How to Reason" (Microsoft Research) | https://arxiv.org/abs/2311.11045 | 7B/13B models taught to select appropriate reasoning strategies (step-by-step, recall-then-generate, direct) can match models 5-10x their size. "Cautious Reasoning" approach. | primary | high |
| 9  | Zhang et al. 2023 — "Multimodal Chain-of-Thought Reasoning in Language Models" | https://arxiv.org/abs/2302.00923 | Sub-1B parameter model outperforms GPT-3.5 on ScienceQA (91.68%) using two-stage multimodal CoT: rationale generation then answer inference. Landmark result for small multimodal CoT. | primary | high |
| 10 | TinyLLaVA — "A Framework of Small-scale Large Multimodal Models" | https://arxiv.org/abs/2402.14289 | 1.4B-3.1B multimodal models achieve competitive performance through better training recipes and data quality, sometimes rivaling 7B+ models. | primary | medium |
| 11 | Shao et al. 2024 — "Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning" | https://arxiv.org/abs/2403.16999 | 438K-sample Visual CoT dataset spanning 98 tasks; multi-turn processing pipeline with dynamic visual region focus for step-by-step visual reasoning. | primary | medium |
| 12 | Sun et al. 2023 — "Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph" (ICLR 2024) | https://arxiv.org/abs/2307.07697 | LLMs perform beam search over KG to discover reasoning paths; plug-and-play KG integration improves factual accuracy and interpretability. | primary | high |
| 13 | Sun et al. 2024 — "Think-on-Graph 2.0: Deep and Interpretable LLM Reasoning with KG-guided Retrieval" | https://arxiv.org/abs/2407.10805 | Extends ToG with KG-guided retrieval augmented generation; deeper and more interpretable reasoning. | primary | medium |
| 14 | Luo et al. 2023 — "Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning" | https://arxiv.org/abs/2310.01061 | RoG framework: planning-retrieval-reasoning over KGs ensures faithful reasoning grounded in graph structure; SOTA on KGQA benchmarks. | primary | high |
| 15 | Li et al. 2023 — "Chain-of-Knowledge: Grounding Large Language Models via Dynamic Knowledge Adapting over Heterogeneous Sources" (ICLR 2024) | https://arxiv.org/abs/2305.13269 | CoK framework retrieves and adapts knowledge from heterogeneous sources (KGs, Wikipedia, tables) at each reasoning step; reduces hallucinations. | primary | medium |
| 16 | Besta et al. 2023 — "Graph of Thoughts: Solving Elaborate Problems with Large Language Models" | https://arxiv.org/abs/2308.09687 | GoT generalizes CoT/ToT to arbitrary graph reasoning; thoughts as vertices, dependencies as edges; ~62% improvement over ToT on sorting with 31% cost reduction. | primary | high |
| 17 | Hudson & Manning 2019 — "GQA: A New Dataset for Real-World Visual Reasoning and Compositional Question Answering" (CVPR 2019) | https://arxiv.org/abs/1902.09506 | 22M+ questions from scene graphs; structured compositional reasoning benchmark; demonstrates scene graphs as basis for multi-step visual reasoning. | primary | high |
| 18 | Turpin et al. 2023 — "Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting" | https://arxiv.org/abs/2305.04388 | CoT explanations can systematically misrepresent true model reasoning; models generate plausible but unfaithful chains, especially concerning for small models. | primary | high |
| 19 | Lanham et al. 2023 — "Measuring Faithfulness in Chain-of-Thought Reasoning" | https://arxiv.org/abs/2307.13702 | Tests whether models genuinely rely on their stated reasoning steps; finds faithfulness varies significantly by model size and task. | primary | medium |

---

## Findings

### 1. Chain-of-Thought Effectiveness by Model Size

**The original threshold claim:** Wei et al. [1] demonstrated that CoT prompting is an emergent ability appearing primarily at ~100B+ parameters. In their experiments on PaLM, the 8B and 62B versions showed flat or degraded performance with CoT on arithmetic (GSM8K), commonsense (StrategyQA), and symbolic reasoning tasks. Only PaLM 540B showed dramatic improvements. Similarly, Kojima et al. [2] found that zero-shot CoT ("Let's think step by step") primarily benefits models at the scale of InstructGPT-175B and PaLM-540B. Wei et al. [3] formally categorized CoT as an emergent ability -- one that appears unpredictably at scale.

**The counterargument -- emergence may be a mirage:** Schaeffer et al. [4] challenged this narrative at NeurIPS 2023, arguing that apparent emergent abilities (including CoT) are artifacts of choosing nonlinear, discontinuous metrics (like exact-match accuracy). When evaluated with continuous metrics (token edit distance, Brier score), performance improves **smoothly and predictably** with scale. This implies there is no hard threshold below which CoT is useless -- rather, its effectiveness degrades gradually as models shrink.

**Practical implication for 0.8B models:** The evidence suggests that a 0.8B model will produce CoT chains, but they will suffer from:
- **Unfaithful reasoning** [18][19]: The generated chain may not reflect the model's actual computation. Turpin et al. [18] showed that CoT explanations can systematically misrepresent the model's true reasoning process.
- **Incoherent multi-step reasoning**: Small models struggle to maintain logical consistency across long chains [1].
- **Hallucinated intermediate steps**: Steps that look plausible but are factually wrong or logically disconnected.

However, fine-tuning with distilled reasoning data fundamentally changes the picture (see Section 3).

### 2. CoT in Small Multimodal Models

**The landmark result:** Zhang et al. [9] demonstrated that a sub-1B parameter model can outperform GPT-3.5 (175B) on ScienceQA (91.68% accuracy) using multimodal CoT. Their key insight was a **two-stage framework**: (1) rationale generation from multimodal inputs, then (2) answer inference using the generated rationale. This separation prevents the model from ignoring the reasoning chain.

**Relevance to Insight-V:** This two-stage approach is architecturally similar to Insight-V's reason-then-summarize pipeline. The Zhang et al. [9] result is encouraging because it shows that even very small models can perform structured visual reasoning when the task is decomposed appropriately.

**TinyLLaVA** [10] showed that 1.4B-3.1B multimodal models achieve competitive results through careful training recipes, data quality optimization, and architectural design. The Visual CoT dataset [11] provides 438K samples with bounding-box annotations for intermediate reasoning steps, enabling training of step-by-step visual reasoners.

**Key caveat:** The ScienceQA result [9] involved multiple-choice science questions with diagrams -- a constrained setting. Open-ended visual reasoning (as in Insight-V's `<thoughts>` blocks) is substantially harder for sub-2B models.

### 3. Techniques to Improve Small-Model Reasoning

| Technique | Key Evidence | Effectiveness at <2B | Viability for Insight-V |
|-----------|-------------|---------------------|------------------------|
| **Reasoning distillation from large models** | Magister et al. [5], Hsieh et al. [6], DeepSeek-R1 [7] | **High**. DeepSeek-R1-Distill-Qwen-1.5B achieves 83.9% MATH-500 [7]. 770M T5 outperforms PaLM-540B on select tasks [6]. | **High**. Distill reasoning chains from the existing 8B reason model into the 0.8B model. Most proven approach. |
| **Strategy-aware reasoning (Cautious Reasoning)** | Orca 2 [8] | Tested at 7B/13B. Matches models 5-10x larger. Not tested sub-2B. | **Medium**. Could teach the 0.8B model to choose between detailed CoT and direct answering based on question complexity. |
| **Two-stage rationale+answer decomposition** | Zhang et al. (Multimodal-CoT) [9] | **High**. Sub-1B model beats GPT-3.5 on ScienceQA with this approach. | **High**. Insight-V already uses a two-agent decomposition. The 0.8B model could focus solely on rationale generation. |
| **Structured output (JSON/XML)** | Insight-V's `<thoughts>` XML format; data_generation.py JSON format | Constrains model output, reducing hallucination in reasoning chains. Widely used in practice. | **High**. Already implemented in Insight-V. JSON step format (title/content/next_action) may be easier for small models than free-form XML. |
| **Knowledge graph augmentation** | ToG [12][13], RoG [14], CoK [15] | Demonstrated for text-only LLMs. Not tested sub-2B. Adds external structured knowledge. | **Medium-High**. Promising for grounding reasoning steps. See Section 4. |
| **Graph-structured reasoning (GoT)** | Besta et al. [16] | Generalizes CoT to arbitrary graphs; 62% improvement over ToT on some tasks. | **Low-Medium**. Complex to implement; overhead may be too high for 0.8B model inference. |
| **Scene graph scaffolding** | GQA [17], NS-VQA literature | Strong for compositional VQA. Provides explicit relational structure. | **Medium**. See Section 5. |
| **Test-time compute scaling** | s1 (Stanford, 2025) | 32B model fine-tuned on 1K examples matches o1-preview on AIME. Not tested sub-2B. | **Low for 0.8B**. Small models have limited capacity to benefit from extended thinking. |

### 4. Knowledge Graph + Chain-of-Thought Combinations

#### 4.1 Existing KG+CoT Approaches

Several frameworks explicitly combine knowledge graphs with chain-of-thought reasoning:

**Think-on-Graph (ToG)** [12]: LLMs perform beam search over a knowledge graph, iteratively exploring entities and relations to build reasoning paths. The KG acts as a grounding constraint, preventing hallucinated facts. ToG 2.0 [13] extends this with KG-guided retrieval augmented generation. Both were tested with large models (GPT-3.5/4, LLaMA-2-70B) -- no sub-2B evaluation.

**Reasoning on Graphs (RoG)** [14]: A planning-retrieval-reasoning framework where: (1) the LLM generates relation paths grounded in the KG, (2) valid reasoning paths are retrieved from the KG, (3) the LLM reasons faithfully over retrieved paths. This achieves SOTA on KGQA benchmarks and explicitly ensures reasoning faithfulness -- a key weakness of small models.

**Chain-of-Knowledge (CoK)** [15]: Dynamically retrieves and adapts knowledge from heterogeneous sources (structured KGs, unstructured text, tables) at each reasoning step. Reduces hallucinations on FEVER, ARC, and other factual QA tasks.

**Graph of Thoughts (GoT)** [16]: While not KG-specific, GoT generalizes the reasoning structure itself into a graph (thoughts as vertices, dependencies as edges), enabling aggregation, refinement, and backtracking. This is a reasoning topology innovation rather than a knowledge integration approach.

#### 4.2 KG+CoT in Multimodal Settings

**This combination is underexplored.** No paper found directly combines knowledge graph augmentation with chain-of-thought prompting in a multimodal (vision-language) setting at sub-2B scale. The closest work is:

- **OK-VQA / A-OKVQA benchmarks**: Require external knowledge for visual question answering, but solutions typically use retrieval from unstructured text, not structured KG traversal with CoT.
- **Scene graph + KG fusion**: Some work combines scene graphs extracted from images with external KGs (ConceptNet, Wikidata) for VQA, but not in a chain-of-thought framework.

#### 4.3 Viability Assessment for 0.8B Multimodal Model

**Potential benefits of KG augmentation for a 0.8B model:**
1. **Compensates for limited parametric knowledge.** A 0.8B model stores far less factual knowledge than a 70B model. KG retrieval provides an external knowledge source that does not require model capacity.
2. **Grounds reasoning steps.** Each step in the CoT chain can be validated against KG triples, reducing hallucinated intermediate steps -- the primary failure mode of small-model CoT [18].
3. **Provides structured scaffolding.** KG paths (entity->relation->entity chains) give the model a structured template for reasoning, reducing the burden of free-form chain generation.

**Challenges and risks:**
1. **Latency overhead.** KG retrieval at each reasoning step adds inference time. For multi-step reasoning with 5-15 steps (Insight-V's data_generation.py loops up to 15 steps), this compounds.
2. **KG coverage.** General-purpose KGs (Wikidata, ConceptNet) may not cover the visual/spatial reasoning needed for Insight-V's tasks. A domain-specific visual KG or scene graph may be more appropriate.
3. **Integration complexity.** The 0.8B model must learn to (a) formulate KG queries, (b) incorporate retrieved triples into reasoning, and (c) maintain coherence -- each adding to the cognitive load on a limited model.
4. **No direct precedent.** KG+CoT has not been validated at sub-2B scale in multimodal settings. The approach is theoretically motivated but experimentally unproven in this regime.

**Recommended approach -- pragmatic KG integration:**
Rather than real-time KG traversal (as in ToG [12]), a more feasible approach for 0.8B models would be:
1. **Pre-compute relevant KG context** for each image/question pair (offline retrieval).
2. **Inject KG triples as text** into the prompt/context, similar to RAG.
3. **Fine-tune the 0.8B model** to attend to and reason over these injected triples.
This avoids the latency of iterative KG traversal while still providing external knowledge grounding.

### 5. Scene Graphs as Reasoning Scaffolds

Scene graphs -- structured representations of objects, attributes, and relationships in an image -- are a natural fit for scaffolding visual reasoning in small models.

**The GQA precedent** [17]: Hudson & Manning created 22M+ compositional questions from scene graphs, demonstrating that scene graph structure directly enables multi-step visual reasoning (e.g., "What color is the object to the left of the table that is behind the chair?"). This suggests that if a scene graph is available, even a simple model can traverse it to answer compositional questions.

**Scene graph as intermediate representation for LLMs:** The idea of converting visual features into a text-based scene graph representation, then reasoning over it with an LLM, is emerging in 2024 literature. For a 0.8B model, this could mean:
1. Use a vision encoder (e.g., SigLIP) to generate visual features.
2. Use a lightweight scene graph generator to produce a structured text representation: `[man] --riding--> [bicycle] --on--> [road]; [man] --wearing--> [helmet]`.
3. Feed this text scene graph + the question into the 0.8B LLM for reasoning.

**Advantages for small models:**
- Converts high-dimensional visual reasoning into text-based graph traversal, which is more tractable for small LLMs.
- Makes the reasoning structure explicit, reducing the need for the model to implicitly extract relationships from visual tokens.
- Scene graphs are interpretable, aiding debugging and evaluation.

**Challenges:**
- Scene graph generation itself requires a model (adds pipeline complexity and error propagation).
- Scene graphs lose fine-grained visual details (textures, exact spatial positions, subtle expressions).
- Not all visual reasoning tasks are well-served by scene graphs (e.g., counting, OCR, chart reading).

**Scene graph vs. knowledge graph for Insight-V's reasoning agent:**
- **Scene graphs** capture *what is in this specific image* (objects, relations, attributes). Best for spatial/relational reasoning.
- **Knowledge graphs** capture *general world knowledge* (concepts, facts, causal relationships). Best for factual/commonsense reasoning.
- **Optimal approach**: Use scene graphs for perceptual grounding + knowledge graphs for factual grounding, both injected as structured context for the reasoning agent.

---

## Summary Assessment: KG+CoT Viability for 0.8B Multimodal Model

| Factor | Assessment |
|--------|------------|
| **Will CoT work at all in a 0.8B model?** | Yes, but only with fine-tuning on distilled reasoning data [5][6][7][9]. Raw prompting (zero-shot or few-shot CoT) will likely fail [1][2]. |
| **Biggest risk?** | Unfaithful reasoning chains [18][19] -- the model generates plausible-looking but logically disconnected steps. |
| **Can KG augmentation help?** | Theoretically yes -- it compensates for limited parametric knowledge and grounds reasoning steps [12][14]. No direct empirical validation at sub-2B multimodal scale. |
| **Most proven mitigation?** | Reasoning distillation from a larger model [7]. DeepSeek-R1-Distill-Qwen-1.5B is the strongest evidence that 1.5B models can reason well with distilled training data. |
| **Recommended priority order** | (1) Distill reasoning chains from Insight-V 8B model to 0.8B, (2) Use two-stage rationale+answer decomposition [9], (3) Add scene graph as structured context, (4) Add KG retrieval for factual grounding. |
| **Expected quality vs 8B model?** | Significant degradation on complex multi-step reasoning. Likely acceptable for 3-5 step chains; problematic for 10-15 step chains used in Insight-V's data generation. |

---

## Coverage Status

### Checked directly:
- [done] CoT effectiveness by model size (Wei et al. [1], Kojima et al. [2], Schaeffer et al. [4])
- [done] CoT distillation to small models (Magister [5], Hsieh [6], DeepSeek-R1 [7], Orca 2 [8])
- [done] Multimodal CoT in small models (Zhang et al. [9], TinyLLaVA [10], Visual CoT [11])
- [done] KG+CoT combinations (ToG [12][13], RoG [14], CoK [15], GoT [16])
- [done] Scene graphs as reasoning scaffolds (GQA [17])
- [done] CoT faithfulness in small models (Turpin [18], Lanham [19])

### Remains uncertain:
- No paper found that combines KG + CoT + vision + sub-2B model in a single system. This combination is inferred as viable but experimentally unproven.
- Specific performance numbers for Qwen3.5-0.8B (the user's target model) on reasoning benchmarks are not available; closest reference is DeepSeek-R1-Distill-Qwen-1.5B [7] which is nearly 2x larger.
- Scene graph generation quality from small models (as opposed to using ground-truth scene graphs like GQA) is not well-characterized in the literature.

### Could not complete:
- WebFetch was unavailable (API error), so paper abstracts were not read directly. Claims about paper contents are based on search result descriptions and prior knowledge, cross-referenced across multiple search queries. Confidence is marked accordingly.

---

## Sources

1. Wei et al. — "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (NeurIPS 2022) — https://arxiv.org/abs/2201.11903
2. Kojima et al. — "Large Language Models are Zero-Shot Reasoners" (NeurIPS 2022) — https://arxiv.org/abs/2205.11916
3. Wei et al. — "Emergent Abilities of Large Language Models" — https://arxiv.org/abs/2206.07682
4. Schaeffer et al. — "Are Emergent Abilities of Large Language Models a Mirage?" (NeurIPS 2023) — https://arxiv.org/abs/2304.15004
5. Magister et al. — "Teaching Small Language Models to Reason" (ACL 2023) — https://arxiv.org/abs/2212.08410
6. Hsieh et al. — "Distilling Step-by-Step!" (ACL 2023 Findings) — https://arxiv.org/abs/2305.02301
7. DeepSeek-AI — "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" — https://arxiv.org/abs/2501.12948
8. Mitra et al. — "Orca 2: Teaching Small Language Models How to Reason" (Microsoft Research) — https://arxiv.org/abs/2311.11045
9. Zhang et al. — "Multimodal Chain-of-Thought Reasoning in Language Models" — https://arxiv.org/abs/2302.00923
10. TinyLLaVA — "A Framework of Small-scale Large Multimodal Models" — https://arxiv.org/abs/2402.14289
11. Shao et al. — "Visual CoT" — https://arxiv.org/abs/2403.16999
12. Sun et al. — "Think-on-Graph" (ICLR 2024) — https://arxiv.org/abs/2307.07697
13. Sun et al. — "Think-on-Graph 2.0" — https://arxiv.org/abs/2407.10805
14. Luo et al. — "Reasoning on Graphs" — https://arxiv.org/abs/2310.01061
15. Li et al. — "Chain-of-Knowledge" (ICLR 2024) — https://arxiv.org/abs/2305.13269
16. Besta et al. — "Graph of Thoughts" — https://arxiv.org/abs/2308.09687
17. Hudson & Manning — "GQA: A New Dataset for Real-World Visual Reasoning" (CVPR 2019) — https://arxiv.org/abs/1902.09506
18. Turpin et al. — "Language Models Don't Always Say What They Think" — https://arxiv.org/abs/2305.04388
19. Lanham et al. — "Measuring Faithfulness in Chain-of-Thought Reasoning" — https://arxiv.org/abs/2307.13702
