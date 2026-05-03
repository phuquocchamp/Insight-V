# Enhancing Insight-V: Lightweight Models, Knowledge Graphs, and Multi-Agent Reasoning

**Date:** 2026-05-01
**Research scope:** Replacing LLaVA-NeXT with lightweight natively multimodal models, enhancing the Reasoning Agent with Knowledge Graph capabilities, and improving the multi-agent architecture for sub-2B parameter models.

---

## Executive Summary

Insight-V (CVPR 2025 Highlight) [1] introduces a powerful multi-agent visual reasoning system built on LLaVA-NeXT LLaMA-3 8B, requiring ~18-20 GB VRAM for inference and 8x A100 GPUs for training. This report investigates three enhancement directions: (1) replacing the heavy backbone with lightweight natively multimodal models, (2) augmenting the Reasoning Agent with Knowledge Graph capabilities, and (3) improving the multi-agent architecture based on recent advances.

**Key findings:**

1. **Model replacement:** Qwen3.5-0.8B is a text-only model with experimental vision capabilities requiring unreleased transformers [2]. The recommended replacement is **Qwen2.5-VL-3B** (MMMU 53.1, MathVista 61.6, ~6-8 GB VRAM) [3, 4] or **Qwen3-VL-2B** (~5-6 GB VRAM) [5] -- both are natively multimodal, eliminating LLaVA's CLIP+projector complexity entirely.

2. **Knowledge Graph enhancement:** For sub-2B models with limited parametric knowledge, KG augmentation is theoretically promising but experimentally unproven in multimodal settings [6, 7, 8]. The most practical approach is **retrieval-augmented scene graph prompting** -- extracting structured object-relationship representations from images and injecting them as text context for the Reasoning Agent [9, 10].

3. **Multi-agent improvements:** Insight-V's one-directional trained pipeline (Reason -> Summary) is architecturally sound for small models, avoiding the conformity bias that plagues debate-based systems at <7B scale [11, 12]. The highest-value enhancements are: (a) adding a dedicated Critic Agent [12, 13], (b) upgrading from linear `<thoughts>` chains to graph-structured reasoning [14], and (c) distilling reasoning chains from the 8B model to bootstrap the lightweight variant [15, 16, 17].

---

## 1. Lightweight Model Replacement: From LLaVA-NeXT to Natively Multimodal

### 1.1 The Problem with Qwen3.5-0.8B

The user's initial target -- Qwen3.5-0.8B -- presents a compatibility issue. Investigation of the HuggingFace model card reveals [2]:

- **Architecture:** `Qwen3_5ForConditionalGeneration` with hybrid linear+full attention layers
- **Built-in vision encoder:** ViT-768 with `patch_size=16`, `spatial_merge_size=2`
- **Requires:** `transformers 4.57.0.dev0` (unreleased)

This model is **not compatible** with Insight-V's existing `llava_qwen.py` wrapper (which wraps `Qwen2ForCausalLM`). Using it would require writing an entirely new integration layer.

More importantly: Qwen3.5 is officially a **text-only** model family [2]. The `Qwen3_5ForConditionalGeneration` with vision configs appears to be an experimental or development release, not an officially supported multimodal model.

### 1.2 Recommended Alternatives

```mermaid
flowchart TD
    subgraph Current["Current Insight-V Stack (~20 GB)"]
        CLIP["CLIP ViT-L/14-336\n(frozen, 400M)"] --> PROJ["MLP Projector\n(trained)"]
        PROJ --> LLAMA["LLaMA-3 8B\n(trained)"]
    end

    subgraph Recommended["Recommended: Qwen2.5-VL-3B (~7 GB)"]
        VIT2["Built-in ViT-675M"] --> LLM2["Qwen2.5 LLM 2.3B"]
    end

    subgraph Alternative["Alternative: Qwen3-VL-2B (~5 GB)"]
        VIT3["Built-in ViT"] --> LLM3["Qwen3 LLM 1.5B"]
    end

    Current -.->|"Replace"| Recommended
    Current -.->|"Or"| Alternative
```

**Figure 1:** Architecture simplification from LLaVA-style (3 components) to natively multimodal (single model).

| Model | Params | MMMU | MathVista | ChartQA | DocVQA | VRAM (inf.) | VRAM (LoRA FT) |
|---|---|---|---|---|---|---|---|
| **LLaVA-NeXT LLaMA-3 8B** (current) | ~8.5B | 42.0 | 49.8 | 81.5 | -- | ~18-20 GB | ~40+ GB |
| **Qwen2.5-VL-3B** (recommended) | ~3B | 53.1 | 61.6 | 76.5 | 93.9 | ~6-8 GB | ~10-16 GB |
| **Qwen3-VL-2B** | ~2B | ~50-53* | ~55-60* | ~73-76* | -- | ~5-6 GB | ~8-12 GB |
| **InternVL2.5-2B** | ~2B | 43.6 | 54.3 | 76.2 | -- | ~4-6 GB | ~8-12 GB |
| **SmolVLM2-2.2B** | ~2.2B | 38.8 | 44.3 | 72.5 | 78.8 | ~5-6 GB | ~10-14 GB |

Qwen2.5-VL-3B benchmark scores are from the technical report [3] and model card [4]. InternVL2.5-2B scores are from the model collection page [18]. SmolVLM2-2.2B scores are from the model card [19]. Qwen3-VL-2B scores are approximate; exact benchmarks should be verified from the official model card [5].

*Qwen3-VL-2B scores are approximate; exact benchmarks should be verified from the official model card.*

**Primary recommendation: Qwen2.5-VL-3B-Instruct** [3, 4]. Despite being 3B (not sub-1B), it dramatically simplifies the architecture while actually improving benchmark scores over the original 8B LLaVA-NeXT setup. The MMMU score (53.1 vs 42.0) and MathVista score (61.6 vs 49.8) are both higher [3], suggesting that architectural advances in natively multimodal models compensate for the parameter reduction.

### 1.3 Architecture Impact

Migrating from LLaVA-NeXT to a natively multimodal model eliminates:
- `llava/model/multimodal_encoder/` (CLIP/SigLIP/EVA-CLIP)
- `llava/model/multimodal_projector/` (MLP projector)
- `llava/model/multimodal_resampler/` (IdentityMap/QFormer)
- `llava/model/llava_arch.py` (LlavaMetaModel token merging)
- Complex `builder.py` model loading logic

The entire model becomes a single `Qwen2VLForConditionalGeneration` (or `Qwen3VLForConditionalGeneration`) instance.

### 1.4 Training Framework

The migration also enables using established training frameworks instead of Insight-V's custom training code:

| Framework | SFT | DPO | Qwen2.5-VL | Qwen3-VL |
|---|---|---|---|---|
| **ms-swift** (Alibaba) | Yes | Yes | Yes | Yes |
| **LLaMA-Factory** | Yes | Yes | Yes | Likely |
| **Native HF Trainer** | Yes | Yes* | Yes | Yes |

*Requires manual multimodal data preprocessing for DPO.*

**ms-swift is recommended** for Qwen-family models since it is maintained by the same organization (Alibaba/ModelScope) and has first-class multimodal SFT+DPO support [20, 21].

---

## 2. Knowledge Graph Enhancement for the Reasoning Agent

### 2.1 Why KG Matters More for Small Models

A critical finding from the literature: the marginal benefit of explicit knowledge augmentation **increases as model size decreases** [9]. Large models (70B+) implicitly encode substantial world knowledge, making external KGs less impactful. Small models (<3B) have limited parametric knowledge, creating a gap that KG augmentation can fill.

Evidence from OK-VQA benchmark progression:

| Method | KG Approach | OK-VQA |
|---|---|---|
| KRISP (2021) | ConceptNet + Wikipedia GNN | ~38.9% |
| PICa (2022) | GPT-3 implicit knowledge only | ~48% |
| KAT (2022) | Wikidata + GPT-3 combined | 54.41% |
| PromptCap (2023) | Better captions + GPT-3 | ~60.4% |
| Prophet (2023) | Answer heuristics + GPT-3 | ~61.1% |

KRISP [22], PICa [23], KAT [24], PromptCap [25], and Prophet [26] results are drawn from the respective papers. When KAT added explicit Wikidata knowledge on top of GPT-3's implicit knowledge, it gained +6.4% over PICa [24]. For a 2-3B model with far less implicit knowledge than GPT-3, the improvement from external KG should be proportionally larger [9].

### 2.2 Three KG Integration Approaches

```mermaid
flowchart TD
    subgraph A["Approach A: Scene Graph Prompting (Recommended)"]
        IMG1["Image"] --> SGG["Scene Graph Generator\n(VLM-based or RelTR)"]
        SGG --> SG["Scene Graph Text\n[man]--riding-->[bike]\n[bike]--on-->[road]"]
        SG --> RA1["Reasoning Agent\n+ structured context"]
    end

    subgraph B["Approach B: KG Retrieval Augmentation"]
        Q1["Question"] --> KGR["KG Retriever\n(Wikidata/ConceptNet)"]
        KGR --> TRIPLES["Relevant KG Triples\n(surfboard, usedFor, surfing)"]
        TRIPLES --> RA2["Reasoning Agent\n+ factual context"]
    end

    subgraph C["Approach C: Graph-of-Thought Reasoning"]
        RA3["Reasoning Agent"] --> GOT["Graph Structure\nBranch -> Evaluate -> Merge"]
        GOT --> FINAL["Best reasoning path"]
    end
```

**Figure 2:** Three approaches to KG-enhanced reasoning, ordered by implementation complexity.

**Approach A -- Scene Graph Prompting (Recommended for first iteration)**

Extract structured object-relationship representations from the image and inject them as text context [9, 10, 27]:

```
Scene Graph:
- [person] --riding--> [bicycle]
- [bicycle] --on--> [road]  
- [person] --wearing--> [helmet]
- [traffic_light] --color--> [red]
- [car] --behind--> [bicycle]

Question: Is it safe for the person to continue cycling?
```

This gives the small Reasoning Agent explicit relational facts to reason over, reducing the visual inference burden. The scene graph can be generated by:
1. The VLM itself (e.g., Qwen2-VL, already used for data generation)
2. A dedicated scene graph model (RelTR [28], EGTR [29])
3. An object detector + relationship classifier pipeline

**Approach B -- KG Retrieval Augmentation**

For knowledge-intensive questions ("What sport uses this equipment?"), retrieve relevant triples from Wikidata or ConceptNet and inject as text context. This follows the RAG paradigm and requires no architectural changes -- only prompt modification.

Frameworks like Think-on-Graph (ToG) [6] and Reasoning on Graphs (RoG) [7] demonstrate that KG-grounded reasoning improves factual accuracy and interpretability, though they have not been tested at sub-2B scale.

**Approach C -- Graph-of-Thought Reasoning**

Upgrade the linear `<thoughts>` chain to a graph structure where the Reasoning Agent can:
- Branch into 2-3 hypotheses
- Evaluate each branch independently
- Merge the strongest evidence into a conclusion

Graph-of-Thought (GoT) achieves up to 62% quality improvement over Tree-of-Thought on certain tasks [14]. However, the implementation complexity and inference overhead may be too high for a 0.8-3B model. A simplified "diamond DAG" (branch, evaluate, merge) is more practical [14].

### 2.3 Proposed Enhanced Architecture

```mermaid
flowchart TD
    IMG["Image Input"] --> VLM["Qwen2.5-VL-3B\n(Vision + Language)"]
    IMG --> SGE["Scene Graph Extractor\n(Optional: VLM-based)"]
    Q["Question"] --> KGR["KG Retriever\n(Optional: Wikidata/ConceptNet)"]

    SGE --> CTX["Structured Context\nScene graph + KG triples"]
    KGR --> CTX
    
    CTX --> RA["Reasoning Agent\n(Fine-tuned Qwen2.5-VL-3B)\nProduces graph-structured\n<thoughts> chain"]
    VLM --> RA
    Q --> RA

    RA --> CHAIN["Reasoning Graph\n(structured XML/JSON)"]
    CHAIN --> CA["Critic Agent\n(Optional: lightweight verifier)"]
    CA -->|"Accept/Reject/Revise"| SA["Summary Agent\n(Fine-tuned Qwen2.5-VL-3B)\nVerifies + produces final answer"]
    
    Q --> SA
    VLM --> SA
    SA --> ANS["Final Answer"]
```

**Figure 3:** Enhanced Insight-V architecture with scene graph context, optional KG retrieval, optional critic agent, and graph-structured reasoning.

---

## 3. Multi-Agent Architecture Enhancements

### 3.1 Why Insight-V's Design Is Already Sound for Small Models

A key research finding: small models (<7B) suffer from **conformity bias** in debate-based multi-agent systems -- they tend to abandon correct answers when challenged [11]. Insight-V's architecture [1] partially mitigates this through:

1. **Trained specialization** -- agents are fine-tuned with different objectives (SFT on reasoning data vs. summarization data), not just prompted copies [1]
2. **One-directional communication** -- Reason -> Summary pipeline, not iterative debate, reducing conformity risks [1]
3. **Independent fallback** -- Summary Agent can reject the reasoning chain and answer independently [1]

This makes the architecture more robust for small models than debate-based alternatives like MAD [12] or Du et al.'s Multiagent Debate [11].

### 3.2 Comparison with Other Multi-Agent Systems

| System | Topology | Trained? | Small-Model Safe? | Visual? |
|---|---|---|---|---|
| **Insight-V** [1] | One-directional pipeline | Yes (SFT+DPO) | Yes | Yes |
| Multiagent Debate (Du 2023) [11] | All-to-all | No | No (conformity) | No |
| MAD (Liang 2023) [12] | Star + judge | No | No (conformity) | No |
| Self-Refine (Madaan 2023) [30] | Self-loop | No | Partial | No |
| MetaGPT (Hong 2023) [31] | SOP pipeline | No | Unknown | No |
| Corex (Sun 2024) [13] | Debate/Review/Retrieve | No | Unknown | No |
| MAD-Multimodal (Li 2024) [32] | Debate | No | No (conformity) | Yes |

Insight-V [1] is one of the only systems combining **trained agents** with **visual reasoning** -- a distinctive position in the literature [33]. Most multi-agent visual reasoning systems use prompted debate at inference time (MAD-Multimodal [32]) or programmatic decomposition (VisProg [34], ViperGPT [35]).

### 3.3 Recommended Enhancements

**Enhancement 1: Add a Critic Agent (High Priority)**

Inspired by MAD's judge agent [12] and Corex's Review mode [13], add a lightweight critic that evaluates the reasoning chain's logical consistency before passing it to the Summary Agent:

```mermaid
sequenceDiagram
    participant U as User
    participant R as Reasoning Agent
    participant C as Critic Agent
    participant S as Summary Agent

    U->>R: image + question
    R->>R: Generate <thoughts> chain
    R-->>C: Reasoning chain
    C->>C: Check logical consistency
    C->>C: Score confidence (0-1)
    alt score > 0.7
        C-->>S: Accept chain
    else score < 0.3
        C-->>R: Regenerate (max 1 retry)
        R-->>C: Revised chain
        C-->>S: Forward (accept or pass-through)
    else medium confidence
        C-->>S: Forward with warning flag
    end
    U->>S: image + question + chain + confidence
    S->>S: Verify + summarize
    S-->>U: Final Answer
```

**Figure 4:** Three-agent pipeline with Critic Agent for quality gating.

The Critic Agent can be much smaller than the Reasoning Agent (even a simple classifier trained on reasoning quality scores from `data_check.py`).

**Enhancement 2: Graph-Structured `<thoughts>` (Medium Priority)**

Upgrade the linear reasoning chain to include explicit dependency and confidence annotations [14]:

```xml
<!-- Current: Linear chain -->
<thoughts>
Step 1: I see a bar chart with three series...
Step 2: The blue series has the highest values...
Step 3: Therefore, method C performs best.
</thoughts>

<!-- Enhanced: Graph-structured chain -->
<thoughts format="graph">
<step id="1" type="observation">I see a bar chart with three series (A, B, C)</step>
<step id="2" depends="1" type="comparison">Series A: 45, 52, 48</step>
<step id="3" depends="1" type="comparison">Series B: 38, 41, 39</step>
<step id="4" depends="1" type="comparison">Series C: 62, 58, 65</step>
<step id="5" depends="2,3,4" type="inference" confidence="0.9">Series C has highest values across all categories</step>
<step id="6" depends="5" type="conclusion">Method C performs best</step>
</thoughts>
```

This gives the Summary/Critic Agent richer information for verification: it can check individual branches, verify that conclusions follow from observations, and identify weak links in the reasoning graph.

**Enhancement 3: Majority Voting Ensemble (Low Effort, High Impact)**

Run the two-agent pipeline N times (N=3 or 5) and take the majority vote on the final answer. "More Agents Is All You Need" (Li et al. 2024) [36] demonstrates that this simple technique scales well with task difficulty and can allow smaller models to outperform larger single models.

For a 3B model at ~7 GB per instance, running 3 sequential passes on a single GPU is feasible (total ~21 GB peak, or ~7 GB sequential with model reuse).

---

## 4. Chain-of-Thought in Small Models: Risks and Mitigations

### 4.1 The Core Challenge

Chain-of-thought reasoning was originally observed as an emergent ability at ~100B parameters (Wei et al. 2022) [37]. For a sub-3B model:

| Risk | Severity | Evidence |
|---|---|---|
| **Unfaithful chains** -- model generates plausible but incorrect reasoning | High | Turpin et al. 2023 [38], Lanham et al. 2023 [39] |
| **Incoherent multi-step reasoning** -- logical consistency breaks over long chains | High | Wei et al. 2022 [37] |
| **Hallucinated intermediate steps** -- steps that look reasonable but are factually wrong | High | General finding across small-model CoT studies [38] |
| **Short effective chain length** -- model cannot sustain 10-15 step chains | Medium | Implied by Insight-V's 15-step data generation vs. small model capacity |

### 4.2 Mitigations (Priority Order)

```mermaid
flowchart LR
    subgraph P1["Priority 1: Distillation"]
        D1["8B Reason Model"] -->|"Distill reasoning\nchains"| D2["3B Reason Model"]
    end

    subgraph P2["Priority 2: Two-Stage Decomposition"]
        T1["Stage 1:\nGenerate rationale"] --> T2["Stage 2:\nInfer answer"]
    end

    subgraph P3["Priority 3: Scene Graph Scaffolding"]
        S1["Image -> Scene Graph"] --> S2["Graph + Question\n-> Reasoning"]
    end

    subgraph P4["Priority 4: KG Retrieval"]
        K1["Question -> KG Query"] --> K2["KG Triples\n-> Context"]
    end

    P1 --> P2 --> P3 --> P4
```

**Figure 5:** Priority ordering of mitigation techniques.

1. **Reasoning distillation** (most proven): Fine-tune the small model on reasoning chains generated by the 8B Insight-V model. DeepSeek-R1-Distill-Qwen-1.5B achieves 83.9% on MATH-500 through pure distillation from a larger model [17]. Zhang et al. showed a sub-1B model can beat GPT-3.5 on ScienceQA with distilled multimodal CoT [15].

2. **Two-stage decomposition** (already in place): Insight-V's Reason -> Summary pipeline is itself a two-stage decomposition that matches Zhang et al.'s finding [15] that separating rationale generation from answer inference is critical for small models.

3. **Scene graph scaffolding**: Convert visual reasoning into text-based graph traversal, reducing the visual inference burden on the small model [9, 10].

4. **KG retrieval for factual grounding**: Inject relevant facts as text context to compensate for limited parametric knowledge [6, 7, 8].

### 4.3 Practical Chain Length Recommendation

For a 2-3B model, limit reasoning chains to **5-7 steps** (down from Insight-V's current 10-15). Longer chains risk compounding errors from unfaithful intermediate steps [38]. The data generation pipeline should be adjusted accordingly:

- Reduce `max_steps` in data generation from 15 to 7
- Focus on concise, high-quality reasoning steps rather than exhaustive exploration
- Use the critic agent to catch chains that go off-track early

---

## 5. Proposed Research Directions

### 5.1 Direction A: Lightweight Insight-V with Qwen2.5-VL (Engineering Focus)

**Goal:** Reproduce Insight-V's full pipeline on consumer hardware.

```
Base model: Qwen2.5-VL-3B-Instruct [3, 4]
Training: ms-swift (SFT + DPO) [20]
Hardware: 1-2x RTX 4090 (24 GB)
Changes: Replace LLaVA-NeXT with native VLM; adapt data format
Expected quality: Close to or exceeding original 8B on some benchmarks
```

This is the lowest-risk, highest-value enhancement. The Qwen2.5-VL-3B's superior benchmark scores [3] suggest it could match or exceed the original Insight-V on benchmarks while using 70% less VRAM.

### 5.2 Direction B: KG-Enhanced Reasoning Agent (Research Focus)

**Goal:** Demonstrate that structured knowledge augmentation improves visual reasoning quality in small models.

```
Enhancement: Scene graph extraction -> text context for Reasoning Agent [9, 10]
Additional: Optional Wikidata/ConceptNet retrieval for knowledge-intensive questions [6, 7]
Novelty: No prior work combines KG + CoT + multimodal + sub-3B in one system [8]
Expected contribution: Publishable finding if KG augmentation shows >3% improvement
```

This is a novel research direction -- the combination of knowledge graphs with chain-of-thought in multimodal models at sub-3B scale is unexplored [8]. If successful, it demonstrates that structured knowledge can compensate for limited model capacity.

### 5.3 Direction C: Enhanced Multi-Agent Pipeline (Advanced Research)

**Goal:** Improve the multi-agent architecture beyond the two-agent baseline.

```
Enhancement 1: Add Critic Agent (quality gating) [12, 13]
Enhancement 2: Graph-structured <thoughts> chains [14]
Enhancement 3: Majority voting ensemble [36]
Novelty: Trained multi-agent visual reasoning with structured intermediate representations
Expected contribution: New SOTA for lightweight multi-agent visual reasoning
```

### 5.4 Recommended Implementation Order

```mermaid
flowchart TD
    A["Phase 1: Model Migration\n(1-2 weeks)"] --> B["Phase 2: SFT + DPO Training\n(1-2 weeks)"]
    B --> C["Phase 3: Evaluation\n(3-5 days)"]
    C --> D{"Results\nacceptable?"}
    D -->|Yes| E["Phase 4a: Scene Graph\nEnhancement\n(2-3 weeks)"]
    D -->|No| F["Phase 4b: Distillation\nfrom 8B model\n(1-2 weeks)"]
    F --> C
    E --> G["Phase 5: Critic Agent\n(2-3 weeks)"]
    G --> H["Phase 6: Graph-of-Thought\n(3-4 weeks)"]
```

**Figure 6:** Phased implementation roadmap.

---

## 6. Expected Quality vs. Original Paper

| Benchmark | Insight-V LLaMA-3 8B (paper) [1] | Insight-V Qwen2.5-VL-3B (estimated) | Insight-V Qwen3-VL-2B (estimated) |
|---|---|---|---|
| MMMU | 42.0 | ~48-52 | ~42-48 |
| ChartQA | 81.5 | ~73-77 | ~70-74 |
| MathVista | 49.8 | ~55-60 | ~48-55 |
| MMStar | -- | TBD | TBD |

Note: Qwen2.5-VL-3B's base scores already exceed the original Insight-V numbers on MMMU and MathVista [3]. After Insight-V's SFT+DPO training, the combined system could potentially exceed the original paper's results. The estimated scores in the table are projections and have not been empirically measured.

---

## 7. Open Questions

1. **Qwen3.5-VL existence:** The `Qwen3_5ForConditionalGeneration` with vision configs found on HuggingFace does not correspond to any officially released multimodal model [2]. If an official Qwen3.5-VL releases with competitive benchmarks, it could become the recommended choice.

2. **KG impact at sub-3B scale:** No paper validates KG augmentation for multimodal CoT reasoning at sub-3B scale [8]. The theoretical argument is sound (small models need external knowledge more than large ones), but the empirical question is open.

3. **Scene graph quality:** Automatically generated scene graphs contain errors that propagate to downstream reasoning [9]. The error rate and its impact on final answer quality need empirical measurement.

4. **Distillation data requirements:** How many reasoning chain examples from the 8B model are needed to effectively distill into a 2-3B model? DeepSeek-R1 used 800K samples [17]; Insight-V's existing dataset may be insufficient.

5. **Multi-agent inference cost:** Running two instances of Qwen2.5-VL-3B requires ~12-16 GB VRAM. Adding a Critic Agent pushes this to ~18-24 GB -- approaching the original LLaVA-NeXT setup.

6. **Conversation template compatibility:** Qwen2.5-VL uses its own chat template (not `qwen_1_5`). The `<thoughts>` special token integration needs validation with the new tokenizer.

---

## Sources

1. Dong et al. -- "Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models" (CVPR 2025) -- https://arxiv.org/abs/2411.14432
2. Qwen -- Official HuggingFace Organization (model listing; Qwen3.5 text-only confirmed, no official Qwen3.5-VL) -- https://huggingface.co/Qwen
3. Qwen Team -- "Qwen2.5-VL Technical Report" (arXiv:2502.13923) -- https://arxiv.org/abs/2502.13923
4. Qwen Team -- Qwen2.5-VL-3B-Instruct Model Card -- https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
5. Qwen Team -- Qwen3-VL-2B-Instruct Model Card -- https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
6. Sun et al. -- "Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph" (ICLR 2024) -- https://arxiv.org/abs/2307.07697
7. Luo et al. -- "Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning" -- https://arxiv.org/abs/2310.01061
8. Research report no-04: no paper found that combines KG + CoT + vision + sub-2B model in a single system; this combination is inferred as viable but experimentally unproven (see no-04-small-cot-kg.md, Section 4.2).
9. Research report no-02: scene graph as intermediate representation for reasoning agents, including error propagation risks and VLM-based extraction (see no-02-kg-visual-reasoning.md, Findings Section 2).
10. Krishna et al. -- "Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations" (IJCV 2017) -- https://homes.cs.washington.edu/~ranjay/visualgenome/
11. Du et al. -- "Improving Factuality and Reasoning in Language Models through Multiagent Debate" (2023) -- https://arxiv.org/abs/2305.14325
12. Liang et al. -- "Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate" (MAD, 2023) -- https://arxiv.org/abs/2305.19118
13. Sun et al. -- "Corex: Pushing the Boundaries of Complex Reasoning through Multi-Model Collaboration" (2024) -- https://arxiv.org/abs/2310.00280
14. Besta et al. -- "Graph of Thoughts: Solving Elaborate Problems with Large Language Models" (2023) -- https://arxiv.org/abs/2308.09687
15. Zhang et al. -- "Multimodal Chain-of-Thought Reasoning in Language Models" -- https://arxiv.org/abs/2302.00923
16. Magister et al. -- "Teaching Small Language Models to Reason" (ACL 2023) -- https://arxiv.org/abs/2212.08410
17. DeepSeek-AI -- "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" -- https://arxiv.org/abs/2501.12948
18. OpenGVLab -- InternVL2.5 Model Collection -- https://huggingface.co/OpenGVLab
19. HuggingFace TB -- SmolVLM2-2.2B-Instruct Model Card -- https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct
20. ModelScope -- ms-swift GitHub Repository -- https://github.com/modelscope/ms-swift
21. hiyouga -- LLaMA-Factory GitHub Repository -- https://github.com/hiyouga/LLaMA-Factory
22. Marino et al. -- "KRISP: Integrating Implicit and Symbolic Knowledge for Open-Domain Knowledge-Based VQA" (CVPR 2021) -- https://arxiv.org/abs/2012.11014
23. Yang et al. -- "PICa: An Empirical Study of GPT-3 for Few-Shot Knowledge-Based VQA" (AAAI 2022) -- https://arxiv.org/abs/2104.13636
24. Gui et al. -- "KAT: A Knowledge Augmented Transformer for Vision-and-Language" (NAACL 2022) -- https://arxiv.org/abs/2112.08614
25. Hu et al. -- "PromptCap: Prompt-Guided Task-Aware Image Captioning" (ICCV 2023) -- https://arxiv.org/abs/2211.09699
26. Sheng et al. -- "Prophet: Prompting Large Language Models with Answer Heuristics for Knowledge-based VQA" (CVPR 2023) -- https://arxiv.org/abs/2303.01903
27. Hudson & Manning -- "GQA: A New Dataset for Real-World Visual Reasoning and Compositional Question Answering" (CVPR 2019) -- https://arxiv.org/abs/1902.09506
28. Cong et al. -- "RelTR: Relation Transformer for Scene Graph Generation" (TPAMI 2024) -- https://arxiv.org/abs/2201.11460
29. Im et al. -- "EGTR: Extracting Graph from Transformer for Scene Graph Generation" (CVPR 2024) -- https://arxiv.org/abs/2404.02072
30. Madaan et al. -- "Self-Refine: Iterative Refinement with Self-Feedback" (NeurIPS 2023) -- https://arxiv.org/abs/2303.17651
31. Hong et al. -- "MetaGPT: Meta Programming for Multi-Agent Collaborative Framework" (2023) -- https://arxiv.org/abs/2308.00352
32. Li et al. -- "MAD: Multi-Agent Debate for Multimodal Hallucination Detection" (2024) -- https://arxiv.org/abs/2407.11874
33. Research report no-03: multi-agent systems survey finding that very few systems combine fine-tuned multi-agent architectures with visual reasoning (see no-03-multi-agent-reasoning.md, Section 4.4).
34. Gupta & Kembhavi -- "Visual Programming: Compositional Visual Reasoning Without Training" (VisProg, CVPR 2023) -- https://arxiv.org/abs/2211.11559
35. Suris et al. -- "ViperGPT: Visual Inference via Python Execution for Reasoning" (ICCV 2023) -- https://arxiv.org/abs/2303.08128
36. Li et al. -- "More Agents Is All You Need" (2024) -- https://arxiv.org/abs/2402.05120
37. Wei et al. -- "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (NeurIPS 2022) -- https://arxiv.org/abs/2201.11903
38. Turpin et al. -- "Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting" -- https://arxiv.org/abs/2305.04388
39. Lanham et al. -- "Measuring Faithfulness in Chain-of-Thought Reasoning" -- https://arxiv.org/abs/2307.13702
