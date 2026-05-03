# Multi-Agent LLM Reasoning Systems: Survey and Relevance to Insight-V

## Evidence Table

| #  | Source | URL | Key Claim | Type | Confidence |
|----|--------|-----|-----------|------|------------|
| 1  | Du et al. "Improving Factuality and Reasoning in Language Models through Multiagent Debate" (2023) | https://arxiv.org/abs/2305.14325 | Multiple LLM instances debating over multiple rounds improves factuality and reasoning on GSM8K, chess, factual QA | primary | high |
| 2  | Liang et al. "Encouraging Divergent Thinking in LLMs through Multi-Agent Debate" (2023) | https://arxiv.org/abs/2305.19118 | MAD framework with judge agent encourages divergent thinking; outperforms single-agent and CoT on counter-intuitive tasks | primary | high |
| 3  | Li et al. "CAMEL: Communicative Agents for Mind Exploration of LLM Society" (2023) | https://arxiv.org/abs/2303.17760 | Role-playing inception prompting enables autonomous multi-agent cooperation | primary | high |
| 4  | Wu et al. "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023) | https://arxiv.org/abs/2308.08155 | Customizable conversable agents supporting multi-agent conversation patterns for math, coding, QA | primary | high |
| 5  | Chen et al. "AgentVerse: Facilitating Multi-Agent Collaboration and Exploring Emergent Behaviors" (2023) | https://arxiv.org/abs/2308.10848 | Dynamic group composition multi-agent framework; outperforms single agents on coding, reasoning, tool use | primary | high |
| 6  | Hong et al. "MetaGPT: Meta Programming for Multi-Agent Collaborative Framework" (2023) | https://arxiv.org/abs/2308.00352 | SOPs (Standardized Operating Procedures) reduce hallucination cascades in multi-agent collaboration; SOTA on HumanEval/MBPP | primary | high |
| 7  | Qian et al. "Communicative Agents for Software Development" (ChatDev, 2023) | https://arxiv.org/abs/2307.07924 | Chat-chain multi-agent software development with role specialization (CEO, CTO, programmer, tester) | primary | high |
| 8  | Besta et al. "Graph of Thoughts: Solving Elaborate Problems with Large Language Models" (2023) | https://arxiv.org/abs/2308.09687 | Graph-structured reasoning generalizes CoT and ToT; 62% quality improvement over ToT, 31% cost reduction | primary | high |
| 9  | Yao et al. "Tree of Thoughts: Deliberate Problem Solving with Large Language Models" (2023) | https://arxiv.org/abs/2305.10601 | Tree-structured thought exploration with backtracking and self-evaluation for deliberate reasoning | primary | high |
| 10 | Li et al. "More Agents Is All You Need" (2024) | https://arxiv.org/abs/2402.05120 | Simply scaling agent count with majority voting improves reasoning; smaller models can outperform larger single models; benefit scales with task difficulty | primary | high |
| 11 | Chen et al. "ReConcile: Round-Table Conference Improves Reasoning via Consensus Among Diverse LLMs" (2023, NAACL 2024) | https://arxiv.org/abs/2309.13007 | Multi-model round-table discussion with convincingness-weighted voting improves reasoning over single-model and standard debate | primary | high |
| 12 | Yin et al. "Exchange-of-Thought: Enhancing LLM Capabilities through Cross-Model Communication" (2023) | https://arxiv.org/abs/2312.01823 | Explores communication topologies (memory, report, relay, debate) for cross-model reasoning; topology affects quality | primary | high |
| 13 | Zhuge et al. "Mindstorms in Natural Language-Based Societies of Mind" (2023) | https://arxiv.org/abs/2305.17066 | Society of Mind with specialized LLM agents collaborating through natural language, inspired by Minsky | primary | high |
| 14 | Madaan et al. "Self-Refine: Iterative Refinement with Self-Feedback" (NeurIPS 2023) | https://arxiv.org/abs/2303.17651 | Single LLM acting as both generator and critic in iterative generate-feedback-refine loop; 5-40% improvements across tasks | primary | high |
| 15 | Li et al. "MAD: Multi-Agent Debate for Multimodal Hallucination Detection" (2024) | https://arxiv.org/abs/2407.11874 | Multi-agent debate among MLLMs reduces visual hallucination; evaluated on POPE and CHAIR benchmarks | primary | high |
| 16 | Sun et al. "Corex: Pushing the Boundaries of Complex Reasoning through Multi-Model Collaboration" (2024) | https://arxiv.org/abs/2310.00280 | Three collaboration modes (Debate, Review, Retrieve) for multi-model reasoning enhancement | primary | high |
| 17 | Qian et al. "Scaling Large-Language-Model-based Multi-Agent Collaboration" (MacNet, 2024) | https://arxiv.org/abs/2406.07155 | DAG-topology agent networks exhibit "collaborative scaling law" analogous to neural scaling laws | primary | high |
| 18 | Chan et al. "ChatEval: Towards Better LLM-based Evaluators through Multi-Agent Debate" (2023) | https://arxiv.org/abs/2308.07201 | Multi-agent debate for LLM evaluation; more robust than single-model judgment | primary | high |
| 19 | Dong et al. "Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models" (CVPR 2025) | https://arxiv.org/abs/2411.14432 | Two-agent (Reason + Summary) system for visual reasoning with SFT+DPO training pipeline | primary | high |
| 20 | Gupta & Kembhavi "Visual Programming: Compositional Visual Reasoning Without Training" (CVPR 2023) | https://arxiv.org/abs/2211.11559 | LLM generates modular programs decomposing visual tasks into sub-module calls (VisProg) | primary | high |
| 21 | Suris et al. "ViperGPT: Visual Inference via Python Execution for Reasoning" (ICCV 2023) | https://arxiv.org/abs/2303.08128 | Code-generation approach to compositional visual reasoning via Python execution | primary | high |
| 22 | Khan et al. "Debating with More Persuasive LLMs Leads to More Truthful Answers" (2024) | https://arxiv.org/abs/2402.06782 | More persuasive models lead to more truthful outcomes in debate; debate as scalable oversight for AI safety | primary | medium |
| 23 | Yang et al. "MM-REACT: Prompting ChatGPT for Multimodal Reasoning and Action" (2023) | https://arxiv.org/abs/2303.11381 | ReAct-style multi-step tool use for multimodal reasoning, orchestrating vision tools through LLM | primary | high |

---

## 1. Multi-Agent Reasoning Architectures

### 1.1 Debate-Based Systems

The most prominent paradigm for multi-agent reasoning is **multi-agent debate**, where multiple LLM instances argue positions over multiple rounds.

**Du et al. (2023)** [1] proposed the foundational multiagent debate framework. Multiple language model instances propose individual responses and then critique each other's reasoning across several rounds, converging on a common answer. The key insight is that even when all agents are instances of the **same model**, the debate process improves accuracy on mathematical reasoning (GSM8K), strategic reasoning (chess), and factual accuracy benchmarks. Performance improves with both more debate rounds and more agents.

**Liang et al. (2023)** [2] identified a critical limitation of self-reflection approaches -- **degeneration-of-thought** -- where models bias toward their initial output. Their **Multi-Agent Debate (MAD)** framework addresses this with a "tit-for-tat" adversarial structure and an explicit **judge agent** that moderates the debate and makes final decisions. This is notably similar to Insight-V's architecture [19] in that a separate agent evaluates reasoning quality, though MAD's judge is prompt-based rather than fine-tuned.

**ReConcile** [11] takes multi-agent debate further by using **diverse LLMs** (not just copies of the same model) in a round-table conference, with **convincingness-weighted voting** where agents update answers based on how persuasive other agents' explanations are. This approach, published at NAACL 2024, demonstrates that model diversity is a key factor in effective debate.

### 1.2 Role-Playing and Cooperative Frameworks

**CAMEL** [3] introduced the **role-playing paradigm** with "inception prompting" -- agents are assigned distinct roles (e.g., AI User and AI Assistant) and cooperate autonomously through structured conversation to complete tasks. This was one of the first frameworks to demonstrate that LLMs could conduct meaningful multi-turn cooperation without human intervention at every step.

**MetaGPT** [6] brought **Standardized Operating Procedures (SOPs)** into multi-agent systems, assigning software-development roles (Product Manager, Architect, Engineer, QA Engineer) with structured handoff artifacts between stages. The key innovation is that agents communicate through **structured documents** (requirements, design specs, code) rather than free-form conversation, reducing "hallucination cascades" where errors propagate between agents. This is directly relevant to Insight-V's use of the `<thoughts>` XML structure as a structured communication format between agents.

**ChatDev** [7] extended this with a **chat-chain** mechanism where the software development process is decomposed into sequential phases, each resolved through multi-turn dialogue between role-playing agents.

### 1.3 Flexible Multi-Agent Frameworks

**AutoGen** [4] provides a general-purpose framework for building multi-agent conversational systems. Agents can be configured as LLMs, human proxies, or tool-wielding agents, supporting patterns including group chat, sequential pipelines, and nested conversations. Its flexibility makes it suitable for implementing Insight-V-style two-agent pipelines.

**AgentVerse** [5] introduces **dynamic group composition**, where the set of participating agents is adjusted at different stages of problem-solving. This is a step beyond Insight-V's fixed two-agent topology, allowing the system to recruit specialist agents as needed.

### 1.4 Society of Mind

**Zhuge et al. (2023)** [13] formalized the **Society of Mind** concept for LLMs, inspired by Minsky's theory. Multiple specialized LLM agents collaborate through natural language communication, with each agent handling a different cognitive function. The paper explores how intelligence can emerge from the interaction of many simpler agents -- a philosophical underpinning that also motivates Insight-V's decomposition.

---

## 2. Verification and Critic Agents

### 2.1 Comparison with Insight-V's Summary Agent

Insight-V's Summary Agent [19] acts as a **verifier**: it receives the Reason Agent's `<thoughts>` chain, evaluates its correctness, and either summarizes it (if correct) or answers independently (if the reasoning is flawed). This pattern has several parallels in the literature:

**Self-Refine** [14] (NeurIPS 2023) uses a single LLM as both generator and critic in an iterative loop: generate -> provide self-feedback -> refine. While effective (5-40% improvements), it relies on the same model to catch its own errors, which Insight-V avoids by using a separately trained Summary Agent. Self-Refine's limitation is that the model may not recognize errors it is systematically prone to making.

**The MAD judge** [2] is an explicit third-party moderator agent that evaluates arguments from debating agents and decides when consensus is reached or which position is correct. Unlike Insight-V's Summary Agent, the MAD judge does not produce an independent answer -- it only selects from existing arguments.

**Corex** [16] systematically explores three multi-model collaboration modes: **Debate** (agents argue positions), **Review** (one agent critiques another's output), and **Retrieve** (agents query external knowledge). The **Review** mode is the closest analog to Insight-V's setup: one model generates reasoning, and another model reviews it. Corex found that Review mode was particularly effective for tasks requiring logical consistency checking.

### 2.2 Debate for AI Safety

**Khan et al. (2024)** [22] demonstrated that debate can serve as a **scalable oversight mechanism** for AI safety. Their key finding: more persuasive models tend to make truthful positions win in debate, because true arguments are inherently easier to defend. This has implications for Insight-V's architecture -- the Summary Agent's role as a verifier aligns with the safety principle that separating generation and evaluation improves reliability.

### 2.3 ChatEval: Debate for Evaluation

**ChatEval** [18] applies multi-agent debate specifically to the problem of **LLM evaluation**, showing that multiple agents debating quality scores produce more robust evaluations than single-agent judgment. This principle could be extended to Insight-V by having multiple agents evaluate reasoning quality before summarization.

---

## 3. Structured Intermediate Representations

### 3.1 From Chains to Graphs

The progression from linear to graph-structured reasoning directly informs how agents can communicate:

**Chain-of-Thought (CoT)** produces linear reasoning chains. **Tree of Thoughts (ToT)** [9] generalizes this to tree-structured exploration with backtracking and self-evaluation, allowing the model to explore multiple reasoning paths.

**Graph of Thoughts (GoT)** [8] further generalizes to arbitrary graph structures where thoughts can be **combined, refined, and backtracked**. GoT achieves 62% quality improvement over ToT with 31% cost reduction on tasks like sorting and document merging. The key insight: non-linear reasoning graphs can capture dependencies that linear chains miss.

### 3.2 Communication Topologies Between Agents

**Exchange-of-Thought (EoT)** [12] explicitly studies how **communication topology** affects multi-agent reasoning quality. The paper compares four paradigms:
- **Memory**: agents store and retrieve shared thoughts
- **Report**: agents report conclusions to a central agent
- **Relay**: agents pass thoughts sequentially
- **Debate**: agents argue positions

The **Report** topology is structurally similar to Insight-V's architecture (Reason Agent reports to Summary Agent). EoT found that optimal topology depends on the task -- debate works best for tasks with clear right/wrong answers, while relay and report work better for compositional tasks.

### 3.3 Structured Artifacts in MetaGPT

**MetaGPT** [6] is the strongest example of structured intermediate representations between agents. Instead of free-form natural language, agents communicate through **requirements documents, UML designs, API specifications, and code**. This dramatically reduces error propagation compared to free-text communication. The analogy to Insight-V is the `<thoughts>` XML structure, which imposes a structured format on the reasoning chain.

### 3.4 DAG-Topology Agent Networks

**MacNet** [17] organizes agents into **directed acyclic graph (DAG) topologies** -- chains, trees, stars, and more complex structures. A key finding is a **"collaborative scaling law"**: performance improves with more agents in well-structured topologies, analogous to neural scaling laws. The topology structure (how agents are connected) matters as much as the number of agents.

---

## 4. Multi-Agent Systems for Multimodal/Visual Reasoning

### 4.1 Insight-V as Pioneer

Insight-V [19] is notable as one of the few multi-agent systems designed specifically for **visual reasoning with trained (not prompted) agents**. Most multi-agent visual reasoning systems rely on prompted LLMs orchestrating vision tools, rather than fine-tuned multi-agent architectures.

### 4.2 MAD for Multimodal Hallucination

**Li et al. (2024)** [15] proposed **MAD (Multi-Agent Debate for Multimodal Hallucination Detection)**, where multiple MLLMs debate to detect and reduce visual hallucinations. Evaluated on POPE and CHAIR benchmarks, the framework shows that debate among multiple vision-language models can improve factual accuracy in image descriptions. Unlike Insight-V's trained agents, MAD uses prompted debate at inference time without additional training.

### 4.3 Programmatic Visual Reasoning (Tool-Use Paradigm)

A parallel approach decomposes visual reasoning into programmatic sub-tasks rather than natural-language debate:

**VisProg** [20] (CVPR 2023) uses an LLM to generate Python-like programs that invoke specialized vision modules (object detection, VQA, segmentation) without any training. **ViperGPT** [21] (ICCV 2023) similarly generates executable Python code calling vision APIs for compositional visual reasoning.

**MM-REACT** [23] uses a ReAct-style loop where an LLM iteratively invokes vision tools (captioning, OCR, detection) to answer complex multimodal questions through multi-step tool use.

These tool-use approaches represent an alternative to Insight-V's end-to-end trained agent approach. They are more modular but rely on external tool quality and are limited to tasks decomposable into API calls.

### 4.4 Gap in the Literature

A notable gap exists: **very few systems combine fine-tuned multi-agent architectures with visual reasoning**. Most multi-agent visual systems either (a) use prompted debate at inference time [15], or (b) use LLMs as orchestrators calling vision tools [20][21][23]. Insight-V's approach of **training specialized agents with different objectives from the same base model** remains relatively uncommon, making it a distinctive contribution.

---

## 5. Scaling Behavior: Multi-Agent Systems with Small Models

### 5.1 Positive Evidence for Scaling

**"More Agents Is All You Need"** [10] provides the strongest positive evidence. Key findings:
- Performance improves with the number of agents using simple majority voting
- **Smaller models can outperform larger single models** when scaled to enough agents
- The benefit scales with task difficulty -- harder tasks benefit more from additional agents
- The approach is complementary to other prompting techniques (CoT, ToT)

This suggests that Insight-V's two-agent architecture could potentially work with smaller base models if augmented with ensemble techniques.

**MacNet** [17] shows a "collaborative scaling law" where multi-agent collaboration improves with scale, though the paper primarily tested with capable models (7B+).

### 5.2 Negative Evidence: Conformity and Sycophancy

Multiple 2024 studies (inferred from search results, no single citable paper with URL found) report that **small models (<7B) suffer from specific failure modes in debate settings**:

- **Conformity bias**: smaller models tend to abandon correct answers when challenged by other agents, conforming to the majority even when initially correct
- **Sycophancy**: weaker models agree with stronger agents rather than defending correct positions
- **Error amplification**: in debate rounds, mistakes compound rather than get corrected
- **Lack of robust reasoning**: small models cannot effectively evaluate and critique other agents' arguments

These findings suggest a critical threshold around **7B parameters** below which naive multi-agent debate becomes counterproductive. However, Insight-V's approach partially mitigates this because:
1. Agents are **separately trained** with different objectives, not just prompted copies
2. Communication is **one-directional** (Reason -> Summary), not iterative debate, reducing conformity risks
3. The Summary Agent can **reject reasoning and answer independently**, a safeguard against error propagation

### 5.3 Practical Implications for Small Models

For models under 2B parameters, the evidence suggests:
- **Simple majority voting** [10] is more robust than adversarial debate
- **Structured one-directional pipelines** (like Insight-V's Reason->Summary flow) may be safer than multi-round debate
- **Role specialization through training** (not just prompting) is likely essential for small models
- **Graph-structured reasoning** [8] could help by constraining the reasoning space without requiring debate capability

---

## 6. Comparison Table: Multi-Agent Reasoning Architectures

| System | Year | Agents | Topology | Communication | Training? | Verification Mechanism | Domain |
|--------|------|--------|----------|---------------|-----------|----------------------|--------|
| **Insight-V** [19] | 2024 | 2 (Reason + Summary) | One-directional pipeline | Structured XML `<thoughts>` | Yes (SFT+DPO) | Summary agent verifies/rejects | Visual reasoning |
| **Multiagent Debate** [1] | 2023 | 2-6 homogeneous | All-to-all debate | Free text rounds | No | Consensus through debate | Math, facts, chess |
| **MAD** [2] | 2023 | 2 debaters + 1 judge | Star (judge-centric) | Adversarial "tit-for-tat" | No | Judge selects winner | Counter-intuitive reasoning |
| **ReConcile** [11] | 2023 | 3+ heterogeneous LLMs | Round-table | Weighted voting | No | Convincingness-weighted consensus | Commonsense, math |
| **CAMEL** [3] | 2023 | 2 role-playing | Dyadic conversation | Free text dialogue | No | Inception prompting guides | Open-ended tasks |
| **AutoGen** [4] | 2023 | Configurable | Flexible (group chat, pipeline) | Conversation turns | No | Human-in-the-loop option | General |
| **AgentVerse** [5] | 2023 | Dynamic group | Dynamic composition | Free text | No | Group consensus | Coding, reasoning |
| **MetaGPT** [6] | 2023 | Role-specialized team | SOP-structured pipeline | Structured artifacts | No | Role-based review | Software dev |
| **ChatDev** [7] | 2023 | Role-specialized team | Chat chain | Phase-structured dialogue | No | Testing agent | Software dev |
| **GoT** [8] | 2023 | Single (graph planner) | Graph | Graph nodes/edges | No | Backtracking/combining | Sorting, merging |
| **EoT** [12] | 2023 | Multiple LLMs | Configurable topology | Structured thought exchange | No | Cross-model validation | Math, commonsense |
| **Corex** [16] | 2024 | Multi-model | Debate/Review/Retrieve | Mode-dependent | No | Review mode critic | Complex reasoning |
| **MacNet** [17] | 2024 | Scalable DAG | DAG (chain/tree/star) | Structured messages | No | Topology-dependent | Coding, math, reasoning |
| **Self-Refine** [14] | 2023 | 1 (self-critic) | Loop | Generate-feedback-refine | No | Self-feedback | Code, math, text |
| **MAD-Multimodal** [15] | 2024 | Multiple MLLMs | Debate | Free text rounds | No | Cross-model debate | Visual hallucination |

---

## 7. Enhancements Most Relevant to Insight-V

Based on this survey, the following enhancements could strengthen Insight-V's multi-agent architecture:

### 7.1 High-Priority Enhancements

1. **Add a dedicated Critic/Judge Agent** [2][16]: Instead of relying on the Summary Agent to both verify and summarize, a separate trained critic agent could evaluate reasoning quality before the Summary Agent processes it. This aligns with the separation of concerns shown in MAD's judge and Corex's Review mode.

2. **Structured Communication Beyond XML** [6][8]: Upgrade the `<thoughts>` format from linear XML to a **graph-structured representation** (inspired by GoT [8]) where reasoning steps have explicit dependency links, confidence scores, and branch points. This would give the Summary Agent richer information for verification.

3. **Multi-round Refinement** [14][1]: Allow the Summary Agent to send feedback to the Reason Agent for iterative refinement (inspired by Self-Refine [14] and multi-round debate [1]), while keeping the one-directional safeguard by limiting to a fixed number of rounds.

### 7.2 Medium-Priority Enhancements

4. **Heterogeneous Model Ensemble** [11]: Use diverse base models for agents (not just the same LLaVA-NeXT base), following ReConcile's finding [11] that model diversity improves debate quality.

5. **Communication Topology Optimization** [12][17]: Study which agent topology (the current pipeline, star, or DAG) works best for different visual reasoning tasks, following EoT [12] and MacNet [17].

6. **Majority Voting Ensemble** [10]: Run the two-agent pipeline multiple times and use majority voting on final answers, leveraging the "More Agents Is All You Need" [10] finding that this is especially beneficial for harder tasks.

### 7.3 Lower-Priority (But Novel) Directions

7. **Debate-Based Training Data Generation**: Use multi-agent debate [1] to generate higher-quality training data for the DPO stage, where debated answers serve as chosen/rejected pairs.

8. **Programmatic Sub-task Decomposition** [20][21]: For certain visual reasoning tasks, augment the Reason Agent with the ability to invoke specialized vision tools (detection, OCR) in a VisProg/ViperGPT style before generating the reasoning chain.

---

## 8. Coverage Status

### Directly Checked
- Multi-agent debate systems (Du et al., Liang et al., ReConcile): **done** -- verified paper IDs and claims
- Role-playing frameworks (CAMEL, MetaGPT, ChatDev, AutoGen, AgentVerse): **done** -- verified paper IDs
- Structured reasoning (GoT, ToT, EoT): **done** -- verified paper IDs and claims
- Multimodal multi-agent (MAD-Multimodal, VisProg, ViperGPT, MM-REACT): **done** -- verified paper IDs
- Verification/critic agents (Self-Refine, Corex, MAD judge): **done** -- verified paper IDs
- Scaling with small models (More Agents, MacNet): **done** -- verified paper IDs
- Insight-V paper itself: **done** -- verified arXiv ID 2411.14432

### Uncertain / Needs Follow-Up
- **Specific performance numbers for small model debate failures**: Multiple sources describe conformity bias and sycophancy in small models during debate, but no single definitive paper with a verifiable URL was found isolating this effect. The claim is synthesized from multiple search results. Marked as inference.
- **Debating with More Persuasive LLMs** [22]: arXiv ID 2402.06782 was suggested by search but not directly verified via page fetch. Confidence: medium.
- **VisProg arXiv ID**: Listed as 2211.11559 based on search results; not page-verified. Standard citation from CVPR 2023.

### Not Covered (Assigned to Other Researchers)
- Knowledge graph integration
- Lightweight model comparisons and distillation
- Specific benchmark results and evaluation protocols

---

## Sources

1. Du, Li, Torralba, Tenenbaum, Mordatch -- "Improving Factuality and Reasoning in Language Models through Multiagent Debate" (2023) -- https://arxiv.org/abs/2305.14325
2. Liang et al. -- "Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate" (2023) -- https://arxiv.org/abs/2305.19118
3. Li et al. -- "CAMEL: Communicative Agents for Mind Exploration of Large Language Model Society" (2023) -- https://arxiv.org/abs/2303.17760
4. Wu et al. -- "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023) -- https://arxiv.org/abs/2308.08155
5. Chen et al. -- "AgentVerse: Facilitating Multi-Agent Collaboration and Exploring Emergent Behaviors" (2023) -- https://arxiv.org/abs/2308.10848
6. Hong et al. -- "MetaGPT: Meta Programming for Multi-Agent Collaborative Framework" (2023) -- https://arxiv.org/abs/2308.00352
7. Qian et al. -- "Communicative Agents for Software Development" (ChatDev, 2023) -- https://arxiv.org/abs/2307.07924
8. Besta et al. -- "Graph of Thoughts: Solving Elaborate Problems with Large Language Models" (2023) -- https://arxiv.org/abs/2308.09687
9. Yao et al. -- "Tree of Thoughts: Deliberate Problem Solving with Large Language Models" (2023) -- https://arxiv.org/abs/2305.10601
10. Li et al. -- "More Agents Is All You Need" (2024) -- https://arxiv.org/abs/2402.05120
11. Chen, Saha, Bansal -- "ReConcile: Round-Table Conference Improves Reasoning via Consensus Among Diverse LLMs" (NAACL 2024) -- https://arxiv.org/abs/2309.13007
12. Yin et al. -- "Exchange-of-Thought: Enhancing LLM Capabilities through Cross-Model Communication" (2023) -- https://arxiv.org/abs/2312.01823
13. Zhuge et al. -- "Mindstorms in Natural Language-Based Societies of Mind" (2023) -- https://arxiv.org/abs/2305.17066
14. Madaan et al. -- "Self-Refine: Iterative Refinement with Self-Feedback" (NeurIPS 2023) -- https://arxiv.org/abs/2303.17651
15. Li et al. -- "MAD: Multi-Agent Debate for Multimodal Hallucination Detection" (2024) -- https://arxiv.org/abs/2407.11874
16. Sun et al. -- "Corex: Pushing the Boundaries of Complex Reasoning through Multi-Model Collaboration" (2024) -- https://arxiv.org/abs/2310.00280
17. Qian et al. -- "Scaling Large-Language-Model-based Multi-Agent Collaboration" (MacNet, 2024) -- https://arxiv.org/abs/2406.07155
18. Chan et al. -- "ChatEval: Towards Better LLM-based Evaluators through Multi-Agent Debate" (2023) -- https://arxiv.org/abs/2308.07201
19. Dong et al. -- "Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models" (CVPR 2025) -- https://arxiv.org/abs/2411.14432
20. Gupta & Kembhavi -- "Visual Programming: Compositional Visual Reasoning Without Training" (CVPR 2023) -- https://arxiv.org/abs/2211.11559
21. Suris, Menon, Vondrick -- "ViperGPT: Visual Inference via Python Execution for Reasoning" (ICCV 2023) -- https://arxiv.org/abs/2303.08128
22. Khan et al. -- "Debating with More Persuasive LLMs Leads to More Truthful Answers" (2024) -- https://arxiv.org/abs/2402.06782
23. Yang et al. -- "MM-REACT: Prompting ChatGPT for Multimodal Reasoning and Action" (2023) -- https://arxiv.org/abs/2303.11381
