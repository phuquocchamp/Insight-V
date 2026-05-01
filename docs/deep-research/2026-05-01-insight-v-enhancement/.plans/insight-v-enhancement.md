# Research Plan: Enhancing Insight-V Multi-Agent Visual Reasoning

## Context

Insight-V (CVPR 2025 Highlight) proposes a data generation pipeline + multi-agent reasoning system (Reason Agent + Summary Agent) trained via SFT+DPO on LLaVA-NeXT LLaMA-3 8B. The user wants to:
1. Replace the heavy LLaVA-NeXT infrastructure with a lightweight natively multimodal model (e.g., Qwen3.5-0.8B)
2. Simplify benchmarking without the LLaVA-NeXT + CLIP complexity
3. Enhance the Reasoning Agent with Knowledge Graph capabilities

## Questions

Q1. What lightweight natively multimodal models (sub-2B) can replace LLaVA-NeXT for benchmarking on consumer GPUs? Focus on Qwen3.5-VL, InternVL-mini, Phi-Vision, MiniCPM-V, etc.

Q2. What is the state-of-art in Knowledge Graph (KG) integration with visual reasoning MLLMs? Scene graphs, KG-augmented VQA, graph neural networks for visual reasoning.

Q3. What multi-agent LLM reasoning systems exist beyond Insight-V? How do they decompose tasks, and what enhancements have been proposed (verification agents, debate, graph-based intermediate representations)?

Q4. What are the limitations of CoT/long-chain reasoning in small MLLMs (<2B), and what techniques mitigate them (structured formats, graph reasoning, retrieval)?

Q5. Has anyone combined knowledge graphs with chain-of-thought reasoning in multimodal settings? Scene graphs as intermediate representations, graph-of-thought, etc.

## Strategy

- **Researcher 1 (R1):** Lightweight multimodal models — web search for Qwen3.5-VL, MiniCPM-V, InternVL-mini, SmolVLM benchmarks and architecture comparisons (2024-2026 papers)
- **Researcher 2 (R2):** Knowledge graphs + visual reasoning — academic papers on KG-VQA, scene graph reasoning, graph-augmented MLLMs
- **Researcher 3 (R3):** Multi-agent reasoning systems — papers on multi-agent LLM architectures, debate frameworks, Graph-of-Thought, verification agents
- **Researcher 4 (R4):** Small-model CoT limitations + KG-CoT combinations — papers on reasoning in small models, structured reasoning, KG+CoT hybrid approaches

## Acceptance Criteria

- [ ] All 5 questions answered with ≥2 independent sources
- [ ] Contradictions identified and addressed
- [ ] No single-source claims on critical findings
- [ ] Actionable enhancement recommendations for Insight-V
- [ ] Architecture diagrams for proposed enhancements

## Task Ledger

| ID | Owner | Task | Status | Output |
|---|---|---|---|---|
| T1 | R1 | Lightweight multimodal models survey | todo | no-01-lightweight-mllms.md |
| T2 | R2 | KG + visual reasoning survey | todo | no-02-kg-visual-reasoning.md |
| T3 | R3 | Multi-agent reasoning systems | todo | no-03-multi-agent-reasoning.md |
| T4 | R4 | Small-model CoT + KG-CoT | todo | no-04-small-cot-kg.md |
| T5 | Lead | Synthesize + write draft | todo | .drafts/insight-v-enhancement-draft.md |
| T6 | Verifier | Citation verification | todo | no-05-cited-brief.md |
| T7 | Reviewer | Verification pass | todo | no-06-verification.md |
| T8 | Lead | Final deliverable | todo | no-07-insight-v-enhancement-final.md |

## Verification Log

| Item | Method | Status | Evidence |
|---|---|---|---|
| Qwen3.5-0.8B architecture details | direct config.json fetch | done | hybrid linear+full attention, Qwen3_5ForConditionalGeneration |
| Benchmark comparisons across models | cross-source verification | pending | — |
| KG-VQA effectiveness claims | paper cross-read | pending | — |
| Multi-agent reasoning improvements | paper cross-read | pending | — |

## Decision Log

- 2026-05-01: Qwen3.5-0.8B confirmed as natively multimodal (not Qwen2-compatible). Research pivots to treating it as a standalone VLM alternative, not an LLaVA drop-in.
