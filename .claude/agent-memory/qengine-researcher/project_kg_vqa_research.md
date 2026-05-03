---
name: KG-VQA Research Survey
description: Completed survey on knowledge graph integration with visual reasoning for Insight-V multi-agent system enhancement, covering KG-VQA papers, scene graphs, Graph-of-Thought, and effectiveness evidence
type: project
---

Completed deep research on KG integration with visual reasoning (2026-05-01).

**Why:** User exploring whether adding KG component to Insight-V's Reasoning Agent could improve quality for small models (<2B params).

**How to apply:** Key finding is that retrieval-augmented scene graph prompting (extracting scene graph as text, injecting into prompt) is the most practical approach for Insight-V. Explicit KG benefits are largest for small models with limited implicit knowledge. Output file at docs/deep-research/2026-05-01-insight-v-enhancement/no-02-kg-visual-reasoning.md. WebFetch was unavailable due to Azure API config during this session -- some accuracy numbers are from search synthesis, not direct paper reads.
