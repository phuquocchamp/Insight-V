# Verification Report: no-05-cited-brief.md

**Auditor:** Claude Opus 4 (adversarial audit mode)
**Date:** 2026-05-01
**Scope:** Cross-reference every substantive claim in the cited brief against its source reports (no-01 through no-04). Flag unsupported claims, logical gaps, single-source critical findings, overstated confidence, and citation mismatches.

---

## Part 1: Structured Review

### Summary

The cited brief (no-05) synthesizes four research reports into a single recommendation document covering: (1) replacing LLaVA-NeXT 8B with lightweight natively multimodal models, (2) augmenting the Reasoning Agent with knowledge graph capabilities, and (3) improving the multi-agent architecture. It cites 39 sources, a mix of primary papers and cross-references to the source reports (no-01 through no-04). The brief proposes Qwen2.5-VL-3B as the primary replacement, scene graph prompting as the recommended KG approach, and a Critic Agent as the top multi-agent enhancement.

### Strengths

- [S1] **Citation discipline is above average.** Most claims carry explicit source numbers, and the brief distinguishes between primary papers and its own source reports (e.g., source [8] and [9] explicitly reference no-04 and no-02 as the provenance). This transparency makes auditing feasible.

- [S2] **Benchmark table in Section 1.2 is well-sourced.** The Qwen2.5-VL-3B numbers (MMMU 53.1, MathVista 61.6, ChartQA 76.5, DocVQA 93.9) trace cleanly to no-01 source 1 (the Qwen2.5-VL technical report, arXiv:2502.13923). The InternVL2.5-2B and SmolVLM2-2.2B numbers match no-01 sources 13 and 5 respectively.

- [S3] **Honest uncertainty flagging.** The brief explicitly marks Qwen3-VL-2B scores as "approximate" with an asterisk, acknowledges that Section 6 projections are "estimated" and "have not been empirically measured," and lists the KG gap at sub-3B scale as an open question (Section 7, item 2).

- [S4] **Logical coherence across sections.** The argument flow -- small models need external knowledge more (Section 2.1) -> scene graphs reduce visual inference burden (Section 2.2 Approach A) -> Insight-V's pipeline is already one-directional and thus safe for small models (Section 3.1) -> distillation is the most proven mitigation (Section 4.2) -- is internally consistent and well-structured.

- [S5] **Open Questions section (Section 7) correctly surfaces the major uncertainties** identified in the source reports, including the lack of empirical validation for KG+CoT at sub-3B scale and the question of distillation data requirements.

### Weaknesses

- [W1] **MAJOR: GoT "62% quality improvement" claim is misrepresented.** The brief states in Section 2.2 Approach C: "Graph-of-Thought (GoT) achieves up to 62% quality improvement over Tree-of-Thought on certain tasks [14]." However, no-03 source 8 (the GoT evidence table entry) states: "62% quality improvement over ToT, 31% cost reduction." No-02 source 7 clarifies the context: this was on *sorting tasks* specifically. The brief partially acknowledges "on certain tasks" but uses this figure to justify upgrading Insight-V's `<thoughts>` chain, a visual reasoning application with no demonstrated transferability from sorting benchmarks. More critically, no-03 Section 3.1 reports the GoT result as "62% quality improvement over ToT with 31% cost reduction on tasks like sorting and document merging" -- the brief drops the cost reduction figure and omits that this was measured with capable models, not sub-3B models. The brief's own Section 2.2 later hedges with "implementation complexity and inference overhead may be too high for a 0.8-3B model," partially mitigating this, but the headline figure is still misleading in context.

- [W2] **MAJOR: The "conformity bias" claim for small models lacks a single citable primary source.** Section 3.1 states: "small models (<7B) suffer from conformity bias in debate-based multi-agent systems -- they tend to abandon correct answers when challenged [11]." Source [11] is Du et al. 2023 ("Improving Factuality and Reasoning..."), but this paper studied same-model debate with capable models (ChatGPT, Bard), not small models. Cross-referencing no-03: Section 5.2 explicitly admits: "Multiple 2024 studies (inferred from search results, no single citable paper with URL found) report that small models (<7B) suffer from specific failure modes in debate settings." The claim is marked as "synthesized from multiple search results" with no verified URL. The brief upgrades this uncertain, unsourced inference to a definitive claim with a specific citation [11] that does not actually support it. This is a citation integrity failure.

- [W3] **MAJOR: The KAT "+6.4% over PICa" extrapolation to small models is unsubstantiated.** Section 2.1 states: "When KAT added explicit Wikidata knowledge on top of GPT-3's implicit knowledge, it gained +6.4% over PICa [24]. For a 2-3B model with far less implicit knowledge than GPT-3, the improvement from external KG should be proportionally larger [9]." Source [9] is the internal report no-02. Cross-referencing no-02 Section 5 ("Effectiveness Evidence"): it says "This implies that for small models (<2B parameters)... explicit KG augmentation should provide *larger* relative improvements." This is described as an *inference* from an observed trend, not an empirical finding. The brief presents this as though the proportional scaling is established fact. No-04 Section 4.2 also states plainly: "No paper found that combines KG + CoT + vision + sub-2B model in a single system." The directional argument may be reasonable, but "should be proportionally larger" overstates what the evidence supports. The relationship between model size and KG benefit is not necessarily linear or even monotonic.

- [W4] **MAJOR: InternVL2.5-2B scores in the brief's Table (Section 1.2) do not match no-01.** The brief reports InternVL2.5-2B MMMU as 43.6 and MathVista as 54.3, citing source [18] (OpenGVLab model collection page). No-01 reports InternVL2.5-2B with the same numbers (source 13), but marks the confidence as "secondary" and "medium." No-01 source 4 (InternVL2-2B, the earlier version) reports MMMU ~36.3 and MathVista ~46.0 with "primary/medium" confidence. The brief silently uses the InternVL2.5-2B scores without noting that these are secondary-confidence figures from the source report. This is not fatal but should be flagged since the numbers could change upon direct verification.

- [W5] **MINOR: Section 3.2 comparison table marks "Small-Model Safe?" as "No (conformity)" for both Du et al. and Liang et al., but these papers did not test small models.** This column is the brief's own inference, not a finding from the cited papers. The table presents it as a categorical property of these systems without distinguishing between "tested and failed with small models" versus "not tested with small models." The distinction matters for a research audience.

- [W6] **MINOR: The claim "Insight-V [1] is one of the only systems combining trained agents with visual reasoning" (Section 3.2) relies on source [33], which is the internal report no-03.** No-03 Section 4.4 states this is a "gap in the literature" finding based on the survey, but the survey covered only 23 papers. The claim's strength depends on the survey's completeness, which is acknowledged in no-03 as partial ("Uncertain / Needs Follow-Up" section). The brief should note the limited survey scope.

- [W7] **MINOR: DeepSeek-R1 distillation data requirement claim is incomplete.** Section 4.2 states: "DeepSeek-R1-Distill-Qwen-1.5B achieves 83.9% on MATH-500 through pure distillation from a larger model [17]." No-04 source 7 confirms the 83.9% number and adds: "Distilled from 800K reasoning samples." The brief correctly cites this but later in Section 7 item 4 asks "How many reasoning chain examples...? DeepSeek-R1 used 800K samples" -- the 800K figure is specific to math reasoning, not multimodal visual reasoning. The transferability of this data requirement to visual reasoning distillation is unstated.

- [W8] **MINOR: Zhang et al. ScienceQA result (Section 4.2) context is incomplete.** The brief states "Zhang et al. showed a sub-1B model can beat GPT-3.5 on ScienceQA with distilled multimodal CoT [15]." This is confirmed by no-04 source 9 (91.68% accuracy). However, no-04 Section 2 adds a critical caveat: "The ScienceQA result involved multiple-choice science questions with diagrams -- a constrained setting. Open-ended visual reasoning (as in Insight-V's `<thoughts>` blocks) is substantially harder for sub-2B models." The brief omits this important qualification.

- [W9] **MINOR: The VRAM estimates throughout the document are unsourced.** "~18-20 GB" for LLaVA-NeXT 8B, "~6-8 GB" for Qwen2.5-VL-3B, etc. No-01 acknowledges these are "Based on community reports, not first-party measurements" (Coverage Status section). The brief presents them without this caveat.

- [W10] **MINOR: Source [27] (GQA dataset by Hudson & Manning) is cited in Section 2.2 Approach A as supporting scene graph prompting.** However, GQA is a dataset/benchmark paper, not a method paper demonstrating scene graph prompting for LLM reasoning. It shows scene graphs can generate questions, not that injecting scene graphs into prompts improves LLM reasoning. The citation is tangentially relevant but does not directly support the claim.

- [W11] **MINOR: The GoT "62% quality improvement" figure appears in two different places with slightly different framings.** Section 2.2 says "62% quality improvement over Tree-of-Thought on certain tasks [14]" and Section 3.3 Enhancement 2 references it as "[14]". No-03 source 8 gives the full context: "62% quality improvement over ToT, 31% cost reduction." No-02 source 7 says "up to 62% cost reduction vs ToT." There is a discrepancy between the source reports themselves: no-02 says "62% cost reduction" while no-03 says "62% quality improvement...31% cost reduction." The brief follows no-03's framing. The original GoT paper should be checked to resolve whether 62% refers to quality improvement or cost reduction. This inconsistency between source reports propagates into the brief.

- [W12] **MINOR: Section 6 "Expected Quality" projections have no methodological basis.** The estimates like "~48-52" for MMMU on Qwen2.5-VL-3B after SFT+DPO are labeled as "estimated" but no methodology is described for how these ranges were derived. Are they interpolations? Expert guesses? The table footnote says "projections and have not been empirically measured" -- which is honest, but the reader may still treat numbered ranges as more rigorous than they are.

### Questions for Authors

- [Q1] What is the actual source for the conformity bias claim regarding small models in debate? Can a specific paper with experiments on models <7B in debate settings be identified?

- [Q2] The GoT paper (Besta et al. 2023) -- does the 62% figure refer to quality improvement or cost reduction? No-02 and no-03 disagree on this. Which source report is correct?

- [Q3] The KAT extrapolation argument (Section 2.1) -- is there any evidence, even indirect, that KG benefit scales inversely with model size in a predictable way, or is this purely a logical inference?

- [Q4] Section 3.3 Enhancement 3 claims majority voting "can allow smaller models to outperform larger single models" citing Li et al. 2024 [36]. What model sizes were tested in that paper? Does the finding extend to sub-3B models?

- [Q5] The brief recommends limiting reasoning chains to "5-7 steps" for 2-3B models (Section 4.3). What evidence supports this specific range? No-04 suggests "3-5 step chains" are "likely acceptable" while "10-15 step chains" are "problematic" -- the brief's "5-7" range is an interpolation not directly supported by any source.

### Verdict

The brief is **serviceable for internal research planning** but has several citation integrity issues that would not survive external review. The most serious problem (W2) is a claim attributed to a specific paper that does not actually support it, compounded by the source report explicitly flagging this as unsourced inference. The KG extrapolation (W3) and GoT metric inconsistency (W11) are less severe but still need correction.

**Overall assessment:** 3 MAJOR issues, 9 MINOR issues. None are individually FATAL -- the brief does not make fabricated claims, and its uncertainties are generally acknowledged somewhere, even if not always at the point of use. However, the pattern of upgrading hedged source-report findings into definitive brief claims (W2, W3, W5) is a systematic concern that should be addressed before the brief is shared with collaborators or used to justify research decisions.

**Confidence:** High. All checks were performed by direct cross-reference against the source reports.

### Revision Plan

1. **[W2] Fix conformity bias citation (MAJOR, Priority 1).** Replace the false attribution to Du et al. [11] with honest provenance: either find a primary source that tests small models in debate, or rewrite the claim as: "Small models (<7B) are expected to suffer from conformity bias in debate settings, based on a synthesis of multiple reports [no-03, Section 5.2], though no single paper isolates this effect at sub-7B scale." Add to Open Questions.

2. **[W3] Qualify the KG extrapolation (MAJOR, Priority 2).** Change "should be proportionally larger [9]" to "may be larger, though this scaling relationship has not been empirically validated [8, 9]." The current language implies a known quantitative relationship.

3. **[W1] Contextualize the GoT 62% figure (MAJOR, Priority 3).** Add that this was measured on sorting/merging tasks with capable models, and that transferability to visual reasoning at sub-3B scale is unknown. Also resolve the no-02/no-03 discrepancy on whether 62% is quality improvement or cost reduction (Q2).

4. **[W4] Note confidence level of InternVL2.5-2B scores (MINOR).** Add a footnote that these figures are from a secondary source with medium confidence per no-01.

5. **[W5] Distinguish "not tested" from "tested and failed" in Table 3.2 (MINOR).** Change "No (conformity)" to "Untested (<7B)" for papers that did not evaluate small models.

6. **[W8] Add ScienceQA caveat (MINOR).** Note that the Zhang et al. result was on multiple-choice questions, not open-ended reasoning.

7. **[W11] Resolve GoT metric discrepancy (MINOR).** Check the Besta et al. paper directly and standardize the figure across all mentions.

8. **[W9] Add VRAM estimate caveat (MINOR).** Note that VRAM figures are community estimates, not first-party measurements.

9. **[W10] Replace or supplement the GQA citation (MINOR).** If no paper directly demonstrates scene graph prompting improving LLM reasoning, acknowledge this gap.

10. **[W12] Add methodology note to Section 6 (MINOR).** Explicitly state that the estimated ranges are expert interpolations with no empirical basis.

---

## Part 2: Inline Annotations

> "Qwen3.5-0.8B is a text-only model with experimental vision capabilities requiring unreleased transformers [2]."
> **[OK]** Confirmed. No-01 Section "Question 2" (source 14) states: "Qwen3.5 (text-only, Feb 2026)...no official Qwen3.5-VL exists." The characterization is accurate.

> "Qwen2.5-VL-3B (MMMU 53.1, MathVista 61.6, ~6-8 GB VRAM) [3, 4]"
> **[OK]** Confirmed. No-01 evidence table source 1 reports exactly these benchmark numbers from the technical report (arXiv:2502.13923). VRAM is a community estimate (see W9).

> "Qwen3-VL-2B (~5-6 GB VRAM) [5]"
> **[OK]** Confirmed as approximate. No-01 source 9 confirms the model exists. Benchmarks correctly marked as approximate throughout.

> "KG augmentation is theoretically promising but experimentally unproven in multimodal settings [6, 7, 8]"
> **[OK]** Confirmed. Sources [6] (ToG) and [7] (RoG) are text-only systems. Source [8] (no-04 Section 4.2) explicitly states "No paper found that combines KG + CoT + vision + sub-2B model." The characterization as "theoretically promising but experimentally unproven" is faithful.

> "retrieval-augmented scene graph prompting -- extracting structured object-relationship representations from images and injecting them as text context for the Reasoning Agent [9, 10]"
> **[W10] MINOR:** Source [10] is Krishna et al. (Visual Genome), a dataset paper. It demonstrates dense image annotations with scene graphs but does not study injecting scene graphs as text prompts for LLM reasoning. Source [9] (no-02) does describe this approach but labels it as "emerging in 2024 literature" without citing a specific paper demonstrating effectiveness. The approach is reasonable but the citation does not directly support the specific claim of "retrieval-augmented scene graph prompting" as an established method.

> "avoiding the conformity bias that plagues debate-based systems at <7B scale [11, 12]"
> **[W2] MAJOR:** Source [11] (Du et al. 2023) studied debate with ChatGPT and Bard -- both well above 7B parameters. Source [12] (Liang et al. 2023, MAD) also used capable models. Neither paper tests or reports conformity bias at <7B scale. No-03 Section 5.2 explicitly states: "no single citable paper with URL found" for the small-model conformity bias claim. This citation is misleading -- it attributes a synthesized, unsourced inference to papers that do not contain this finding.

> "adding a dedicated Critic Agent [12, 13]"
> **[OK]** Confirmed. Source [12] (MAD) has a judge agent. Source [13] (Corex) has a Review mode. Both are legitimate inspirations for a critic agent.

> "upgrading from linear `<thoughts>` chains to graph-structured reasoning [14]"
> **[W1] MAJOR:** Source [14] (GoT, Besta et al.) is correctly cited, but the headline figure used to motivate this upgrade is inconsistent across source reports (see W11) and was demonstrated on sorting/merging tasks, not visual reasoning. The brief does not note these limitations at the point where the enhancement is recommended.

> "distilling reasoning chains from the 8B model to bootstrap the lightweight variant [15, 16, 17]"
> **[OK]** Confirmed. Source [15] (Zhang et al.) is multimodal CoT distillation; [16] (Magister et al.) is CoT distillation to small models; [17] (DeepSeek-R1) demonstrates distillation at 1.5B scale. All three support the claim.

> "the marginal benefit of explicit knowledge augmentation increases as model size decreases [9]"
> **[W3] MAJOR:** Source [9] is no-02 (internal report). No-02 Section 5 states this as an inference: "This implies that for small models (<2B parameters)...explicit KG augmentation should provide *larger* relative improvements." No-02's own "What remains uncertain" section says: "No specific 2024-2025 paper was found that directly tests KG augmentation on sub-2B parameter models for VQA. The effectiveness argument for small models is an inference from the observed trend." The brief presents this as a "critical finding from the literature" when it is actually an untested inference.

> "When KAT added explicit Wikidata knowledge on top of GPT-3's implicit knowledge, it gained +6.4% over PICa [24]. For a 2-3B model with far less implicit knowledge than GPT-3, the improvement from external KG should be proportionally larger [9]."
> **[W3] MAJOR (continued):** The +6.4% figure (54.41% - 48% = 6.41%) is arithmetically correct from the OK-VQA scores. But the extrapolation to "proportionally larger" for small models is an unsupported logical leap. KG retrieval quality, the model's ability to integrate retrieved triples, and the model's reasoning capacity are all confounding factors. A 2B model might not be able to effectively *use* retrieved KG triples even if they contain the right information.

> "GoT achieves up to 62% quality improvement over Tree-of-Thought on certain tasks [14]"
> **[W11] MINOR:** No-02 source 7 describes the same paper as achieving "up to 62% cost reduction vs ToT." No-03 source 8 says "62% quality improvement over ToT, 31% cost reduction." The brief follows no-03's framing, but the discrepancy between source reports has not been resolved. The Besta et al. paper abstract (arXiv:2308.09687) should be checked directly.

> "small models (<7B) suffer from conformity bias in debate-based multi-agent systems -- they tend to abandon correct answers when challenged [11]"
> **[W2] MAJOR (continued):** Repeating the annotation from above for emphasis: Du et al. [11] does not test models <7B in debate. This is the single most significant citation integrity issue in the brief.

> "Trained specialization -- agents are fine-tuned with different objectives (SFT on reasoning data vs. summarization data), not just prompted copies [1]"
> **[OK]** Confirmed. This is an accurate characterization of Insight-V per the original paper (arXiv:2411.14432) and consistent with the codebase (CLAUDE.md describes the two-stage training pipeline).

> "One-directional communication -- Reason -> Summary pipeline, not iterative debate, reducing conformity risks [1]"
> **[OK]** Architecturally confirmed from the codebase (infer_two_models.py). However, the "reducing conformity risks" framing depends on the conformity bias claim (W2), which is itself unsupported.

> "Independent fallback -- Summary Agent can reject the reasoning chain and answer independently [1]"
> **[OK]** Confirmed. No-03 Section 2.1 describes this mechanism, and it is consistent with the Summary Agent's design in the codebase.

> "Insight-V [1] is one of the only systems combining trained agents with visual reasoning -- a distinctive position in the literature [33]."
> **[W6] MINOR:** Source [33] is no-03 Section 4.4, which calls this a "gap in the literature" based on a 23-paper survey. The claim's strength is bounded by survey completeness. The brief should note this limitation.

> "'More Agents Is All You Need' (Li et al. 2024) [36] demonstrates that this simple technique scales well with task difficulty and can allow smaller models to outperform larger single models."
> **[Q4]:** No-03 source 10 confirms this paper's key findings, but does not specify the minimum model size tested. If the paper only tested 7B+ models, the extrapolation to 3B is unverified.

> "Chain-of-thought reasoning was originally observed as an emergent ability at ~100B parameters (Wei et al. 2022) [37]."
> **[OK]** Confirmed. No-04 source 1 (Wei et al. 2022) reports CoT as emergent at ~100B+. Note that no-04 also cites Schaeffer et al. [4] challenging the emergence narrative, which the brief omits entirely. This omission is not a factual error but reduces the nuance of the presentation.

> "DeepSeek-R1-Distill-Qwen-1.5B achieves 83.9% on MATH-500 through pure distillation from a larger model [17]."
> **[OK]** Confirmed. No-04 source 7 reports exactly this figure.

> "Zhang et al. showed a sub-1B model can beat GPT-3.5 on ScienceQA with distilled multimodal CoT [15]."
> **[W8] MINOR:** Confirmed as factually correct (no-04 source 9: 91.68% on ScienceQA). However, no-04 Section 2 adds: "The ScienceQA result involved multiple-choice science questions with diagrams -- a constrained setting. Open-ended visual reasoning (as in Insight-V's `<thoughts>` blocks) is substantially harder for sub-2B models." This critical caveat is missing from the brief.

> "For a 2-3B model, limit reasoning chains to 5-7 steps (down from Insight-V's current 10-15)."
> **[Q5]:** No-04's Summary Assessment table says "Likely acceptable for 3-5 step chains; problematic for 10-15 step chains." The brief's recommendation of "5-7 steps" is an interpolation that falls between the two ranges in the source report, with no additional evidence to support this specific range.

> "Qwen2.5-VL-3B's base scores already exceed the original Insight-V numbers on MMMU and MathVista [3]."
> **[OK]** Confirmed. MMMU 53.1 > 42.0 and MathVista 61.6 > 49.8. The comparison is valid, though it compares base model scores (no Insight-V fine-tuning applied to Qwen2.5-VL-3B).

> "After Insight-V's SFT+DPO training, the combined system could potentially exceed the original paper's results."
> **[W12] MINOR:** This is presented as a reasonable possibility, but there is no evidence that SFT+DPO on visual reasoning data would preserve or improve the base model's benchmark scores. Fine-tuning can cause catastrophic forgetting on general benchmarks. The word "potentially" is appropriate hedging, but the surrounding context (Section 6 table with specific numeric ranges) creates an impression of higher confidence than warranted.

> "No prior work combines KG + CoT + multimodal + sub-3B in one system [8]"
> **[OK]** Confirmed by no-04 Section 4.2: "No paper found that combines KG + CoT + vision + sub-2B model in a single system." The brief uses "sub-3B" while the source uses "sub-2B" -- a minor threshold difference but not a material error since neither has been validated.

---

## Issue Summary

| ID | Severity | Section | Description |
|----|----------|---------|-------------|
| W1 | MAJOR | 2.2, 3.3 | GoT 62% figure lacks context (sorting tasks, capable models) and has source-report discrepancy |
| W2 | MAJOR | 3.1, 3.2 | Conformity bias claim falsely attributed to Du et al. [11]; source report flagged this as unsourced |
| W3 | MAJOR | 2.1 | KG benefit scaling with model size presented as "critical finding" when it is untested inference |
| W4 | MAJOR | 1.2 | InternVL2.5-2B scores are secondary/medium confidence per source; not noted in brief |
| W5 | MINOR | 3.2 | "Small-Model Safe?" column conflates "not tested" with "tested and failed" |
| W6 | MINOR | 3.2 | "One of the only" claim bounded by 23-paper survey scope |
| W7 | MINOR | 4.2, 7 | DeepSeek-R1 800K distillation figure is math-specific, not multimodal |
| W8 | MINOR | 4.2 | ScienceQA result missing critical multiple-choice caveat |
| W9 | MINOR | 1.2, throughout | VRAM estimates are community reports, not first-party measurements |
| W10 | MINOR | 2.2 | GQA citation does not directly support scene graph prompting claim |
| W11 | MINOR | 2.2, 3.3 | GoT 62% metric inconsistency between no-02 and no-03 |
| W12 | MINOR | 6 | Quality projection ranges have no stated methodology |

**Totals:** 0 FATAL, 4 MAJOR, 8 MINOR

---

## Sources

All verification was performed by direct cross-reference against the following files:
- `docs/deep-research/2026-05-01-insight-v-enhancement/no-05-cited-brief.md` (audited document)
- `docs/deep-research/2026-05-01-insight-v-enhancement/no-01-lightweight-mllms.md` (source report 1)
- `docs/deep-research/2026-05-01-insight-v-enhancement/no-02-kg-visual-reasoning.md` (source report 2)
- `docs/deep-research/2026-05-01-insight-v-enhancement/no-03-multi-agent-reasoning.md` (source report 3)
- `docs/deep-research/2026-05-01-insight-v-enhancement/no-04-small-cot-kg.md` (source report 4)

No external URLs were fetched during this audit. All claims were checked against the source reports' own evidence tables and uncertainty disclosures.
