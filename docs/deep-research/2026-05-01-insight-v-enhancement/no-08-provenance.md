# Provenance: Enhancing Insight-V Multi-Agent Visual Reasoning

- **Date:** 2026-05-01
- **Research dir:** docs/deep-research/2026-05-01-insight-v-enhancement/
- **Rounds:** 1 (4 parallel researchers, 1 synthesis round)
- **Sources consulted:** 62 unique sources across all research files
- **Sources accepted:** 40 (39 in final report + 1 added during revision: Schaeffer et al.)
- **Sources rejected:** 0 dead links (all URLs returned HTTP 200)
- **Verification:** PASS WITH NOTES -- 0 FATAL, 4 MAJOR issues identified and fixed in final report
- **Plan:** docs/deep-research/2026-05-01-insight-v-enhancement/.plans/insight-v-enhancement.md

## Research files

| # | File | Description |
|---|---|---|
| 01 | no-01-lightweight-mllms.md | Survey of sub-4B natively multimodal models (14 sources) |
| 02 | no-02-kg-visual-reasoning.md | Knowledge graphs + visual reasoning survey (15 sources) |
| 03 | no-03-multi-agent-reasoning.md | Multi-agent reasoning systems survey (23 sources) |
| 04 | no-04-small-cot-kg.md | Small-model CoT + KG-CoT research (19 sources) |
| 05 | no-05-cited-brief.md | Cited draft (39 inline citations, all URLs verified) |
| 06 | no-06-verification.md | Reviewer verification report (0 FATAL, 4 MAJOR, 8 MINOR) |
| 07 | no-07-insight-v-enhancement-final.md | **Final deliverable** (MAJOR issues fixed) |
| 08 | no-08-provenance.md | This file |

## MAJOR issues fixed in final report

1. **W2 (conformity bias):** Removed false attribution to Du et al. [11]; rewritten as synthesized inference with honest provenance, added to Open Questions.
2. **W3 (KG scaling):** Changed from "critical finding" to "inference from observed trends, not yet empirically validated."
3. **W1 (GoT 62%):** Added context that this was measured on sorting/merging tasks with capable models, not visual reasoning at sub-3B scale.
4. **W4 (InternVL2.5-2B):** Added footnote noting secondary-confidence source with medium reliability.

## Additional fixes
- Added Schaeffer et al. (2023) [40] to present the counter-argument to CoT emergence
- Added ScienceQA multiple-choice caveat for Zhang et al. result
- Added VRAM estimate caveat throughout
- Distinguished "not tested" from "tested and failed" in multi-agent comparison table
- Added methodology note to quality projection table
- Added distillation data domain-specificity caveat
