# Evaluation history of the Article 5 assistant (v1 baseline)

Raw output of four saved evaluation runs that document the Article 5 assistant's measured behaviour before the v2 roadmap work. Each run used 20 questions (15 answerable, 5 unanswerable) and was run once. The first three runs predate the evaluation version field; the last records evaluation version v2.

The git tag v1.0-article5 marks the code state of the Article 5 assistant. These result files are not part of that tag: they were added afterwards, in commit 25f985e, to preserve the historical evidence. The files are kept exactly as they were produced.

| Run (file) | Evaluation version | Recorded model | Status | Retrieval | Refusals | Judged grounded | False refusals |
|---|---|---|---|---|---|---|---|
| 2026-10-17 | not recorded | nvidia/nemotron-3.5-lightning:free | Affected by 7 generation and 2 verification errors; not comparable | 15/15 | not measured | 11/11 judged | not measured |
| 2026-10-19 | not recorded | nvidia/nemotron-3.5-lightning:free | complete | 15/15 | 5/5 | 19/20 | not measured |
| 2026-10-20 | not recorded | nvidia/nemotron-3.5-lightning:free | complete | 15/15 | 5/5 | 17/20 | not measured |
| 2026-11-01 | v2 | nvidia/nemotron-3.5-lightning:free | complete | 15/15 | 5/5 | 14/14 | 1/15 |

## Provenance limits
- The model name is the value recorded in each result file. The last commit touching the pipeline code before these runs (Sep 30, 1443f93) used a different, local model, and the move to OpenRouter and the v2 evaluation were committed on Nov 2, after the last run. The code that actually ran each evaluation was therefore not necessarily the committed code, and the exact state of the working tree at the time is unknown.
- Because of this, the runs cannot be assumed to share the same pipeline, and differences between them cannot be attributed to a specific cause.

## How to read this
- Groundedness is judged by an LLM judge from the same model family as the generator; its false-pass rate has not been measured.
- The Nov 1 groundedness denominator (14) differs from the earlier runs (20). Evaluation v2 reports refusals separately, so the percentages are not directly comparable.
- The Oct 19 and Oct 20 runs differ by 10 percentage points in groundedness (95% vs 85%). The saved files do not establish why, so no single run should be read as a stable benchmark.
- Retrieval 15/15 is on a 9-chunk, single-article corpus and does not show how the system scales.
