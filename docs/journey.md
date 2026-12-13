# Project Journey

This log has one dated entry per phase. Every entry answers the same four questions: what limited the system, what changed, what was measured, and what was decided. Detailed evidence lives in each phase folder, in `decision.md` and in the Git tags.

## Phase 0: Freeze v1 (December 2026)

### What limited the system

v1 is a Streamlit RAG assistant for Article 5 (Prohibited AI Practices) of the EU AI Act only. It splits that single article into 9 chunks, embeds them with all-MiniLM-L6-v2, stores them in ChromaDB and retrieves the top 3. A free hosted model answers, and an LLM judge checks groundedness.

v1's evaluation had these limitations:
- The evaluation set has 20 questions (15 answerable, 5 unanswerable), which is a small sample.
- Retrieval was evaluated on a single-article corpus of 9 chunks, so it says little about how the system behaves on a real, larger corpus.
- The judge did not see the question and came from the same model family as the generator.
- The judge's false-pass rate was never measured, so its "grounded" verdicts are not independent validation.

### What changed

No functional changes to the system. Phase 0 preserved and documented the existing baseline:
- The README was corrected (the Germany question is one of the 5 unanswerable questions).
- The code state was tagged `v1.0-article5` on `main`.
- The four v1 evaluation runs were committed to `docs/eval-history/v1/` with a README stating their provenance and limits.
- The v1 files stay untouched until Phase H, so v1 and the final system can be compared fairly.

### What was measured

No new measurements. The frozen baseline is the 1 November 2026 run, which recorded: retrieval 15/15, refusal accuracy 5/5, false refusals 1/15, and judge groundedness 14/14 on answers that make claims. The other three committed runs are kept as historical evidence and have different results, so these figures must not be read as the result of all four runs. All of them are limited-sample results and are not proof of general reliability.

### What was decided

- Freeze v1 as the baseline and build v2 on top of it instead of starting over, so the original version stays identifiable.
- Follow Plan v2 (192 hours, Phases A to H), with one controlled comparison per phase and a final test set locked until Phase H.
- Treat v1's scores as a starting point and a warning about small samples, not as a claim of quality.
- Next: Phase A, the evaluation foundation, starting with a larger AI Act corpus and labelled dev and test questions.
