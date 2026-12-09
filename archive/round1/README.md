# Round 1 archive (history only)

Code, results and documents from the Round 1 hackathon (OpenAI models, Wikipedia-only corpus): the RAG, GraphRAG and
adaptive baselines, the Round 1 evaluation scripts, the dashboard, the slide deck, the demo script and the old
architecture diagram.

**Nothing here is part of the Round 2 submission.** It is not imported by `run_questions.py`, `run.sh`, `build.sh` or any
test (`tests/test_hygiene.py` enforces this), it does not write `answers_*.jsonl`, and it no longer runs as is: it expects
the Round 1 `llm.py` (OpenAI), `pipelines/common.py` is now beside it, not in `pipelines/`. The numbers in `results/` are
Round 1 numbers and must not be read as Round 2 evidence.

If the baselines are brought back for a side-by-side demo (REVIEW_AND_FIXES.md section 7, option B), port them to the
Round 2 answer line first.
