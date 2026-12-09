# MedalMindAgent Round 2: code review and implementation plan

Reviewed: 9 December 2026  
Scope: the repository's ingestion, graph schema and access, retrieval, agent and baseline pipelines, model integration, evaluation, traces, build and run scripts, documentation, and available artifacts.  
Source of requirements: [`ROUND 2 PROBLEM STATEMENT.docx`](../ROUND%202%20PROBLEM%20STATEMENT.docx) and [`hackathon-resources-round2/README.md`](../hackathon-resources-round2/README.md).

## Executive assessment

The code has a useful Round 1 foundation: deterministic Olympic infobox extraction, typed TigerGraph entities, a local chunk index, agent tool selection, and per-question tracing. The current Round 2 execution path is **not ready to submit or demonstrate**. The model provider migration is incomplete, source authority metadata is inaccurate, several tools cannot guarantee complete answers, and the public judge does not measure the Round 2 scoring contract.

Treat existing `results/public_*.jsonl` and `results/hidden_*.jsonl` as Round 1 artifacts. The inspected `results/public_agentic.jsonl` contains 100 questions. The required Round 2 `answers_public.jsonl`, `answers_hidden.jsonl`, `metrics.json`, and matching query logs were absent from the repository root at review time. `graph_counts.json` exists and reports 3,530 Doc vertices, 18,555 Chunk vertices, and 2,702 Event vertices, but is currently untracked. Revalidate it after the final build.

The official scoring weights are: hidden accuracy 40%; honesty 10%; evidence 10%; repeatability 15%; efficiency 10%; live judging 15%. The judges score individual facts, require complete lists, penalize wrong extras, and check that answers and traces reproduce with the same code and settings. The public file has 50 questions: 44 `answered`, 4 `not_in_corpus`, and 2 `partial`.

## Instructions to the fixing agent

1. Preserve user changes already present in the working tree. Review the diff before editing; do not reset or overwrite unrelated changes.
2. Make one coherent provider integration. Do not mix Gemini responses with OpenAI conversation and tool schemas.
3. Keep answer generation corpus-only. Do not encode public or hidden question IDs, answers, or question wording shortcuts in production code.
4. Build and run both Round 2 sets with the same code and settings. Regenerate artifacts only after contract tests pass.
5. Record evidence for every claimed fix: a focused test, a build/run output, or an audit report. Do not describe unrun checks as passing.

## P0: blocking issues

### 1. Complete the model provider migration

**Evidence.** `llm.py` imports `google.generativeai`, calls `GenerativeModel.generate_content`, and returns its native response. It accepts `tools` and `response_format` but does not pass either to the provider call. `pipelines/agentic.py` consumes `r.choices[0].message.tool_calls`, `call.function.arguments`, and OpenAI-style `role: tool` messages. `pipelines/rag.py`, `pipelines/graphrag.py`, `pipelines/adaptive.py`, and `eval/judge_round2.py` also consume `r.choices[0].message.content`. `requirements.txt` pins `google-generativeai`, while `requirements.lock` contains `openai` and omits the Gemini library. `tests/smoke_test.py` fakes an old OpenAI client field (`llm._client`) that current `llm.py` never uses.

**Impact.** The agent cannot perform real tool calling through the current wrapper. Baselines and judging also cannot consume the returned response. A clean install from the advertised lock cannot import the current wrapper.

**Action.** Choose either a fully native Gemini implementation or a fully OpenAI implementation. If retaining Gemini, migrate to the maintained `google-genai` SDK, define tools in its supported format, send tool results in its supported conversation format, implement structured output for forced answers and the judge, and map provider usage into the trace. Consider an internal provider-neutral response object only if it materially simplifies all callers. Remove unused provider dependencies and update `.env.example` and README. Avoid automatic tool execution if the application must write its own step trace; explicitly dispatch returned function calls.

**Acceptance.** A provider-correct offline fixture drives a question through an orchestrator tool call, a TigerGraph tool response, and `finish`; a small live API check exercises tool calling and JSON output; dependency installation from the lock succeeds in a clean environment. All pipelines claimed in the demo work through the same wrapper.

**Files.** `llm.py`, `pipelines/{agentic,rag,graphrag,adaptive}.py`, `eval/judge_round2.py`, `tests/smoke_test.py`, `requirements.txt`, `requirements.lock`, `.env.example`, `README.md`.

### 2. Repair source record metadata and authority handling

**Evidence.** `ingest/source_meta.py` detects all 39 synthetic LA 2028 source records, but `source_type` is empty for all 39 because the corpus headers provide `Source` and `Published`, not a `source_type` key. `trust_of()` then classifies source names by substring. In the current corpus, the fan schedule blog receives `0.8` due to `schedule`; the signed final cycling venue assignment receives the default `0.5`; a signed race director's log also receives `0.5`. `normalise_time()` truncates an ISO-looking timestamp before its time-zone suffix.

**Impact.** The core Round 2 task is weighing provisional, official, and superseded claims. These ranks can invert the evidence, especially where a late informal report repeats an early error.

**Action.** Audit each of the 39 records against its title and text. Store explicit record kind, issuing authority, publication timestamp with time zone, effective/event time where present, provisional/final status, and whether a source is primary or derivative. Use deterministic extraction with a reviewed manifest for this fixed corpus if needed; keep the manifest keyed by document identity, not question ID. Treat authority as context-dependent: a signed venue assignment establishes venue better than a tourist page, while an operations log may establish what happened better than a schedule. Expose both raw metadata and derived classification to the agent. Add tests for misleading compound names, including a fan schedule blog and final signed assignment.

**Acceptance.** An audit lists all 39 source records with nonempty, reviewed classifications; timestamp parsing preserves offsets; representative conflict questions show the decisive documents and superseded claims. No ranking depends on the first matching keyword alone.

**Files.** `ingest/source_meta.py`, `ingest/load_graph.py`, `ingest/schema.gsql`, `tools/graph_tools.py`, `pipelines/agentic.py`.

### 3. Guarantee complete lists and exact aggregates

**Evidence.** `Toolbox.find_events()` fetches at most 5,000 Event vertices, defaults to only 40 returned rows, attaches medals to at most 12 rows, and `agentic.py` truncates every tool result to 3,500 characters. Its filters cover sport, Games, venue, dates, competitor thresholds, title text, and simple sorting. There is no direct tool for athlete careers, complete gold-by-nation counts, participation trends by edition, or all winners of a category. The public set includes exhaustive lists and multi-Games questions; for example, `r2-pub-001` asks for every judoka who repeated a gold in the same category.

**Impact.** The judge awards fact-by-fact credit and penalizes omissions and extras. A correct-looking answer derived from a top-k or capped result may be incomplete.

**Action.** Add installed TigerGraph queries or graph-backed tools for grouped aggregation, golds by nation and sport, athlete medal history, same-category repeated wins, trends across Games, and paginated event enumeration. Return exact counts, stable sort order, total rows, page/offset, and source `doc_id`s. Keep the query output compact enough for the model to use without silent truncation. Make `finish` check whether requested enumerations were exhausted. Test counts against an independent traversal of the loaded graph.

**Acceptance.** Representative public lists and trends are complete; tool outputs state when any page remains; no answer claims a complete list from a truncated top-k; aggregate results are reproducible from graph queries and cite their contributing documents.

**Files.** `tools/graph_tools.py`, `pipelines/agentic.py`, `ingest/schema.gsql` and new installed query definitions as needed.

### 4. Score the public set using the Round 2 contract

**Evidence.** `eval/judge_round2.py` skips a reference when `answer` is `None`, which omits the four `not_in_corpus` public cases. It uses one Boolean `correct` decision for full answers and partial answers. This differs from the judges' fact-level scoring of complete lists, wrong extras, and supported partial answers.

**Impact.** The printed public accuracy is biased and cannot diagnose the mistakes most likely to lower hidden accuracy.

**Action.** Grade status separately; compare normalized atomic facts or list items with precision/recall; score omissions, extras, numbers, temporal qualifiers, and partial-answer gaps. Check citations against reference supporting documents and, where possible, the actual cited passages. Keep a small manual adjudication set for semantic cases. Report accuracy by question style and failure reason, not just one percentage. Ensure null-reference cases enter the denominator.

**Acceptance.** All 50 public questions receive a scored record; the four `not_in_corpus` items affect the headline score; the two `partial` cases are assessed for both supported content and stated uncertainty. The method recorded in `metrics.json` matches the actual evaluator.

**Files.** `eval/judge_round2.py`, `metrics.py`, any new evaluation helpers.

### 5. Produce and validate the actual Round 2 deliverables

**Evidence.** Required answer files, metrics, and query logs were absent at review time. `graph_counts.json` is present but untracked. The README still advertises Round 1 97% results and Round 1 models alongside Round 2 claims.

**Action.** After all fixes, run `./build.sh corpus.jsonl`, `./run.sh questions_public.jsonl answers_public.jsonl`, and `./run.sh questions_hidden.jsonl answers_hidden.jsonl` using the same settings. Validate exactly one answer per input question; required fields and valid statuses; token sums equal trace step sums; every TigerGraph trace call has a matching query-log entry; timestamps and row counts are plausible; graph counts match the final graph; hidden accuracy remains `null`; public accuracy is computed from the repaired evaluator. Tag the exact producing commit and preserve model, corpus, and settings manifests. Update the README and live demo to describe this tagged implementation and only measured Round 2 results.

**Acceptance.** Clean reproduction creates all required files and passes a machine-readable contract audit. A sample of hidden answers can be regenerated from the tagged code and graph without manual intervention.

**Files.** `build.sh`, `run.sh`, `run_questions.py`, `metrics.py`, `graph_counts.py`, `README.md`, submission artifacts.

## P1: accuracy and evidence improvements

### 6. Represent claims, provenance, and changes explicitly

The graph stores event infobox attributes and document text, but no explicit `claim -> source -> time` structure. Add typed claims for the disputed facts most common in Round 2: medal result, scheduled/actual venue, start time, entry/participant count, disciplinary decision, and incident duration. Store the value, subject, valid/event time, publication time, source document, authority, and `supersedes`/`disputes` links. Keep full text for “why” questions and nuance. This makes the graph itself useful for reconciliation instead of relying entirely on prompt instructions and scalar trust scores.

**Acceptance.** At least one provisional-result-to-official-decision chain and one scheduled-venue-to-actual-venue chain can be retrieved from TigerGraph with supporting `doc_id`s.

### 7. Increase retrieval recall for disputed and indirect evidence

`source_records(about, k=6)` picks six chunks by vector similarity before sorting them chronologically. A relevant official decision outside the six cannot influence the answer. Search by entity, event, date, and exact names first; gather all linked records for the candidate fact; then rank or summarize them. Combine lexical and vector retrieval for precise names, dates, and document IDs. Make `get_chunks()`'s local fallback explicit in the trace and prevent it from being mistaken for a successful TigerGraph text read.

**Acceptance.** Conflict fixtures retrieve both provisional and decisive evidence even when one has low semantic similarity to the question. Retrieval diagnostics show candidate coverage and the reason a document was selected.

### 8. Require claim-level citation support

`agentic.py` currently verifies that cited Doc vertices exist. It does not verify that the documents support the answer. Fallback citations can be the first five documents read, regardless of their role. Build an evidence ledger: each final atomic claim maps to a passage, graph row, or aggregate and its `doc_id`s. A citation checker should reject unrelated or contradicted documents. For a count, include contributing document IDs or a traceable query result and cite a representative set only if the submission format and judges accept it.

**Acceptance.** An invented document ID, an existing but unrelated ID, and an existing contradictory ID all fail validation. A supported multi-document answer passes.

### 9. Make answer status evidence-based

The prompt defines `answered`, `partial`, and `not_in_corpus`, but the agent can finish without proving search coverage. A plain-text model response becomes `partial`; a step-budget forced answer can still claim `answered`; an empty answer may become `not_in_corpus` based only on citation presence. Create a structured internal finalization gate: requested facts, found facts, missing facts, conflicts, search avenues tried, and claim citations. `not_in_corpus` should require a documented search of likely graph and text paths; `partial` should name the exact gap. Distinguish system failure from corpus absence.

**Acceptance.** Tests cover a fully answered fact, partial year-by-year list, genuinely absent fact, disputed but unresolved fact, and infrastructure failure with distinct outcomes.

## P1: repeatability, metrics, and operational correctness

### 10. Make build artifacts versioned and isolated

`ingest/load_graph.py` upserts into an existing graph without deleting old corpus data. The NumPy index is stored separately from chunk metadata; a stale index could be paired with new chunks. Use an isolated graph or deletion/reconciliation strategy for each full build. Record corpus hash, document/chunk counts, embedding model and dimension, schema version, and build code revision. Validate these before answering. Build embedding batches transactionally: a failed attempt must not leave some vectors appended before retrying.

**Acceptance.** Rebuilding from the same corpus gives stable counts and index dimensions; changing the corpus invalidates old indexes; retry simulation cannot duplicate embeddings.

### 11. Trace unsuccessful attempts and real cost

`tg.py` records a TigerGraph call only after it succeeds. Provider and TigerGraph retries, failures, and waits may be missing from the trace. `llm.py` times only the successful provider call after retries. Record each attempt, error category, elapsed time, and retry wait. Preserve the judge's required step fields and make nested calls auditable. Verify the query log against actual request attempts, not just successful result processing.

**Acceptance.** A forced TigerGraph error and a forced model retry appear in per-question traces with nonzero duration. Query-log entries reconcile to trace calls. Token totals equal recorded model usage.

### 12. Do not convert infrastructure errors into uncertain answers

`run_questions.py` retries once, then emits a `partial` answer with null content, zero tokens, and an empty trace. This conflates system failure with corpus uncertainty and undercounts work. Preserve failed attempts; fail the run or emit a separately identified operational error for repair. Before final submission, rerun failed questions through the same system and settings.

**Acceptance.** An induced provider outage cannot be counted as a valid `partial` or `not_in_corpus` result; the overall run reports failures clearly and retains their trace.

### 13. Correct metrics and model pricing

`metrics.py` sets `total_run_time_s` to the sum of question latencies. With parallel workers, that is not wall-clock run time. Default prices reflect the old provider, omit embedding cost, and can misstate the current model's cost. Measure whole-run wall time, preserve per-question latency, and compute cost from the selected provider/model's current published rates and actual usage classes. Record model IDs, rate assumptions, and timestamp. `run.sh` currently refreshes metrics only when answer files have fixed names in the repository root; make this explicit or parameterize it.

**Acceptance.** Metrics recomputed from the answer files and run manifest match the submitted summary within documented rounding. Hidden `accuracy_pct` is `null`.

### 14. Repair tests and documentation

The smoke test mocks OpenAI and was blocked at `ModuleNotFoundError: numpy` in the review environment. Syntax compilation passed, but that does not validate execution. Replace the mock with provider-correct fixtures. Add focused tests for source metadata, complete aggregations, conflict handling, statuses, trace reconciliation, and artifact contract. Update `README.md`, `docs/architecture.md`, slides, and demo script: they still mention `gpt-4o-mini`, `text-embedding-3-small`, Round 1 counts, and contradictory statements about whether Round 2 capabilities are built.

**Acceptance.** A clean environment installs locked dependencies, passes focused tests, builds the graph/index, runs both sets, and yields documentation matching the producing code.

## Technology and model recommendations

| Component | Assessment | Recommendation |
|---|---|---|
| TigerGraph | Well suited to complete aggregations, careers, temporal traversals, and provenance. Current code often fetches up to 5,000 Event vertices and filters in Python. | Keep TigerGraph. Push grouped counts and traversals into installed, parameterized queries with exact totals and evidence IDs. Make graph use during answering substantive, not just final citation existence checks. |
| Local NumPy cosine index | Reasonable for 18,555 chunks and approximately 114 MB of vectors. | Keep unless performance measurements justify another vector store. Add index manifests, corpus/model compatibility checks, and hybrid lexical retrieval. |
| Gemini 3.8 Flash | Potentially appropriate for a fast agent, but the current implementation cannot validate its quality. | First repair the provider integration. Benchmark fact-level accuracy, abstention, citations, p50/p95 latency, and actual cost. Escalate difficult reconciliation cases to a stronger model only if measured gains justify it. |
| `google-generativeai` SDK | Legacy package relative to Google's current `google-genai` recommendation. | Migrate to `google-genai` if keeping Gemini. Its native tool and structured-output APIs should be used consistently. |
| `text-embedding-004` | The configured Gemini embedding model is obsolete relative to the current text embedding offering. | Use a supported embedding model such as `gemini-embedding-001`; rebuild every corpus and query embedding with the same model and dimension. |
| OpenAI artifacts | The lock file, smoke test, README, and baselines still contain OpenAI assumptions. | Either restore a coherent OpenAI stack or remove these assumptions from the Gemini implementation. Do not maintain a mixed contract. |
| Prompt-only trust policy | Useful as guidance, but insufficient for disputed temporal evidence. | Add explicit metadata, claim relationships, deterministic comparison where justified, and claim-level evidence checks. |

Provider references, checked during this review: [Gemini API libraries](https://ai.google.dev/gemini-api/docs/libraries), [function calling](https://ai.google.dev/gemini-api/docs/function-calling), [embeddings](https://ai.google.dev/gemini-api/docs/embeddings), [model catalog](https://ai.google.dev/gemini-api/docs/models). Verify model availability and pricing again when implementing; those facts can change.

## Suggested implementation order

1. **Make the runtime coherent:** choose provider, repair wrapper/tool calls/structured responses, regenerate lock, and create a provider-correct end-to-end fixture.
2. **Audit the 39 source records:** fix type, authority, status, and time metadata before tuning prompts or model choice.
3. **Add complete graph queries and evidence tracking:** exact aggregates, career and trend tools, pagination, and claim-to-citation mapping.
4. **Fix finalization and judging:** status gates, fact-level public scorer, and explicit operational failure handling.
5. **Fix trace and metrics accounting:** retries, failed calls, embedding usage, run wall time, and provider-specific cost.
6. **Build cleanly and run both Round 2 sets:** validate all files, logs, counts, and reproducibility; then update README/demo and tag the producing commit.

## Final acceptance checklist

- [ ] Dependency lock installs in a clean environment and matches the selected provider.
- [ ] One live model call successfully plans, receives a tool result, and finishes with parseable structured output.
- [ ] All 39 source records have reviewed metadata; time zones and source roles survive ingestion.
- [ ] Complete list and grouped aggregate tools return exact totals and page/coverage information.
- [ ] Every answer claim has supporting graph rows or passages and relevant `doc_id` citations.
- [ ] `not_in_corpus`, `partial`, and system failure are distinguished by tests.
- [ ] All 50 public questions are scored, including four `not_in_corpus` and two `partial` references.
- [ ] Answer files contain 50 unique rows each, every required field, and no question-specific rules.
- [ ] LLM token totals equal trace sums; every TigerGraph call reconciles to its log, including failures/retries.
- [ ] `metrics.json` uses both answer files, actual wall time, model-specific cost, and `hidden.accuracy_pct = null`.
- [ ] Graph/index manifests match the final corpus; graph vertex and edge counts are regenerated.
- [ ] README, architecture, and demo describe the final tagged implementation and measured Round 2 results.

## Verification performed for this review

- Read the problem statement and technical brief; inspected the listed code layers and available artifacts.
- Parsed the local public question statuses and source-record metadata directly from the provided JSONL files.
- Confirmed 39/39 source records have empty `source_type` under current extraction; inspected representative authority misclassifications.
- Confirmed Python syntax compilation passed with `python -m compileall`.
- Attempted `python tests/smoke_test.py`; it stopped before exercising application code because NumPy is not installed in the review environment.
- Did **not** claim a live TigerGraph or model run. The required Round 2 answer files and metrics were absent at review time.
