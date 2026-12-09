# MedalMindAgent Round 2: review findings and fix plan

Working directory: `medalmind-round2/`. Do the tasks in the order of the priority list (section 0).
Every task has: **Problem**, **Fix**, **Done when**. Do not skip "Done when".

## Context you must respect

Source of truth for requirements: `hackathon-resources-round2/README.md` and `ROUND 2 PROBLEM STATEMENT.docx`.

Scoring weights: hidden-set accuracy 40%, honesty (correct `not_in_corpus`, no invented answers) 10%, evidence (citations that support the answer) 10%, repeatability 15% (clean setup, locked dependencies, complete traces and logs, live reproduction), efficiency 10% (tokens, latency, cost), live judging 15%.

Hard rules from the brief:
- TigerGraph must be queried when answering, and every TigerGraph step in a trace must appear in the query log.
- One-command build and run: `./build.sh corpus.jsonl`, `./run.sh questions.jsonl answers.jsonl`.
- Locked dependencies and a `.env.example` listing every key.
- **No question-specific rules.** No regexes on question wording, no qids in code, no answers in code. Judges read the code.
- Traces are written by the code as it runs. LLM step tokens must sum to the answer's `input_tokens` and `output_tokens`. Step times should roughly sum to `latency_ms`.
- Answers must come from the system. Nothing may be pasted or hand-written.

Answer line format (already implemented in `run_questions.py` as `KEYS`): `qid, status, answer, explanation, citations, input_tokens, output_tokens, latency_ms, trace`. `status` is `answered`, `partial` or `not_in_corpus`. `answer` is null for `not_in_corpus`.

## 0. Priority order

1. P0, system does not run: tasks 1.1 to 1.6.
2. P1, accuracy and honesty: tasks 2.x, 3.x.
3. P1, evidence: task 4.x.
4. P1, repeatability: tasks 5.x.
5. P2, efficiency: tasks 6.x.
6. P2, baselines and docs: tasks 7.x, 8.x.

Tasks marked **[from second review]** came from `docs/round2_code_review_action_plan.md` (an independent review). Each was checked against the code and is real. That file stays as a reference appendix. This file is the single plan to execute.

After P0, run the public set and keep a regression table of public accuracy per task. Never tune on hidden questions (they have no answers anyway). Never add rules that look at question text.

---

## 1. P0: make the pipeline run end to end

State of the repo: an uncommitted, half-finished migration from OpenAI to Gemini broke everything. `build.log` shows the previous OpenAI build died with a 429 (no credits). There are no answer files, no `metrics.json`, no `logs/`, no git tag.

### 1.1 Choose one LLM provider and finish the migration in `llm.py`

**Problem.** `llm.py` now calls Gemini (`google.generativeai`), but all callers use OpenAI objects: `r.choices[0].message`, `msg.tool_calls`, `tools=`, `response_format=`, `system` and `tool` roles. `chat()` silently ignores `tools` and `response_format`. So `pipelines/agentic.py`, `eval/judge_round2.py`, `pipelines/rag.py`, `pipelines/graphrag.py` and `pipelines/adaptive.py` all fail. `tests/smoke_test.py` patches `llm._client`, which no longer exists.

**Fix.**
- Ask the user which provider to keep if it is not already stated (credits were the reason for the switch). Use one provider throughout. Use its currently supported SDK (the legacy `google-generativeai` package is deprecated in favour of `google-genai`, so verify).
- Make `llm.chat()` return a small provider-neutral object, for example `ChatResult(text, tool_calls=[ToolCall(id, name, args_dict)], input_tokens, output_tokens, raw)`. Update every caller to use it. Do not leak provider types.
- Implement native function calling in `chat()` (tool schemas in, tool calls out) and JSON-mode output (`response_format`), and convert the conversation history, including tool results, to the provider's message format.
- Keep the thread-local `metering()` and the `trace_ctx.note_llm(...)` call in `chat()`. Count tokens from the provider's usage fields. Count tokens of failed and retried calls too if the provider reports them.
- Set temperature 0, and a fixed seed if the SDK supports one.
- Pin an exact model version, not a `-latest` alias. Verify that the model ID in `.env.example` and the code default exists for the user's key (list the models). Do not leave unverified IDs such as `gemini-3.8-flash` or `text-embedding-004` unless confirmed.

- **[from second review]** If keeping Gemini, use the maintained `google-genai` SDK, with tools and structured output in its native formats. Do not use the SDK's automatic function execution: dispatch the returned function calls yourself, so every step is written to the trace by your code. Verify model availability and prices again when implementing (they change). For embeddings use a currently supported model such as `gemini-embedding-001`.
- Remove all unused provider assumptions (OpenAI in the lock file, smoke test, README, slides, demo script). No mixed contract.

**Done when.** `python tests/smoke_test.py` passes with a fake provider (update the smoke test to fake the new wrapper instead of `llm._client`), one offline fixture drives a question through orchestrator tool call, TigerGraph tool result and `finish`, and one real live call exercises tool calling and JSON output on a public question and returns a non-empty answer with a trace.

### 1.2 Fix `embed()` (retry duplicates vectors, one call per text)

**Problem.** In `llm.py`, `embeddings` and `total_tokens` are created outside the retry loop. If a call fails midway, vectors already appended stay in the list and the retry appends everything again. The index then silently misaligns with `results/chunks.jsonl`. It also sends one API call per text (18,555 calls).

**Fix.**
- Build the batch result locally inside each attempt, and only extend the output when the whole batch succeeded.
- Use the provider's batch embedding endpoint (about 100 texts per call), with backoff on 429.
- Use document-vs-query task types if the provider supports them (documents at index time, query at search time). Pass the same task types consistently.
- Count embedding tokens (estimate if the API does not return them) and call `trace_ctx.note_embed(tokens)`.
- Raise a clear error if the returned vector count differs from the input count.

**Done when.** A unit test with a fake provider that fails once mid-batch yields exactly one vector per input, in order.

### 1.3 Rebuild the embedding index with one model and dimension

**Problem.** `results/chunk_emb.npy` is 18555x1536 (OpenAI-sized). A different model gives a different dimension, so query vectors cannot be compared to the old index. `build.sh` removes `results/chunk_emb.partial.npy` but `load_graph.build_embeddings` still resumes any partial file regardless of model.

**Fix.**
- Store the embedding model name and dimension alongside the index (for example `results/chunk_emb.meta.json`) and have `Toolbox.__init__` refuse to load an index whose model or dimension differs from the configured one (clear error telling the user to run `./build.sh`).
- Key the partial-resume file by model and dimension.
- Delete the stale `results/chunk_emb.npy` before the rebuild.

**Done when.** `./build.sh corpus.jsonl` produces an index whose dimension equals a live query embedding's dimension, and `Toolbox()` loads it.

### 1.4 Fix dependencies and the lock file

**Problem.** `requirements.txt` pins `google-generativeai`, but `requirements.lock` still lists `openai` and has no Google package. `tiktoken` is a leftover. The environment used Python 3.14 (`.pyc` files), which is risky for wheels.

**Fix.**
- Remove packages that are no longer used (`openai` if not used, `tiktoken`, anything else dead).
- Pin a mainstream Python version (3.11 or 3.12) in `.python-version` and in the README.
- Regenerate one lock file from a clean virtual environment (`uv lock` or `pip-compile --generate-hashes`) and make `build.sh` documentation use it.
- `requirements.txt` direct dependencies and the lock must agree.

**Done when.** A fresh venv, `pip install -r requirements.lock`, then `python -c "import llm, tg, tools.graph_tools"` succeeds.

### 1.5 Fix `metrics.py` cost

**Problem.** `PRICE_IN` and `PRICE_OUT` default to 0.15 and 0.60 USD per million tokens (gpt-4o-mini rates). Wrong for any other model. Judges recompute `cost_usd_total`.

**Fix.** Make the prices explicit configuration in `.env.example` (`PRICE_IN_PER_M`, `PRICE_OUT_PER_M`, plus embedding price if counted), set to the real model's price, and fail loudly if unset instead of defaulting. Account separately for embedding cost, and say in the README how it is counted.

**Done when.** `metrics.json` cost matches `(input_tokens*price_in + output_tokens*price_out)/1e6` for the configured prices.

### 1.6 Repair `tests/smoke_test.py`

**Fix.** Update the fakes to the new wrapper (no `llm._client`). Keep the existing assertions: token sums, timing sums, the query log matching the trace TigerGraph steps, invented citations dropped, `not_in_corpus` handling. Add the new tests from the sections below as they land. Make it run with `python tests/smoke_test.py` or `pytest` with no network.

---

## 2. P1: accuracy and honesty (agent, tools, graph)

### 2.1 Rewrite the system prompt for Round 2 answer shapes

**Problem.** `pipelines/agentic.py` `SYSTEM` says "The answer must be short (a name, number, date or title)". Round 2 asks for complete lists, per-edition trends with peak and low, career lists, explanations, and statements of what is superseded or disputed.

**Fix.**
- The `answer` may be a short value, a list, or compact JSON, whichever the question needs. Lists must be complete. Wrong extra items lower the score, so no padding.
- `explanation` states the decisive evidence and names superseded or disputed values.
- Keep the three statuses and their definitions. Add: distinguish unknown from negative. "No verified entry" is not evidence of absence. `partial` must say exactly what is missing. `not_in_corpus` must only be used after the graph and documents were searched.
- Remove question-shaped "Recipes" ("Games held immediately before 2016", "event held at venue on date"). Replace with generic tool-usage guidance that does not mimic specific question templates.

**Done when.** On the public set the four `not_in_corpus` questions return `not_in_corpus` with `answer` null, and the two `partial` ones return `partial` with the missing part named.

### 2.1b [from second review] Evidence-based finalisation gate for `status`

**Problem.** The prompt defines the statuses, but nothing in code enforces them. In `agentic.run`:
- a forced answer at the step limit can still return `answered`;
- a plain-text reply with no `finish` call becomes `partial`;
- an empty answer becomes `not_in_corpus` only because no citations remain, not because anything was searched;
- nothing records what was looked for, what was found, and what was missing.

**Fix.**
- Make `finish` carry a structured payload: `requested_facts`, `found_facts` (each with `doc_ids`), `missing_facts`, `conflicts`, `searched` (the tools and queries tried).
- Enforce in code: `not_in_corpus` requires at least one TigerGraph lookup and one text search recorded in the trace for this question. `partial` requires a non-empty `missing_facts` or `conflicts`. `answered` requires `found_facts` with valid citations and empty `missing_facts`. A forced answer at the step limit can never be `answered` unless the evidence ledger (task 4.4) supports it; otherwise downgrade to `partial` and say so.
- Distinguish system failure from corpus absence (see task 5.2).

**Done when.** Tests cover five outcomes with distinct results: fully answered, partial year-by-year list, genuinely absent fact, disputed and unresolved fact, and infrastructure failure.

### 2.2 Stop truncating answers and tool results

**Problem.**
- `agentic.run` calls the orchestrator with `max_tokens=500` and the forced final answer with `max_tokens=250`. A `finish` call carrying a long list is cut off, `json.loads` fails, `args = {}`, `final = {}`, and the `elif not answer` branch can then downgrade the result to `not_in_corpus`.
- Tool results are cut with `json.dumps(out)[:RESULT_CHAR_CAP]` (3500 chars). That slices JSON mid-structure and silently drops list items.

**Fix.**
- Raise token limits (for example 1500 for orchestrator turns and 1500 for the forced answer). If the `finish` arguments fail to parse, make one repair attempt or force a structured answer. Never convert a parse failure into `not_in_corpus`.
- Return compact results (for example one line per row or a small table) and an explicit `truncated: true` with the remaining count and a `page`/`offset` parameter, instead of cutting JSON.

**Done when.** A test with a 25-item `finish` list returns all 25 items. A tool result larger than the cap reports `truncated` and can be paged.

### 2.3 Fix `find_events` bugs

In `tools/graph_tools.py`:
- `max_competitors` builds `competitors<N`, but unknown values are stored as `-1`, so unknown counts pass the filter. Also require `competitors>=0` whenever either bound is used, and report how many events had unknown values. Unknown must never be treated as a small number.
- `include_medals` only attaches medals to the first 12 events, and each `get_event` makes 3 sequential REST calls. Replace with the installed query in 2.4.
- Each call downloads all Event vertices (up to 2,702) over REST and filters in Python. Reduce this with the installed queries in 2.4 (push sport, games, venue filters into TigerGraph; the string-with-spaces REST limitation does not apply to GSQL).

### 2.4 Add installed GSQL queries and matching tools (TigerGraph does the work)

**Problem.** Hidden-set question types have no direct tool:
- Medal counts by nation for a sport at a Games (r2-018, 019, 033, 045 style).
- A named event across Games with nations or competitors per edition and the peak and low (trend questions).
- All medals of an athlete across Games (careers), and "won the same event at two or more Games" (repeat champions) for a sport.
- Reverse lookups from Athlete to Event (no reverse edge exists).

**Fix.**
- In `ingest/schema.gsql`, add `WITH REVERSE_EDGE="..."` to `MEDAL` (and `MEDAL_NATION` if useful), then update `setup_schema.py` so an existing graph can be upgraded without dropping data.
- Write and install GSQL queries, for example: `medals_by_nation(sport, games, medal)`, `event_series(sport, event_contains, season)`, `athlete_medals(name)`, `repeat_champions(sport, season)`. Install them from `build.sh`.
- Add matching tools in `Toolbox` and in the agent's `TOOLS` and `AGENT_OF`. Calling them goes through `tg.run_query`, so traces show the installed query name and parameters, as in the brief's example (`golds_by_nation`).
- Extend `link_entity` to cover `Athlete` (accent-insensitive, for example Bjørndalen vs Bjorndalen) and `Nation`.
- Athlete vertex key is the plain name, so two different people can merge. Document this, or key by name plus first documented Games or country.

**Done when.** Public questions r2-pub-006, 007, 008, 009 to 012, 013 to 016, 025 to 027, 032, 033, 035 each answer correctly in at most 3 agent steps, with an installed-query name in the trace.

### 2.5 Parse non-Olympic infoboxes into the graph (films, politicians)

**Problem.** Only `Infobox Olympic event` pages are parsed. Questions about directors, budgets, gross, predecessor and successor rely on vector search over text (public r2-pub-005, 017 to 019, 030, 031; hidden r2-009, 015, 027, 031).

**Fix.** Deterministically parse every `[Infobox ...]` block into generic key-value facts attached to the Doc (for example a `Fact(doc_id, key, value)` vertex or a `Doc.infobox` JSON attribute plus a `facts_by_key` query). Add a tool such as `doc_facts(doc_id)` and `find_docs_by_fact(key, value_contains)`. No LLM extraction, no question-specific parsing. Numbers (budget, gross) should be parsed to numeric fields where the format allows, so ratio and threshold questions are exact.

**Done when.** r2-pub-005, 017, 018, 019 and 030 answer correctly, and a missing figure (r2-pub-031) correctly returns `not_in_corpus`.

### 2.6 Add lexical retrieval and fuse with dense

**Problem.** Retrieval is dense-only. Rare names (Tolliver, Dorrington, Nyborg) are exactly where dense search misses.

**Fix.** Add BM25 or SQLite FTS5 over the chunks (zero or minimal dependencies, deterministic). Fuse with the dense ranking using reciprocal rank fusion inside `vector_search` (or a new `search` tool). Keep a flag so the trace shows which retrievers ran.

### 2.7 Move retrieval to TigerGraph-native vector search (numpy as fallback)

**Verified on the user's workspace (Savanna, graph `AgenticOlympicGraph`, tested 2026-12-09 on a throwaway graph that was dropped afterwards):** native vector attributes are supported. A 4-dimension COSINE attribute was added, 3 vectors were upserted, the index reported `Ready_for_query` immediately, and a top-k search returned correct distances. Not yet tested: speed and recall at 18.5k vectors with about 1,536 dimensions, and filtered search combined with graph traversal.

Gotchas found in the test:
- The search result's vertex list is **not sorted by distance** (it came back b, a, c while distances were a=0, c=0.006, b=1). Always sort by the returned `distances` map.
- The vector dimension is fixed when the attribute is created. Decide the embedding model (task 1.1 and 1.3) first, then create the attribute with that dimension. Changing the model later needs a schema change.
- Adding the attribute is a schema change that requires reinstalling queries on `AgenticOlympicGraph`.
- A **stopped Savanna workspace** answers API calls with the web-app HTML page (this is what broke the MCP tools earlier). The preflight in task 5.4 must detect this (non-JSON response) and wake or wait for the workspace.
- TigerGraph stores and searches vectors only. It does not create embeddings. An embedding model is still needed, the **same model for chunks and for question queries**.

**Fix.**
1. In `ingest/schema.gsql` and `ingest/setup_schema.py`, add a vector attribute (for example `emb`) on `Chunk`, with the dimension and metric (COSINE) taken from the configured embedding model. Make `setup_schema.py` idempotent: if the attribute exists with the same dimension, do nothing; if the dimension differs, fail with a clear message.
2. In `ingest/load_graph.py` `build_embeddings`, upsert each chunk's vector into TigerGraph in batches (retry on failure, verify the count afterwards, wait until the index status is `Ready_for_query`). Still write `results/chunk_emb.npy` plus the model and dimension metadata (task 1.3) as the fallback.
3. In `tools/graph_tools.py`, make `vector_search` and `source_records` call TigerGraph vector search through `tg.py` (so each search appears in the trace and the query log as a TigerGraph step with its query name and `rows`). Embed the question with the same model and task type as the chunks. Sort results by distance, convert distance to similarity consistently, and return the same result shape as today.
4. Support filtered search: for `source_records`, restrict to chunks of documents with `is_source_record=1`, using TigerGraph filtering or a short traversal Doc to Chunk, so the local re-ranking step can be removed. Test this on the real data, because filtered search was not covered by the throwaway test.
5. Keep the numpy index as an automatic fallback if TigerGraph vector search errors or is not ready. Record which retriever ran (`tigergraph_vector` or `numpy_fallback`) in the trace step `params`. Never fall back silently.
6. Measure before switching the default: on 50 sample queries (taken from the public questions) compare the top-5 of TigerGraph search against the numpy top-5 (overlap and p50/p95 latency). If native search is much slower or its recall is poor, keep numpy as the default and write the measured reason in the README.

**Done when.** `./build.sh corpus.jsonl` loads all chunk vectors into TigerGraph and reports the count (it must equal the chunk count). A question run shows a TigerGraph vector-search step in the trace and the query log. Disabling TigerGraph vector search falls back to numpy with the retriever recorded. The measurement from item 6 is stored in `docs/`.

A separate vector database (Pinecone, Qdrant, Chroma and so on) is not needed at 18.5k chunks. Do not add one.

---

## 3. P1: source reliability and time (the core of Round 2)

### 3.1 Replace keyword trust tiers in `ingest/source_meta.py`

**Problem.** All 39 `SYN-LA28-S*` records have an empty `source_type`, so `trust_of()` guesses from keywords in the `source` string only. Results are inconsistent. Examples (source text, assigned trust, problem):
- S030 "LA28 Games operations (signed assignment...)" final venue assignment: 0.5, same as draft S037 (0.5) and tourism site S005 (0.5).
- S013 "Fan schedule blog": 0.8, because "schedule" matches before "blog".
- S014 "Local sports bulletin": 0.8.
- S038 "race director (signed operations...)": 0.5.
- S010 "Cycling federation (entry certificate...)": 0.5.
- S028 "LA28 archery operations": 0.5.

This breaks public question r2-pub-043. The July 27 tourism page (0.5) and the signed July 1 assignment (0.5) tie, the tie rule "latest published wins" picks Long Beach Arena, and the correct answer is Carson Velodrome.

The parenthetical hints in the source field ("signed", "certificate", "certified register", "binding", "legacy", "transcribed", "published") carry the signal, and keywords cannot read them.

**Fix.**
- Classify each source record once at ingest with an LLM call (about 39 short calls) using the full source string, title and first lines plus a short generic rubric (official decision or signed or certified record > registration or entry record > published schedule or bulletin > automated or provisional capture > news > blog, fan or email). Store `authority_tier` (ordinal), a one-line `reason`, `source_type` and `effective_time` (when the fact became valid, taken from the text, which may differ from the publication time). Keep it deterministic: temperature 0, results cached in a file committed or regenerated by `build.sh`.
- Alternatively or additionally pass the raw source string to the adjudication model at question time and drop the numeric trust. Do not leave a keyword table as the only mechanism.
- Normalise `published` and `effective_time` to UTC (records mix PDT and CET). Sorting naive strings is wrong across zones.
- Rules for the agent: an official or signed decision outranks scoreboard, news, blog and email whatever their dates. Among equal authority, the latest effective wins. A later publication of older data (recycled draft, blog repeating a provisional result) must not win. If equally authoritative sources disagree and nothing settles it, report both with `partial`.

**Done when.** The regression tests in 3.3 pass.

### 3.2 Link source records to the entities they describe

**Problem.** `source_records()` filters `is_source_record=1` in TigerGraph, then ranks all 39 by vector similarity locally. The 127 LA 2028 event articles (synthetic, not "source records") hold the event record that several public answers rely on, and `source_records` never returns them.

**Fix.**
- Add an `ABOUT` edge (record Doc to Event, and optionally to Athlete) built deterministically by matching the record title or text to Event titles and athlete names. No question text involved.
- `source_records(about)` should return records linked by `ABOUT` for a resolved entity first, then similarity as fallback. It should also return the linked LA 2028 event article for context.

### 3.2b [from second review] Recall of `source_records` and honest `get_chunks`

**Problem.** `source_records(about, k=6)` takes the six most similar chunks and only then sorts them by time. An official decision that ranks seventh by similarity can never influence the answer, even when it is the decisive document. Separately, `get_chunks` silently falls back to the local copy of the text when the TigerGraph read returns nothing, and the trace still looks like a successful TigerGraph read.

**Fix.**
- Gather candidates in this order: records linked by `ABOUT` edges to the resolved event or athlete (task 3.2), then records matching exact names, dates and ids (lexical search, task 2.6), then similarity. Return **all** linked records for the candidate fact (they are few), then rank or order them. Do not cut at a fixed `k` before ordering.
- Return retrieval diagnostics with each record (why it was selected: linked, lexical, or similarity, and its score) so the trace shows candidate coverage.
- When `get_chunks` uses the local fallback, mark that in the result and in the trace step `params` (for example `source: "local_fallback"`). It must not look like a TigerGraph read.

**Done when.** A conflict fixture where the decisive record has low semantic similarity to the question still returns both the provisional and the decisive records, and the diagnostics say why each was chosen.

### 3.3 Add regression tests for source handling (no network)

Add tests that run on fixtures of the real synthetic records and assert:
- The omnium venue (r2-pub-042 to 044): Carson Velodrome, planned Long Beach Arena, and the recycled July 27 directory entry does not win.
- The 100 m bronze (r2-pub-039 to 041): provisional bronze Bouchardy on the scoreboard, official bronze Sipho Asante-Mensah effective 23 July 2028 22:15 PDT, the July 24 blog does not supersede it.
- Registrations vs starters (r2-pub-045 to 047): 42 registered vs 40 competitors.
- Unverified claims (r2-pub-048 to 050): two rival unverified pause durations, `partial`, no official duration, and "no log entry" is not proof of no pause.

These can be unit tests on the tier assignment and tool output, plus end-to-end checks on the public set once the system runs.

### 3.4 [from second review] Typed claims with provenance in the graph (do after 3.1 to 3.3)

**Problem.** The graph holds event attributes and document text, but no explicit `claim -> source -> time` structure. Reconciling conflicts depends entirely on the prompt and a scalar trust score.

**Fix.**
- Add a `Claim` vertex (subject, predicate, value, event or valid time, publication time, source `doc_id`, authority tier, provisional or final flag) and edges `CLAIM_FROM` (to the source Doc), `SUPERSEDES` and `DISPUTES` (Claim to Claim).
- Cover the disputed facts that Round 2 uses most: medal result, scheduled versus actual venue, start time, registered versus competing counts, disciplinary decisions, and incident duration. Build them deterministically where possible. For the 39 fixed source records, a reviewed manifest keyed by document id (never by question id) is acceptable, with the manifest committed.
- Keep the full text for "why" questions.
- Add a tool such as `claims_about(entity)` that returns the claims with their chain of supersession, so the agent reads a reconciled structure from TigerGraph.

**Done when.** At least one provisional-result-to-official-decision chain (the 100 m bronze) and one scheduled-venue-to-actual-venue chain (the omnium) can be retrieved from TigerGraph with their supporting `doc_id`s.

---

## 4. P1: evidence and citations

### 4.1 Restrict citations to documents actually read

**Problem.** `Toolbox.verify_docs` only checks that a `doc_id` exists. The model can cite any real document it never saw.

**Fix.** In `agentic.run`, keep the set of doc_ids that appeared in tool results this run (`read`, extended to every tool that returns doc_ids). Keep a cited id only if it is in that set and exists in TigerGraph. For aggregation answers, add the supporting event doc_ids automatically from the tool result instead of relying on the model. Do not cite a pile of unrelated events.

### 4.2 Require support for `answered`

If `status == "answered"` and no valid citation remains, downgrade to `partial` (or ask the model to repair once). `not_in_corpus` keeps an empty citation list unless a document positively establishes the absence.

### 4.4 [from second review] Claim-level evidence ledger and citation checker

**Fix.**
- Build a ledger during the run: each final atomic claim maps to the passage, graph row or aggregate result that supports it, with its `doc_id`s. For counts and aggregates, record the query result and the contributing event ids.
- Add a citation checker that rejects: an invented id, an existing but unrelated id (not in the read set and not supporting a claim), and an existing id whose text contradicts the claim (use the adjudication model on the cited passage, only for source-record questions or when the ledger is thin).
- The fallback "first five documents read" in `agentic.run` must go. Citations come only from the ledger.

**Done when.** Tests show an invented id, an unrelated existing id and a contradicting existing id all fail validation, and a supported multi-document answer passes.

### 4.3 Make TigerGraph answering real, not incidental

**Problem.** `verify_citations` always calls TigerGraph, so every trace has a TigerGraph step even for answers made purely from vector search.

**Fix.** Keep `verify_citations`, but make sure the substantive evidence steps (event lookup, installed queries, source records, doc facts) are the TigerGraph work. Report `answers_with_tigergraph_step` in the README only with this honest meaning. Do not add fake TigerGraph steps.

---

## 5. P1: traces, logs, metrics, repeatability

### 5.1 One trace step per TigerGraph call

**Problem.** A tool step with many TigerGraph calls (for example `include_medals`) is stored as one step with a combined `query` string like "13 calls: ...". The brief wants the installed query name or the REST call per TigerGraph step, matchable to the query log.

**Fix.** Make `trace_ctx.note_tg` create (or update) one step per TigerGraph call, with its own `query`, `params`, `rows`, `ms` and `ts`. The query log already has one line per call, so keep the same qid, step number and timestamp in both. `params` must be set for TigerGraph steps.

### 5.2 Token and time accounting

- Count tokens from failed attempts and retries in `run_questions.answer()` too. Currently the first failed attempt's tokens vanish, and a double failure records 0.
- Embedding tokens: if the API gives no usage, count tokens yourself and state it in the README. Do not silently record 0.
- Check that the sums still hold: LLM step tokens equal the answer totals, and step `ms` roughly equals `latency_ms`.
- Latency is measured while several questions run in parallel (`--workers`). Use `WORKERS=1` for the submission runs, or document the contention.
- **[from second review] Bug:** `metrics.py` sets `total_run_time_s = sum(latencies)/1000`. With parallel workers that is not wall time. Measure whole-run wall time in `run_questions.py`, write it to a run manifest, and have `metrics.py` read it. Keep per-question latency as is.
- Record in a run manifest the model IDs, price assumptions with date, corpus hash and settings. `run.sh` only refreshes `metrics.json` when the answer files have fixed names in the repo root: make this explicit or parameterise it.

### 5.2b [from second review] Trace failed attempts, and never turn a system failure into an answer

**Problem.**
- `tg.py` `_logged` records a TigerGraph call only after it succeeds. Failed calls and retries leave no trace and no query-log line. `llm.py` times only the final successful model call, not failed attempts or retry waits.
- After two failures, `run_questions.answer()` writes `status: "partial"` with a null answer, 0 tokens and an empty trace. That is indistinguishable from an honest `partial` and undercounts the work done.

**Fix.**
- Record every attempt (TigerGraph and model): the error category, elapsed time and retry wait, each as part of the question's trace and, for TigerGraph, in the query log. Keep the required step fields.
- In `run_questions.py`, keep the traces of failed attempts. If a question still fails, write it with an explicit `error` field and make the run exit non-zero and report the failed qids. Do not write a valid-looking `partial`/`not_in_corpus` for a system failure. Rerun failed questions through the same system and settings before submission.

**Done when.** A forced TigerGraph error and a forced model retry show up in the question trace with non-zero durations, and the query log reconciles with the trace. An induced provider outage is reported as a failure, not counted as an answer.

### 5.3 Wire accuracy into `metrics.py`

Have `eval/judge_round2.py` write its accuracy and method to a file that `run.sh` or `metrics.py` reads, instead of a hand-typed argument.
- Use a judge model different from (and no weaker than) the system model.
- Score per fact with recall and precision (partial credit, wrong extra items penalised), not a single yes/no.
- Do not swallow errors (`except: correct=False`). Count and report judge failures.
- **[from second review] Bug:** `grade()` in `eval/judge_round2.py` sets `correct=None` when the reference `answer` is `None`, and those rows are then dropped from the accuracy denominator. That removes all 4 `not_in_corpus` public questions from the score. Grade the reference `status` separately: when the reference status is `not_in_corpus`, only a `not_in_corpus` answer is correct, and that case must count. All 50 public questions must receive a scored record.
- Compare normalised atomic facts (list items, numbers, temporal qualifiers) with precision and recall. Score the `partial` cases for both the supported content and the stated gap. Check citations against the reference supporting documents. Report accuracy by question style and failure reason, not only one percentage. Record the actual method in `metrics.json`, and keep a small manual adjudication set for semantic cases.

### 5.4 Reproducibility on the judging call

- Temperature 0, fixed seed, exact model version, and a README note that residual nondeterminism is possible.
- Add a preflight step to `run.sh` that checks the TigerGraph connection and wakes a suspended Savanna workspace (Round 1 had a wake call in the live service, Round 2 has none).
- `.env.example` must list exactly the keys used (remove leftover demo variables `IP_HOURLY_CAP`, `DAY_CAP`, `QUOTA_SALT`, `TG_WORKGROUP`, `TG_WORKSPACE` unless used).
- Provide a cross-platform entry point (for example `python -m medalmind build|run`) in addition to the bash scripts, and note Git Bash or WSL on Windows.
- Optional: a Dockerfile for one-command setup.
- After all fixes, do a clean-clone run: venv, install from lock, `./build.sh corpus.jsonl`, both `./run.sh` commands, `metrics.json`, `graph_counts.json`. Then create the git tag on the code that produced the answer files.

### 5.4b [from second review] Versioned, isolated builds

**Problem.** `ingest/load_graph.py` upserts into an existing graph and never deletes old data, so a rebuild from a changed corpus leaves stale documents behind. The numpy index is stored apart from the chunk metadata, so a stale index can be paired with new chunks. (Task 1.3 covers model and dimension only.)

**Fix.**
- For a full build, either use a fresh graph or delete and reconcile the old data first (a `--rebuild` flag that clears the graph, with a confirmation guard for the live graph).
- Write a build manifest (`results/build_manifest.json`): corpus hash, document and chunk counts, embedding model and dimension, schema version, code revision. `Toolbox.__init__` must validate it against the corpus and the configured model before answering, and fail with a clear message on mismatch.
- Make embedding batches transactional (task 1.2).

**Done when.** Rebuilding the same corpus gives identical counts and index shape. Changing the corpus invalidates the old index and the loader says so.

### 5.5 Submission artefacts checklist

`answers_public.jsonl`, `answers_hidden.jsonl`, `metrics.json` (public accuracy from your judge, hidden accuracy `null`, every other number recomputed from the answer files), git tag, TigerGraph query logs from both runs (`logs/answers_*.tg_query_log.jsonl`), `graph_counts.json` regenerated after the final build.

---

## 6. P2: efficiency

- The conversation re-sends a long system prompt and all tool schemas every turn. Shorten the prompt. Use provider prompt caching or cached content where available.
- Compact tool outputs (tables or one line per row, no repeated keys).
- Parallelise or replace the per-event medal lookups (task 2.4).
- Two-tier models: a cheap model for orchestration and tool selection, and a stronger model for a single adjudicate-and-answer call only when source records or conflicts were involved. Most structured lookups never trigger it. Use the same configuration for the public and hidden runs.
- Skip `check_evidence` unless needed, and set step budgets sensibly.
- Report tokens, latency and cost per question in the README with the measured numbers.

---

## 7. P2: the RAG, GraphRAG and adaptive pipelines are not Round 2-ready

Only `pipelines/agentic.py` is used by `run_questions.py` and `run.sh`. The others are Round 1 code:

| Requirement | rag | graphrag | adaptive |
|---|---|---|---|
| Round 2 answer line | no (`answer`, `raw_answer`, `llm_input_tokens`, `seconds`) | no | no |
| `status` including `not_in_corpus` | no; the prompt says "give your best supported answer", the invention behaviour that scores 0 | no | agentic route only |
| Spec trace written live | no; one reconstructed step without tokens or timing | no; reconstructed, and `get_event` calls per seed are not recorded | no; extra "Router" step in the old format |
| TigerGraph step in the trace | none; embedding is local | present but not in spec format | depends on route |
| Source awareness | none | none | none |
| Citations | every retrieved doc is cited | every seed and up to 60 table events are cited | inherited |
| Works with current `llm.py` | no | no | no |

Other problems: `graphrag.py` links only Sport and Games, stuffs a 60-row table, uses a 0.9 link threshold (Round 1 tuning); `adaptive.py` has a Round 1 router prompt, and routing to RAG would be harmful on source-conflict questions. `eval/run.py` reads `../hackathon-resources/questions/eval_{split}.jsonl` (Round 1) and writes Round 1 result files.

**Option A (do first, required for a clean submission):**
- Move `rag.py`, `graphrag.py`, `adaptive.py`, `eval/run.py`, `eval/judge.py`, `eval/analyze.py`, `eval/package.py` and the Round 1 `results/*.jsonl` into `baselines/` or `archive/round1/`, and label them as Round 1 baselines.
- Make sure nothing in the submission path imports them, and that none of them writes `answers_*.jsonl`.
- Delete `adaptive.py` unless it is Round 2-compliant (Round 1 showed it did not help).

**Option B (only after the agent works end to end, for the demo):** make RAG and GraphRAG Round 2-compliant to give a fair side-by-side on the 50 public questions.
1. Factor a shared answer-line builder and runner (use `trace_ctx` for live steps, the same `KEYS`, the same retry accounting, the same model and settings).
2. Both return structured JSON (`status`, `answer`, `explanation`, `doc_ids`) and their prompts allow `not_in_corpus` and `partial`, and tell the model to weigh source type and time.
3. Give both a real TigerGraph step: RAG uses the TigerGraph vector search or at least a TigerGraph citation check; GraphRAG uses `source_records` and the entity queries.
4. Cite only documents actually used in the prompt.
5. Keep GraphRAG's recipe fixed (no planning), because that is the comparison.

Never mix baseline outputs into the submitted answer files.

---

## 8. P2: repository and documentation hygiene

- README: remove the stale "Not built: the Round 2 capabilities" line and any OpenAI-only statements, remove the instruction that `hackathon-resources/` must sit next to the repo, and keep Round 1 tables only as history. Describe the Round 2 architecture: how documents become graph data, the tools (with the installed query names), how the agent decides what to do next, the source-authority rules, honesty rules, models used and why, and measured tokens, latency and cost.
- Update `docs/architecture.md`, `.png` and `.svg` to the Round 2 design. Also update `docs/slides_outline.md`, `docs/demo_script.md` and the slides: they still mention `gpt-4o-mini`, `text-embedding-3-small`, Round 1 counts and contradictory statements about whether Round 2 capabilities are built.
- Add tests (pytest, no network) for source metadata, complete aggregations, conflict handling, the five status outcomes (task 2.1b), trace reconciliation (including failed attempts), and the artefact contract. In the other reviewer's environment the smoke test stopped at `ModuleNotFoundError: numpy`: the setup instructions must install everything the tests need.
- `ingest/parse_infobox.py` `CORPUS` still points to `../../hackathon-resources/corpus/corpus.jsonl`. Change the default to `corpus.jsonl` in the repo root (or require the path).
- Move Round 1 `results/*.jsonl` and `results/archive/` out of the Round 2 working tree (or label them clearly), so they cannot be mistaken for Round 2 evidence.
- Remove or archive items not needed for Round 2: `dashboard/`, `deck/` (Node), `docs/MedalMindAgent_Hackathon.pptx`, `docs/social_post.md`, `tiktoken` use, `NO_TIKTOKEN`.
- Decide on untracked files: commit `corpus.jsonl`, `questions_*.jsonl` if allowed; ignore `build.log`, `embed.log`; keep `graph_counts.json` only if regenerated by the final build. Keep `.env` git-ignored (it is).
- Add `pytest` tests for the items in sections 1 to 5, and run them in the smoke test.

---

## Acceptance checklist (run before tagging)

- [ ] `pip install -r requirements.lock` in a clean venv works on the pinned Python.
- [ ] `./build.sh corpus.jsonl` completes: schema, loading, installed queries, embeddings, `graph_counts.json`.
- [ ] `./run.sh questions_public.jsonl answers_public.jsonl` and the hidden equivalent complete with 50 answers each and no `error` fields.
- [ ] Token sums, step time sums, query-log to trace matches all hold for both files (test in the smoke test).
- [ ] Public accuracy is measured by `eval/judge_round2.py` and written to `metrics.json`. Hidden accuracy is `null`.
- [ ] The four public `not_in_corpus` questions return `not_in_corpus` (null answer), the two `partial` return `partial`.
- [ ] r2-pub-043 returns Carson Velodrome. r2-pub-041 and 047 explain authority correctly.
- [ ] No regexes or branches on question wording, no qids, no answers anywhere in the code (grep for it).
- [ ] No baseline code or Round 1 results in the submission path.
- [ ] README describes the real Round 2 architecture and the measured efficiency numbers.
- [ ] All 50 public questions are scored, including the 4 `not_in_corpus` and 2 `partial` references (task 5.3).
- [ ] `status` is enforced by the finalisation gate, and a system failure is never written as an answer (tasks 2.1b, 5.2b).
- [ ] Failed TigerGraph and model attempts appear in traces and the query log.
- [ ] `metrics.json` run time is wall-clock, and cost uses the real model prices with a dated assumption.
- [ ] The build manifest matches the corpus, model and dimension, and a rebuild leaves no stale data (task 5.4b).
- [ ] Native vector search is loaded and measured against numpy, with the retriever recorded in the trace (task 2.7).
- [ ] Git tag created on the commit that produced both answer files.
