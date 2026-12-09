# MedalMindAgent, Round 2

An agent that answers questions about Olympic Games, film and politician infoboxes, and fictional Los Angeles 2028
source records, over a corpus where facts evolve, conflict or are missing. It queries a **TigerGraph Savanna** graph to
find the answer, weighs sources by authority and time, and says `partial` or `not_in_corpus` instead of inventing.

Models: Google Gemini through the `google-genai` SDK (chat `gemini-3.5-flash`, embeddings `gemini-embedding-001`, 768
dimensions; see `.env.example`). Round 1 (OpenAI models, RAG / GraphRAG / adaptive baselines) is kept for history in
[`archive/round1/`](archive/round1/README.md) and is not part of this submission.

## Run it

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.lock     # .venv/bin on Linux/macOS; Python from .python-version
cp .env.example .env            # Gemini key, prices, TigerGraph Savanna host / user / password / graph
./build.sh corpus.jsonl         # preflight, schema, queries, classify sources, load graph, embeddings, manifest, graph_counts.json
./run.sh questions_public.jsonl answers_public.jsonl
./run.sh questions_hidden.jsonl answers_hidden.jsonl      # also writes metrics.json once both answer files exist
python -m eval.judge_round2 questions_public.jsonl answers_public.jsonl   # writes answers_public.accuracy.json, read by metrics.py
```

Windows without Git Bash or WSL: `python -m medalmind build corpus.jsonl` and `python -m medalmind run questions.jsonl answers.jsonl`
do the same. Tests (no network, no TigerGraph): `pip install -r requirements-dev.txt && python -m pytest tests -q`, and
`python tests/smoke_test.py` for the answer contract end to end with faked services.

`./run.sh` first runs `preflight.py` (configuration present, TigerGraph answering; it wakes a suspended Savanna workspace when
`TG_WORKGROUP` and `TG_WORKSPACE` are set). It exits 1 if any question hit a system error (a provider or TigerGraph outage);
those lines are written with `status: "error"` and an `error` field, never as an answer. Fix the cause and run
`./run.sh ... --rerun-failed`, which re-answers only those lines with the same system and settings.

**Outputs.** `answers_*.jsonl` (one line per question: `qid, status, answer, explanation, citations, input_tokens,
output_tokens, latency_ms, trace`), `answers_*.jsonl.manifest.json` (wall-clock time, workers, models, dated prices, corpus
hash, code revision), `logs/answers_*.tg_query_log.jsonl` (one line per TigerGraph call), `metrics.json`,
`graph_counts.json`, `results/build_manifest.json`.

## How a question is answered

```
corpus.jsonl ──> ingest ──> TigerGraph  Doc, Chunk(+768-d vector), Event, Games, Sport, Venue, Athlete, Nation, Fact, Claim
                                          edges: HAS_CHUNK IS_EVENT IN_GAMES IN_SPORT HELD_AT MEDAL MEDAL_NATION MEDAL_OF
                                                 PREV_GAMES PREV_EDITION HAS_FACT ABOUT ABOUT_ATHLETE CLAIM_FROM CLAIM_ABOUT
                                                 SUPERSEDES DISPUTES
question ──> orchestrator LLM (function calling, max 10 steps) ──> tools ──> TigerGraph
                  ▲                                                  │
                  └──────────────── tool results ◄───────────────────┘
             finish(status, answer, explanation, doc_ids, found_facts, missing_facts, conflicts)
                  └─> evidence gate ─> citation checker ─> verify_citations (TigerGraph) ─> answer line + trace
```

**Documents become graph data deterministically where possible.** Olympic infoboxes become typed `Event` vertices with
`MEDAL` edges (no LLM); other infoboxes become `Fact` vertices. For the 39 LA 2028 source records a classifier LLM
(temperature 0, `ingest/source_classify.py`) assigns an authority tier and extracts typed claims; its result is committed
in `ingest/source_manifest.json` (keyed by a hash of the rubric and text), so a rebuild costs nothing and is reproducible.

**Tools** (owned by named agents; each runs TigerGraph work):

| Agent | Tool | TigerGraph |
|---|---|---|
| EntityLinker | `link_entity` | vertex lookups |
| Aggregator | `find_events`, `medals_by_nation`, `event_series`, `repeat_champions` | installed queries `events_filter`, `medals_by_nation`, `event_series`, `repeat_champions` |
| GraphTraverser | `athlete_medals`, `get_event`, `previous_games` | `athlete_medals`, edge traversals |
| FactFinder | `doc_facts`, `find_docs_by_fact` | `doc_facts`, `find_docs_by_fact` |
| Retriever | `vector_search`, `get_chunks` | native vector search `chunk_vector_search` fused with BM25 (numpy fallback, always recorded in the trace) |
| SourceInspector | `source_records`, `claims_about` | `source_docs_about`, `source_chunk_vector_search`, `claims_about` |
| EvidenceEvaluator | `check_evidence` | none (LLM) |

**Source authority.** Each source record has a tier (1 official, signed or certified; 2 registration or entry; 3 published
schedule or bulletin; 4 automated, provisional or draft; 5 news; 6 blog, fan, email or third party), a UTC effective time and
typed claims (subject, predicate, slot, value, kind). `Claim` vertices are linked `SUPERSEDES` (a final claim from a more
authoritative source, or a later one at equal authority) or `DISPUTES` (equal authority, equal or unknown time, different
value). The agent is told to prefer the surviving claim, to report disputes as `partial`, and to keep scheduled versus
actual and at-Games versus current separate. Times in other time zones are normalised to UTC in code.

**Honesty rules, enforced in code, not trusted from the model** (`pipelines/agentic.py`, `pipelines/evidence.py`):
`not_in_corpus` needs a TigerGraph lookup and a text search in the trace; `partial` needs a stated gap or conflict;
`answered` needs a citation. A rejected `finish` is returned to the agent with the reason (at most twice). Citations come only
from a claim-level ledger: an id must have appeared in a tool result of this run, must share content with the claim it
supports, and must not be contradicted by its passage (an adjudication call, made only for source-record questions or a thin
ledger); then it is verified as a `Doc` vertex in TigerGraph. For an aggregate answer with no supported citation, up to five
contributing rows of the aggregate result are cited.

**No question-specific logic.** The question text only goes to the LLM: no regex on its wording, no question ids, no stored
answers (`tests/test_hygiene.py` checks the code for qids and regexes applied to the question).

## Trace, query log and metrics

One trace step per orchestrator turn and per tool call; every TigerGraph call is its own step (`tigergraph: true`, `query`,
`params`, `rows`, `ms`, `ts`, `parent_step`) and has a line with the same qid, step number and timestamp in the query log.
Failed TigerGraph calls and model attempts are recorded too (`error`, `retry_wait_ms`, `attempts`); a question retried after a
system error keeps the tokens and time of the failed attempt, with the wait as its own step. `reconcile.py` checks that
tokens, step times and the query log agree, and `metrics.py` reports the result as `trace_checks`.

`answers_with_tigergraph_step` counts any answer with a TigerGraph call; `answers_with_substantive_tigergraph_step` counts
answers where TigerGraph did lookup, query or source work and not only the final `verify_citations` check. Quote the second.

**Accuracy.** `eval/judge_round2.py` scores all public questions per fact (recall and precision, status checked in code,
the gap checked for `partial`, citations against the reference documents) and reports accuracy by question style and failure
reason. Set `JUDGE_MODEL` to a model other than the system model (a `claude-*` model uses the Anthropic API and `ANTHROPIC_API_KEY`; judging only, never answering); if unset the report says the judge is not independent.
Reviewed overrides go in `eval/manual_adjudication.json`. Hidden accuracy is `null`.

## Measured results

The two submitted runs (`answers_public.jsonl`, `answers_hidden.jsonl`), one worker, same settings (the hidden run predates a fix to `--rerun-failed`, a path neither run used); every figure below is
recomputed from the answer files by `metrics.py` and written to `metrics.json`.

| | Public (50) | Hidden (50) |
|---|---|---|
| Accuracy | **90.0%** (45/50, see below) | scored by the organisers |
| Statuses answered / partial / not_in_corpus | 45 / 1 / 4 | 44 / 1 / 5 |
| Tokens per question (input + output) | 24.7k (1.18M + 0.05M in total) | 32.7k (1.57M + 0.07M in total) |
| LLM calls, TigerGraph calls, trace steps per question | 5.0, 6.9, 17.7 | 5.5, 7.8, 19.5 |
| Latency mean / p50 / p95 | 14.7 s / 13.6 s / 29.8 s | 19.0 s / 16.2 s / 36.9 s |
| Wall-clock time of the run | 737 s | 952 s |
| Cost (chat and embedding tokens at the prices below) | USD 1.08 | USD 1.42 |
| Prompt tokens served from the provider's implicit cache | 386k | 629k |
| Answers with a substantive TigerGraph step | 50 | 50 |

Prices: USD 0.75 per million input tokens, 3.75 per million output tokens, 0.15 per million embedding tokens, as configured in
`.env` and dated 2026-12-10 (`PRICE_AS_OF`). The date was added to the metrics and run manifests after the runs; the prices
themselves are the ones the runs used. Embedding tokens are estimated (about 4 characters per token) because the embedding API
reports no usage. Cached tokens are counted in the input totals and are not discounted in the cost.

**How the public accuracy was measured.** `eval/judge_round2.py`, with `claude-opus-5-5` (Anthropic, a different provider from the
system) judging per fact: the status is compared in code, the reference answer is split into atomic facts, and the answer must
have recall and precision 1 (and, for `partial`, state the missing part). All 50 questions are scored. The five misses:
r2-pub-013 adds team medals the reference lacks; r2-pub-040, 041 and 045 omit a detail the reference includes (nationality, a
date, the nations count); r2-pub-048 returns `answered` where the reference is `partial`. Across three runs of near-identical code
the score was 94%, 94% and 90%: model output and the judge both vary, so treat the figure as about 90 to 94%. Details by question
style and failure reason are in `answers_public.accuracy.json` and `metrics.json`.

## Reproducibility and limits

- Temperature 0 and a fixed seed (`LLM_SEED`), exact model names in the run manifest. Model output can still vary slightly
  between calls; the committed classification manifest removes the largest source of variation (graph content).
- `results/build_manifest.json` records the corpus hash, counts, embedding model and dimension, schema version and code
  revision; the agent refuses to answer if it does not match (a changed corpus, another model, a stale index). To rebuild from a
  changed corpus without stale data: `python -m ingest.load_graph --rebuild --confirm-graph <graph name> --corpus corpus.jsonl`
  (deletes all graph data).
- Claim extraction by the classifier is noisy for some records (a few mis-typed predicates); a source record that names no
  sport and shares a venue with several events stays unlinked.
- Team medals are stored under combined names, so questions that mix individual and team medals can over- or under-count.

Corpus text is derived from English Wikipedia (CC BY-SA 4.0); the Los Angeles 2028 records are synthetic.
