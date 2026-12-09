# Architecture (Round 2)

```mermaid
flowchart LR
  C[corpus.jsonl] --> P[ingest: infobox parser, source classifier, claim builder]
  P --> G[(TigerGraph Savanna<br/>Doc Chunk+vector Event Games Sport Venue Athlete Nation Fact Claim)]
  Q[question] --> O[Orchestrator LLM<br/>function calling, max 10 steps]
  O -->|tool call| T[Tools: EntityLinker, Aggregator, GraphTraverser,<br/>FactFinder, Retriever, SourceInspector, EvidenceEvaluator]
  T -->|installed GSQL queries, REST, vector search| G
  T -->|result| O
  O -->|finish| E[Evidence gate -> citation ledger and checker -> verify_citations]
  E --> A[answer line + trace]
  T -. every TigerGraph call .-> L[logs/answers_*.tg_query_log.jsonl]
  A -. same qid, step number, timestamp .-> L
```

Claims: `Claim -CLAIM_FROM-> Doc`, `Claim -CLAIM_ABOUT-> Event`, `Claim -SUPERSEDES-> Claim` (directed), `Claim -DISPUTES- Claim`;
source records link to what they describe with `Doc -ABOUT-> Event` and `Doc -ABOUT_ATHLETE-> Athlete`.
See the README for the tools, authority tiers and honesty rules.
