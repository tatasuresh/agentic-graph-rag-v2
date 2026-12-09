# Vector search: TigerGraph native vs numpy (measured)

50 public questions, k=5, 18555 chunks, 768 dimensions, cosine. The query embedding is shared; times are the search call only.

| | TigerGraph `vectorSearch` (HNSW, REST round trip) | numpy brute force (in process) |
|---|---|---|
| p50 latency | 1166 ms | 6.4 ms |
| p95 latency | 1241 ms | 14.1 ms |

Top-5 overlap with the exact numpy ranking: mean 0.988, min 0.80. Same top-1 chunk in 50/50 questions.

Recall is not the issue (mean top-5 overlap 0.988, identical top-1 on every question). Latency is: the TigerGraph call costs about
1.2 s per search against a few ms in process, mostly the network round trip to Savanna. A typical question makes one to three searches.

Decision: native search stays the default, because the brief requires TigerGraph to be queried when answering and this makes the
retrieval step a real, logged TigerGraph step. `VECTOR_BACKEND=numpy` switches to the local index when latency matters more.
Either way each search records its retriever (`tigergraph_vector`, `numpy_fallback`) in the trace step params, and a failed
TigerGraph search falls back to numpy with the reason recorded, never silently. Revisit if the efficiency score matters more than this.
