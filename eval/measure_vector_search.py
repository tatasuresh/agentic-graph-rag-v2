"""Measure TigerGraph native vector search against the local numpy index on the public questions (task 2.7, item 6).

  python -m eval.measure_vector_search questions_public.jsonl docs/vector_search_measurement.md
Reports top-5 overlap and p50/p95 latency of the search itself (the query embedding is computed once and shared)."""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import llm  # noqa: E402
import tg  # noqa: E402
from tools.graph_tools import Toolbox  # noqa: E402


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))]


def main(qpath, outpath, k=5):
    qs = [json.loads(l)["question"] for l in open(qpath, encoding="utf-8") if l.strip()]
    tb = Toolbox()
    vecs = llm.embed(qs)
    rows, t_tg, t_np, overlaps, top1 = [], [], [], [], 0
    for q, v in zip(qs, vecs):
        t = time.perf_counter()
        res = tg.run_query("chunk_vector_search", body={"qv": [float(x) for x in v], "k": k})
        t_tg.append((time.perf_counter() - t) * 1000)
        dist = next(r["distances"] for r in res if "distances" in r)
        a = [c for c, _ in sorted(dist.items(), key=lambda x: x[1])][:k]
        t = time.perf_counter()
        qq = np.asarray(v, dtype=np.float32)
        qq /= np.linalg.norm(qq) + 1e-9
        idx = np.argsort(-(tb.emb @ qq))[:k]
        t_np.append((time.perf_counter() - t) * 1000)
        b = [tb.chunks[i]["chunk_id"] for i in idx]
        overlaps.append(len(set(a) & set(b)) / k)
        top1 += a[0] == b[0]
    md = f"""# Vector search: TigerGraph native vs numpy (measured)

{len(qs)} public questions, k={k}, {len(tb.chunks)} chunks, {tb.emb.shape[1]} dimensions, cosine. The query embedding is shared; times are the search call only.

| | TigerGraph `vectorSearch` (HNSW, REST round trip) | numpy brute force (in process) |
|---|---|---|
| p50 latency | {statistics.median(t_tg):.0f} ms | {statistics.median(t_np):.1f} ms |
| p95 latency | {pct(t_tg, 95):.0f} ms | {pct(t_np, 95):.1f} ms |

Top-{k} overlap with the exact numpy ranking: mean {statistics.mean(overlaps):.3f}, min {min(overlaps):.2f}. Same top-1 chunk in {top1}/{len(qs)} questions.

The numpy search is faster in process (no network), so the choice is about the brief: TigerGraph has to be queried when answering.
Native search is used by default and every search records its retriever in the trace; numpy is the automatic, recorded fallback.
"""
    Path(outpath).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
