"""Builds metrics.json from the two answer files (submission item 3).
Usage: python3 metrics.py answers_public.jsonl answers_hidden.jsonl [public_accuracy_pct] [accuracy_method]
Accuracy is read from <answers_public>.accuracy.json (written by eval/judge_round2.py); an explicit number overrides it.
Run time is the wall-clock time of the whole run, from <answers>.manifest.json (written by run_questions.py).
The consistency checks of reconcile.py (tokens, step times, query log) are run and reported in "trace_checks".
Cost = (input_tokens * PRICE_IN_PER_M + output_tokens * PRICE_OUT_PER_M) / 1e6 for the prices in .env (USD per million
tokens). Embedding tokens are part of input_tokens; set PRICE_EMBED_PER_M to price them separately. Prices are required."""
import json, os, sys, statistics
import reconcile
from dotenv import load_dotenv

load_dotenv()


def prices():
    miss = [k for k in ("PRICE_IN_PER_M", "PRICE_OUT_PER_M") if not os.environ.get(k)]
    if miss:
        raise SystemExit(f"{' and '.join(miss)} not set in .env: cost must use the real prices of the configured model.")
    pin, pout = float(os.environ["PRICE_IN_PER_M"]), float(os.environ["PRICE_OUT_PER_M"])
    return pin, pout, float(os.environ.get("PRICE_EMBED_PER_M") or pin)


def pct(xs, p):
    xs = sorted(xs); k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))

def _json(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def summarise(path, accuracy=None, method=None, detail=None):
    path = str(path)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    man = _json(path + ".manifest.json")
    log = os.path.join("logs", os.path.basename(path)[:-len(".jsonl")] + ".tg_query_log.jsonl")
    problems = reconcile.check_all(rows, reconcile.load(log) if os.path.exists(log) else None)
    n = len(rows)
    tin = sum(r["input_tokens"] for r in rows); tout = sum(r["output_tokens"] for r in rows)
    lat = [r["latency_ms"] for r in rows]
    llm = [sum(s.get("llm_calls", 0) for s in r["trace"]) for r in rows]
    tg = [sum(1 for s in r["trace"] if s.get("tigergraph")) for r in rows]
    pin, pout, pemb = prices()
    emb = sum(s.get("embed_tokens", 0) for r in rows for s in r["trace"])
    out = {"questions": n, "accuracy_pct": accuracy}
    if method: out["accuracy_method"] = method
    if detail: out["accuracy_detail"] = detail
    out.update({
        "status_counts": {k: sum(r["status"] == k for r in rows) for k in ("answered", "partial", "not_in_corpus")},
        "not_in_corpus_answers": sum(r["status"] == "not_in_corpus" for r in rows),
        "system_errors": sum(1 for r in rows if r.get("error")),
        "input_tokens_total": tin, "output_tokens_total": tout,
        "tokens_per_question_avg": round((tin + tout) / n),
        "latency_ms_avg": round(statistics.mean(lat)), "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95),
        "llm_calls_per_question_avg": round(statistics.mean(llm), 2),
        "tigergraph_queries_per_question_avg": round(statistics.mean(tg), 2),
        "trace_steps_per_question_avg": round(statistics.mean(len(r["trace"]) for r in rows), 2),
        "answers_with_tigergraph_step": sum(t > 0 for t in tg),
        # honest meaning: TigerGraph did substantive work (lookup, installed query, source records), not only verify_citations
        "answers_with_substantive_tigergraph_step": sum(
            any(s.get("tigergraph") and s["tool"] != "verify_citations" for s in r["trace"]) for r in rows),
        "answers_with_citations": sum(1 for r in rows if r["citations"]),
        "total_run_time_s": man["wall_clock_s"] if man else None,
        "total_run_time_source": "wall clock of the whole run (run manifest)" if man else "missing: no run manifest next to the answers",
        "sum_of_question_latencies_s": round(sum(lat) / 1000),
        "workers": man["workers"] if man else None,
        "failed_questions": [r["qid"] for r in rows if r.get("error")],
        "trace_checks": {"ok": not problems, "query_log_checked": os.path.exists(log), "problems": problems[:20]},
        "run": man,
        "embed_tokens_total": emb,
        "cached_input_tokens_total": sum(s.get("cached_tokens", 0) for r in rows for s in r["trace"]),
        "cost_usd_total": round((tin - emb) / 1e6 * pin + emb / 1e6 * pemb + tout / 1e6 * pout, 4),
        "price_usd_per_m_tokens": {"input": pin, "output": pout, "embedding": pemb, "as_of": os.environ.get("PRICE_AS_OF") or "unspecified"}})
    return out

if __name__ == "__main__":
    pub, hid = sys.argv[1], sys.argv[2]
    acc = float(sys.argv[3]) if len(sys.argv) > 3 else None
    method = sys.argv[4] if len(sys.argv) > 4 else None
    detail = None
    j = _json(pub[:-len(".jsonl")] + ".accuracy.json")
    if j and acc is None:
        acc, method, detail = j["accuracy_pct"], j["method"], {k: v for k, v in j.items() if k not in ("accuracy_pct", "method")}
    json.dump({"public": summarise(pub, acc, method, detail), "hidden": summarise(hid, None)},
              open("metrics.json", "w", encoding="utf-8"), indent=2)
    print(open("metrics.json").read())
