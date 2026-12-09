"""Answer a question file with the Agentic GraphRAG pipeline and write round two answer lines.

  python run_questions.py questions_public.jsonl answers_public.jsonl [--workers 4] [--rerun-failed]

Each output line: qid, status, answer, explanation, citations, input_tokens, output_tokens, latency_ms, trace.
Output keeps the question file's order and is rewritten from scratch on every run, so it is reproducible.

A system failure (provider outage, TigerGraph down...) is never written as an answer: after the retry the line has
status "error", a null answer and an `error` field, the traces of the failed attempts are kept (tokens and time
included), the run lists the failed qids and exits with status 1. `--rerun-failed` re-answers only those lines, with
the same system and settings, and keeps the rest.

Also writes <answers>.manifest.json: wall-clock time of the whole run, workers, models, price assumptions, corpus hash.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipelines import agentic  # noqa: E402
from tools.graph_tools import Toolbox  # noqa: E402

KEYS = ("qid", "status", "answer", "explanation", "citations", "input_tokens", "output_tokens", "latency_ms", "trace")
ATTEMPTS = 2
RETRY_WAIT_S = 5


def load_questions(path):
    qs = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            qs.append({"qid": d.get("qid") or d.get("id") or d.get("question_id"),
                       "question": d.get("question") or d.get("q") or d.get("text")})
    return qs


def _failure(q, prior, errs, t0):
    err = errs[-1]["error"]
    return {"qid": q["qid"], "status": "error", "answer": None,
            "explanation": f"SYSTEM FAILURE, not an answer: {err}", "citations": [],
            "input_tokens": sum(s.get("input_tokens", 0) for s in prior), "output_tokens": sum(s.get("output_tokens", 0) for s in prior),
            "latency_ms": round((time.perf_counter() - t0) * 1000), "trace": prior, "error": err, "failed_attempts": errs}


def answer(q, tb, attempts=ATTEMPTS, wait_s=RETRY_WAIT_S, run=agentic.run):
    """One question, with a retry on a system error. The trace of a failed attempt stays in the final trace, so its
    tokens and time are counted; the wait before the retry is a trace step of its own."""
    prior, errs = list(q.get("prior") or []), list(q.get("prior_errors") or [])   # a --rerun-failed line brings its failed attempts
    t0 = time.perf_counter() - sum(s.get("ms", 0) for s in prior) / 1000
    for attempt in range(attempts):
        try:
            res = run(q["question"], tb, qid=q["qid"], prior_steps=prior)
        except Exception as e:
            if os.environ.get("DEBUG_ERRORS"):
                import traceback; traceback.print_exc()
            tr = getattr(e, "trace", None)
            if tr is not None:
                prior = tr.steps
            errs.append({"attempt": len(errs) + 1, "error": f"{type(e).__name__}: {e}"[:300]})
            if attempt + 1 < attempts:
                time.sleep(wait_s)
                prior = prior + [{"step": len(prior) + 1, "tool": "retry_wait", "tigergraph": False, "query": None, "params": {"after": errs[-1]["error"]},
                                  "rows": None, "input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "ms": round(wait_s * 1000),
                                  "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "attempt": len(errs)}]
            continue
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000)   # whole question, failed attempts included
        row = {k: res[k] for k in KEYS if k in res} | {"qid": q["qid"]}
        if res.get("error"):
            row["error"] = res["error"]
        if errs:
            row["failed_attempts"] = errs
        return row
    return _failure(q, prior, errs, t0)


def run_manifest(path, qs, workers, wall_s, rows, rerun):
    import llm
    from ingest import build_manifest as bm
    build = bm.load() or {}
    m = {"questions_file": os.path.basename(path), "started_utc": datetime.fromtimestamp(time.time() - wall_s, timezone.utc).isoformat(timespec="seconds"),
         "wall_clock_s": round(wall_s, 1), "workers": workers, "questions": len(qs), "rerun_failed": rerun,
         "failed_qids": [r["qid"] for r in rows if r.get("error")],
         "models": {"chat": os.getenv("GEMINI_CHAT_MODEL"), "embedding": os.getenv("GEMINI_EMBED_MODEL"), "embedding_dim": os.getenv("GEMINI_EMBED_DIM")},
         "settings": {"temperature": 0.0, "seed": llm.SEED, "thinking_budget": os.getenv("GEMINI_THINKING_BUDGET"),
                      "max_steps": agentic.MAX_STEPS, "vector_backend": os.getenv("VECTOR_BACKEND", "tigergraph")},
         "prices_usd_per_m_tokens": {"input": os.getenv("PRICE_IN_PER_M"), "output": os.getenv("PRICE_OUT_PER_M"), "embedding": os.getenv("PRICE_EMBED_PER_M"),
                                     "as_of": os.getenv("PRICE_AS_OF", "unspecified")},
         "build": {k: build.get(k) for k in ("corpus_sha256", "chunks", "embedding_model", "schema_version", "code_revision")},
         "run_code_revision": bm.code_revision()}
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("answers")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rerun-failed", action="store_true", help="re-answer only the lines of an existing answers file that have an error")
    a = ap.parse_args(argv)
    qs = load_questions(a.questions)
    keep, failed_old = {}, {}
    if a.rerun_failed and os.path.exists(a.answers):
        old = [json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()]
        keep = {r["qid"]: r for r in old if not r.get("error")}
        failed_old = {r["qid"]: r for r in old if r.get("error")}
        print(f"keeping {len(keep)} good answers, re-answering {len(qs) - len(keep)}")
    todo = [{**q, "prior": failed_old[q["qid"]]["trace"], "prior_errors": failed_old[q["qid"]].get("failed_attempts", [])}
            if q["qid"] in failed_old else q for q in qs if q["qid"] not in keep]
    tb = Toolbox()
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        new = {r["qid"]: r for r in ex.map(lambda q: answer(q, tb), todo)}
    wall = time.time() - t0
    rows = [keep.get(q["qid"]) or new[q["qid"]] for q in qs]
    with open(a.answers, "w", encoding="utf-8") as f:
        for r in rows:
            extra = {k: r[k] for k in ("error", "failed_attempts") if k in r}
            f.write(json.dumps({k: r.get(k) for k in KEYS} | extra, ensure_ascii=False) + "\n")
    man = run_manifest(a.questions, qs, a.workers, wall, rows, a.rerun_failed)
    if a.rerun_failed and os.path.exists(a.answers + ".manifest.json"):   # keep the earlier wall time, add this one
        prev = json.load(open(a.answers + ".manifest.json", encoding="utf-8"))
        man["wall_clock_s"] = round(prev.get("wall_clock_s", 0) + wall, 1)
    json.dump(man, open(a.answers + ".manifest.json", "w", encoding="utf-8"), indent=2)
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print(f"{len(rows)} answers -> {a.answers} in {wall:.0f}s; statuses {by}")
    if man["failed_qids"]:
        print(f"FAILED (system errors, not answers): {man['failed_qids']}. Re-run them with --rerun-failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
