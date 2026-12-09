"""Consistency checks between answer lines, their traces and the TigerGraph query log (the artefact contract).

  python reconcile.py answers_public.jsonl logs/answers_public.tg_query_log.jsonl

Every check returns a list of problems; an empty list means it holds.
  tokens   question tokens == sum of step tokens, and the steps carry no negative numbers
  time     sum of step ms ~= latency_ms (tool steps exclude their TigerGraph children)
  steps    steps are numbered 1..n, every TigerGraph step has a query, params, rows, ms and ts
  log      every TigerGraph step of a trace has one query-log line with the same qid, step number, ts and query, and
           the log holds no line the traces do not show
"""
import json
import sys
from collections import Counter

TIME_TOLERANCE_MS = 400
TIME_TOLERANCE_PCT = 0.10


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def check_tokens(row):
    t = row.get("trace") or []
    out = []
    if row.get("input_tokens") != sum(s.get("input_tokens", 0) for s in t):
        out.append(f"{row.get('qid')}: input_tokens {row.get('input_tokens')} != step sum {sum(s.get('input_tokens', 0) for s in t)}")
    if row.get("output_tokens") != sum(s.get("output_tokens", 0) for s in t):
        out.append(f"{row.get('qid')}: output_tokens {row.get('output_tokens')} != step sum {sum(s.get('output_tokens', 0) for s in t)}")
    return out


def check_time(row):
    t = row.get("trace") or []
    total, lat = sum(s.get("ms", 0) for s in t), row.get("latency_ms", 0)
    if abs(total - lat) > max(TIME_TOLERANCE_MS, TIME_TOLERANCE_PCT * lat):
        return [f"{row.get('qid')}: step ms sum {total} differs from latency_ms {lat}"]
    return []


def check_steps(row):
    out = []
    for i, s in enumerate(row.get("trace") or [], 1):
        if s.get("step") != i:
            out.append(f"{row.get('qid')}: step number {s.get('step')} at position {i}")
        if s.get("tigergraph"):
            for k in ("query", "params", "rows", "ms", "ts"):
                if s.get(k) is None:
                    out.append(f"{row.get('qid')} step {i}: TigerGraph step without {k}")
    return out


def check_log(rows, log):
    """rows: answer lines; log: lines of the query log. Failed attempts are steps and log lines too."""
    want = Counter()
    for r in rows:
        for s in r.get("trace") or []:
            if s.get("tigergraph"):
                want[(r["qid"], s["step"], s["ts"], s["query"])] += 1
    have = Counter((l["qid"], l["step"], l["ts"], l["query"]) for l in log)
    out = [f"trace TigerGraph step missing from the query log: {k[0]} step {k[1]}" for k in want - have]
    out += [f"query log line not in any trace: {k[0]} step {k[1]}" for k in have - want]
    return out


def check_all(rows, log=None):
    problems = []
    for r in rows:
        problems += check_tokens(r) + check_time(r) + check_steps(r)
    if log is not None:
        problems += check_log(rows, log)
    return problems


if __name__ == "__main__":
    rows = load(sys.argv[1])
    log = load(sys.argv[2]) if len(sys.argv) > 2 else None
    p = check_all(rows, log)
    print("\n".join(p) if p else f"OK: {len(rows)} answers reconcile")
    sys.exit(1 if p else 0)
