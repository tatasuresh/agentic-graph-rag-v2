"""Round two step trace and TigerGraph query log.

One Trace per question. The agent opens a step for every orchestrator turn and every tool call.
tg.py and llm.py report into whichever step is open on the current thread, so:
  - every TigerGraph REST/GSQL call lands in its step (tigergraph=True, query, rows, ms) and is also
    appended, with the same UTC timestamp, qid and step number, to logs/tg_query_log.jsonl;
  - every LLM or embedding call adds its tokens to its step.
Question-level input/output tokens are the sums over the steps, so the totals always add up.

One step per TigerGraph call: the tool step that triggered the calls stays (tokens, embedding, Python time) and each
call becomes its own child step (tigergraph=True, query, params, rows, ms, ts, parent_step). The query log line has the
same qid, step number and timestamp. A failed call is a step too (error, category, retry), and so is every failed
model attempt (step["attempts"]). A tool step's ms excludes its children, so the step times add up to the latency.
"""
import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

LOG_PATH = os.environ.get("TG_QUERY_LOG", "logs/tg_query_log.jsonl")
_local = threading.local()
_log_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Trace:
    def __init__(self, qid, prior=None):
        self.qid = qid
        self.steps = list(prior or [])          # steps of earlier, failed attempts keep their numbers and tokens
        self.attempt = 1 + max((s.get("attempt", 1) for s in self.steps), default=0)
        self.t0 = time.perf_counter()
        self.cur = None
        self._kids = {}                          # container step number -> its TigerGraph child steps

    @contextmanager
    def step(self, tool, params=None):
        s = {"step": len(self.steps) + 1, "tool": tool, "tigergraph": False, "query": None, "params": params,
             "rows": None, "input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "ms": 0, "ts": _now(), "attempt": self.attempt}
        self.steps.append(s)
        prev, self.cur = self.cur, s
        t = time.perf_counter()
        try:
            yield s
        finally:
            kids = self._kids.pop(s["step"], [])
            total = round((time.perf_counter() - t) * 1000)
            s["ms"] = max(0, total - sum(k["ms"] for k in kids))   # children carry their own time
            for k in kids:
                if s.get("agent"):
                    k["agent"] = s["agent"]
            self.cur = prev

    def add_tg_step(self, parent, **fields):
        s = {"step": len(self.steps) + 1, "tool": parent["tool"], "tigergraph": True, "query": None, "params": None,
             "rows": 0, "input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "ms": 0, "ts": _now(),
             "attempt": self.attempt, "parent_step": parent["step"], **fields}
        self.steps.append(s)
        self._kids.setdefault(parent["step"], []).append(s)
        return s

    @property
    def input_tokens(self):
        return sum(s["input_tokens"] for s in self.steps)

    @property
    def output_tokens(self):
        return sum(s["output_tokens"] for s in self.steps)

    def latency_ms(self):
        return round((time.perf_counter() - self.t0) * 1000)


@contextmanager
def tracing(qid, prior=None):
    """Open the trace of one question. `prior`: steps of earlier failed attempts, which stay in the final trace.
    On an exception the trace so far is attached to it (exc.trace), so a failed attempt is never lost."""
    tr = Trace(qid, prior)
    prev = getattr(_local, "tr", None)
    _local.tr = tr
    try:
        yield tr
    except BaseException as e:
        try:
            e.trace = tr
        except Exception:
            pass
        raise
    finally:
        _local.tr = prev


def current():
    return getattr(_local, "tr", None)


def note_tg(query, rows, ms, ts, params=None, error=None, retry_wait_ms=None):
    """Called by tg.py after every TigerGraph call (successful or not) made while answering a question."""
    tr = current()
    if tr is None:  # build-time loading: not part of any answer
        return
    parent = tr.cur
    if parent is None:  # a TigerGraph call outside any step gets a step of its own
        with tr.step("tigergraph") as parent:
            pass
    extra = {}
    if error:
        extra["error"] = error
    if retry_wait_ms is not None:
        extra["retry_wait_ms"] = retry_wait_ms
    s = tr.add_tg_step(parent, query=query, params=params, rows=rows, ms=ms, ts=ts, **extra)
    line = {"ts": ts, "qid": tr.qid, "step": s["step"], "tool": s["tool"], "query": query, "params": params, "rows": rows, "ms": ms}
    line.update(extra)
    with _log_lock:
        os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + chr(10))


def note_attempt(kind, error, ms, wait_ms=0):
    """A failed model attempt (kind: llm or embed), kept in the step that was running."""
    tr = current()
    if tr is None or tr.cur is None:
        return
    tr.cur.setdefault("attempts", []).append({"kind": kind, "error": error, "ms": ms, "retry_wait_ms": wait_ms})


def note_llm(input_tokens, output_tokens, cached_tokens=0):
    tr = current()
    if tr is None:
        return
    s = tr.cur
    if s is None:
        with tr.step("llm") as s:
            pass
    s["input_tokens"] += input_tokens
    s["output_tokens"] += output_tokens
    s["llm_calls"] += 1
    if cached_tokens:
        s["cached_tokens"] = s.get("cached_tokens", 0) + cached_tokens


def note_embed(tokens):
    """Embedding tokens count as input tokens (the query embedding is an LLM-provider call too)."""
    tr = current()
    if tr is None or tr.cur is None:
        return
    tr.cur["input_tokens"] += tokens
    tr.cur["embed_tokens"] = tr.cur.get("embed_tokens", 0) + tokens
