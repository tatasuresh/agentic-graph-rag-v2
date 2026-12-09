"""Section 5 tests: trace of every attempt, failures are not answers, run manifest, build manifest, reconciliation. No network.
    python -m pytest tests/test_section5.py     (or run directly)
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import conftest  # noqa: E402,F401

import requests  # noqa: E402

import llm  # noqa: E402
import reconcile  # noqa: E402
import run_questions  # noqa: E402
import tg  # noqa: E402
import trace_ctx  # noqa: E402
from ingest import build_manifest as bm  # noqa: E402

TMP = Path(tempfile.mkdtemp())
trace_ctx.LOG_PATH = str(TMP / "log.jsonl")


class Resp:
    def __init__(self, code=200, body=None):
        self.status_code, self._b, self.text = code, body or {"results": []}, "x"

    def json(self):
        return self._b

    def raise_for_status(self):
        if self.status_code >= 400:
            e = requests.HTTPError("boom")
            e.response = self
            raise e


def _log():
    return [json.loads(l) for l in open(trace_ctx.LOG_PATH, encoding="utf-8")] if os.path.exists(trace_ctx.LOG_PATH) else []


def test_each_tigergraph_call_is_its_own_step_and_matches_the_log():
    open(trace_ctx.LOG_PATH, "w").close()
    tg._rest = lambda m, p, **k: Resp(200, {"results": [{"v_id": "a"}]})
    with trace_ctx.tracing("q1") as tr:
        with tr.step("find_events", params={"sport": "x"}) as st:
            tg.vertices("Doc", vid="d1")
            tg.run_query("some_query", a=1)
            st["agent"] = "Aggregator"
    steps = tr.steps
    assert [s["tigergraph"] for s in steps] == [False, True, True]
    assert all(s["params"] and s["query"] and s["ts"] and s["rows"] is not None for s in steps[1:])
    assert steps[2]["params"]["installed_query"] == "some_query" and steps[1]["parent_step"] == 1 and steps[1]["agent"] == "Aggregator"
    row = {"qid": "q1", "input_tokens": 0, "output_tokens": 0, "latency_ms": tr.latency_ms() + 0, "trace": steps}
    assert reconcile.check_log([row], _log()) == [] and reconcile.check_steps(row) == []


def test_forced_tigergraph_error_is_traced_logged_retried_with_duration():
    open(trace_ctx.LOG_PATH, "w").close()
    calls = {"n": 0}

    def flaky(m, p, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            time.sleep(0.02)
            raise requests.ConnectionError("reset by peer")
        return Resp(200, {"results": [{"v_id": "a"}]})
    tg._rest, tg.RETRY_WAIT_S = flaky, 0.05
    with trace_ctx.tracing("q2") as tr:
        with tr.step("doc_facts"):
            tg.vertices("Doc", vid="d1")
    bad, good = [s for s in tr.steps if s["tigergraph"]]
    assert "ConnectionError" in bad["error"] and bad["ms"] > 0 and bad["retry_wait_ms"] == 50 and bad["rows"] == 0
    assert "error" not in good
    log = _log()
    assert len(log) == 2 and log[0]["error"] == bad["error"]
    assert reconcile.check_log([{"qid": "q2", "trace": tr.steps}], log) == []


def test_non_transient_tigergraph_error_is_raised_once_and_recorded():
    open(trace_ctx.LOG_PATH, "w").close()
    tg._rest = lambda m, p, **k: Resp(400, {"error": True})
    with trace_ctx.tracing("q3") as tr:
        try:
            with tr.step("get_event"):
                tg.run_query("q", x=1)
            raise AssertionError("must raise")
        except requests.HTTPError:
            pass
    assert [s["tigergraph"] for s in tr.steps] == [False, True] and tr.steps[1]["error"].startswith("HTTP 400")


def test_forced_model_retry_is_in_the_step_with_duration():
    calls = {"n": 0}

    def flaky(model, system, contents, tools, json_mode, temperature, max_tokens):
        calls["n"] += 1
        if calls["n"] == 1:
            end = time.time() + 0.02
            while time.time() < end:   # busy wait: time.sleep is patched out below
                pass
            raise ConnectionError("provider reset")
        return llm.ChatResult(text="ok", input_tokens=10, output_tokens=2)
    old = llm._call_gemini, llm.time.sleep
    llm._call_gemini, llm.time.sleep = flaky, lambda s: None
    try:
        with trace_ctx.tracing("q4") as tr:
            with tr.step("orchestrator"):
                llm.chat([{"role": "user", "content": "hi"}])
    finally:
        llm._call_gemini, llm.time.sleep = old
    a = tr.steps[0]["attempts"]
    assert len(a) == 1 and a[0]["kind"] == "llm" and a[0]["ms"] > 0 and a[0]["retry_wait_ms"] == 1000
    assert tr.steps[0]["input_tokens"] == 10


def _row(qid):
    return {"qid": qid, "status": "answered", "answer": "x", "explanation": "", "citations": [], "input_tokens": 5,
            "output_tokens": 1, "latency_ms": 10, "trace": []}


def test_failed_attempt_tokens_and_time_are_counted_when_the_retry_succeeds():
    seen = []

    def fake_run(question, tb, qid="q", prior_steps=None):
        seen.append(list(prior_steps or []))
        with trace_ctx.tracing(qid, prior_steps) as tr:
            with tr.step("orchestrator") as s:
                s["input_tokens"], s["output_tokens"] = 100, 7
                if len(seen) == 1:
                    raise RuntimeError("provider outage")
        return {"status": "answered", "answer": "x", "explanation": "", "citations": [], "input_tokens": tr.input_tokens,
                "output_tokens": tr.output_tokens, "latency_ms": 1, "trace": tr.steps}
    row = run_questions.answer({"qid": "q5", "question": "?"}, None, wait_s=0.01, run=fake_run)
    assert row["status"] == "answered" and "error" not in row and row["failed_attempts"][0]["error"].startswith("RuntimeError")
    assert row["input_tokens"] == 200 and row["output_tokens"] == 14          # both attempts, not just the last
    assert [s["tool"] for s in row["trace"]] == ["orchestrator", "retry_wait", "orchestrator"]
    assert [s["step"] for s in row["trace"]] == [1, 2, 3] and reconcile.check_tokens(row) == []


def test_system_failure_is_an_error_line_not_an_answer_and_the_run_fails():
    def dead(question, tb, qid="q", prior_steps=None):
        with trace_ctx.tracing(qid, prior_steps) as tr:
            with tr.step("orchestrator") as s:
                s["input_tokens"] = 50
                raise ConnectionError("provider down")
    row = run_questions.answer({"qid": "q6", "question": "?"}, None, wait_s=0.01, run=dead)
    assert row["status"] == "error" and row["answer"] is None and row["error"].startswith("ConnectionError")
    assert row["input_tokens"] == 100 and len(row["failed_attempts"]) == 2 and len(row["trace"]) == 3   # 2 attempts + the wait

    qf, af = TMP / "q.jsonl", TMP / "a.jsonl"
    qf.write_text(json.dumps({"qid": "q6", "question": "?"}) + "\n" + json.dumps({"qid": "q7", "question": "?"}) + "\n")
    orig_answer, orig_tb = run_questions.answer, run_questions.Toolbox
    run_questions.Toolbox = lambda: None
    run_questions.answer = lambda q, tb: run_questions_row(q)
    try:
        assert run_questions.main([str(qf), str(af), "--workers", "1"]) == 1
        man = json.load(open(str(af) + ".manifest.json"))
        assert man["failed_qids"] == ["q6"] and man["wall_clock_s"] >= 0 and man["workers"] == 1 and man["models"]["chat"]
        seen = {}

        def rerun(q, tb):
            seen.update(q)
            return _row(q["qid"])
        run_questions.answer = rerun                                # --rerun-failed re-answers only the failed line
        assert run_questions.main([str(qf), str(af), "--workers", "1", "--rerun-failed"]) == 0
        rows = [json.loads(l) for l in open(af)]
        assert [r["status"] for r in rows] == ["answered", "answered"] and not any("error" in r for r in rows)
        assert seen["qid"] == "q6" and "prior" in seen            # the failed attempt's trace is carried into the rerun
    finally:
        run_questions.answer, run_questions.Toolbox = orig_answer, orig_tb


def run_questions_row(q):
    if q["qid"] == "q6":
        return {"qid": "q6", "status": "error", "answer": None, "explanation": "SYSTEM FAILURE", "citations": [], "input_tokens": 0,
                "output_tokens": 0, "latency_ms": 1, "trace": [], "error": "ConnectionError: x"}
    return _row(q["qid"])


def test_reconcile_catches_each_kind_of_break():
    good = {"qid": "a", "input_tokens": 3, "output_tokens": 1, "latency_ms": 100,
            "trace": [{"step": 1, "tool": "o", "tigergraph": False, "input_tokens": 3, "output_tokens": 1, "ms": 100}]}
    assert reconcile.check_all([good]) == []
    assert reconcile.check_tokens({**good, "input_tokens": 4})
    assert reconcile.check_time({**good, "latency_ms": 5000})
    bad_step = {**good, "trace": [{**good["trace"][0], "tigergraph": True, "query": "q", "params": None, "rows": 1, "ts": "t"}]}
    assert any("params" in p for p in reconcile.check_steps(bad_step))
    tgrow = {"qid": "a", "trace": [{"step": 1, "tool": "t", "tigergraph": True, "query": "Q", "ts": "T"}]}
    assert reconcile.check_log([tgrow], [{"qid": "a", "step": 1, "ts": "T", "query": "Q"}]) == []
    assert reconcile.check_log([tgrow], [])                                                        # trace step with no log line
    assert reconcile.check_log([{"qid": "a", "trace": []}], [{"qid": "a", "step": 1, "ts": "T", "query": "Q"}])  # log line with no step


def test_build_manifest_detects_a_changed_corpus_model_dimension_and_chunks():
    corpus = TMP / "corpus.jsonl"
    corpus.write_text('{"doc_id": "a"}\n')
    m = {"schema_version": bm.SCHEMA_VERSION, "embedding_model": "m", "embedding_dim": 4, "chunks": 3,
         "chunks_sha256": "abc", "corpus_sha256": bm.sha256_file(corpus)}
    assert bm.validate(m, "m", 4, 3, "abc", corpus) == []
    corpus.write_text('{"doc_id": "a"}\n{"doc_id": "b"}\n')
    assert any("changed" in p for p in bm.validate(m, "m", 4, 3, "abc", corpus))
    assert bm.validate(m, "other", 4, 3, "abc") and bm.validate(m, "m", 8, 3, "abc")
    assert bm.validate(m, "m", 4, 4, "abc") and bm.validate(m, "m", 4, 3, "zzz")
    assert bm.validate({**m, "schema_version": "old"}, "m", 4, 3, "abc")


def test_rebuild_refuses_without_the_graph_name():
    from ingest import load_graph
    try:
        load_graph.clear_graph("")
        raise AssertionError("must refuse")
    except SystemExit as e:
        assert tg.GRAPH in str(e)


def test_metrics_reads_wall_clock_from_the_run_manifest():
    import metrics
    p = TMP / "ans.jsonl"
    p.write_text(json.dumps({**_row("z"), "trace": [{"step": 1, "tool": "o", "tigergraph": False, "input_tokens": 5, "output_tokens": 1, "ms": 10}]}) + "\n")
    Path(str(p) + ".manifest.json").write_text(json.dumps({"wall_clock_s": 42.5, "workers": 4}))
    m = metrics.summarise(str(p), None)
    assert m["total_run_time_s"] == 42.5 and m["workers"] == 4 and m["trace_checks"]["ok"]


def test_rerun_keeps_the_failed_attempts_trace_tokens_and_time():
    failed = {"qid": "q8", "trace": [{"step": 1, "tool": "orchestrator", "tigergraph": False, "input_tokens": 100, "output_tokens": 7, "ms": 3000,
                                       "llm_calls": 1, "attempt": 1}], "failed_attempts": [{"attempt": 1, "error": "ConnectError: x"}]}

    def ok(question, tb, qid="q", prior_steps=None):
        with trace_ctx.tracing(qid, prior_steps) as tr:
            with tr.step("orchestrator") as s:
                s["input_tokens"] = 10
        return {"status": "answered", "answer": "x", "explanation": "", "citations": [], "input_tokens": tr.input_tokens,
                "output_tokens": tr.output_tokens, "latency_ms": 1, "trace": tr.steps}
    row = run_questions.answer({"qid": "q8", "question": "?", "prior": failed["trace"], "prior_errors": failed["failed_attempts"]}, None, run=ok)
    assert row["input_tokens"] == 110 and [s["step"] for s in row["trace"]] == [1, 2] and row["trace"][1]["attempt"] == 2
    assert row["latency_ms"] >= 3000 and row["failed_attempts"][0]["error"].startswith("ConnectError")


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); n += 1
    print(f"SECTION 5 TESTS PASSED ({n})")

