"""Offline tests for llm.py (task 1.1 to 1.3, 1.5): no network, no credentials."""
import json

import numpy as np
import pytest

import llm


def test_embed_retry_does_not_duplicate_or_misalign(monkeypatch):
    llm.EMBED_BATCH = 3
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(model, texts, task, dim):
        calls["n"] += 1
        if calls["n"] == 2:  # second batch fails once
            raise ConnectionError("429 RESOURCE_EXHAUSTED")
        return [[float(len(t)), 1.0, 0.0, 0.0] for t in texts]

    monkeypatch.setattr(llm, "_embed_call", flaky)
    texts = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff", "g"]
    out = llm.embed(texts, kind="document")
    assert len(out) == len(texts)
    for t, v in zip(texts, out):  # order preserved: the first component grows with text length
        assert v[0] == pytest.approx(len(t) / np.hypot(len(t), 1.0))
    assert calls["n"] == 4  # 3 batches + 1 retry


def test_embed_count_mismatch_raises(monkeypatch):
    monkeypatch.setattr(llm, "_embed_call", lambda m, t, k, d: [[1.0, 0, 0, 0]])
    with pytest.raises(RuntimeError, match="1 vectors for 2 texts"):
        llm.embed(["x", "y"])


def test_embed_uses_task_types(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "_embed_call", lambda m, t, k, d: seen.append(k) or [[1.0, 0, 0, 0] for _ in t])
    llm.embed("q")
    llm.embed(["d"], kind="document")
    assert seen == ["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]


def test_message_conversion_merges_tool_results_and_replays_raw():
    from google.genai import types
    raw = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="f", args={"a": 1}))])
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
            llm.ChatResult(tool_calls=[llm.ToolCall("1", "f", {"a": 1}), llm.ToolCall("2", "g", {})], raw=raw).message,
            {"role": "tool", "name": "f", "tool_call_id": "1", "content": json.dumps({"x": 1})},
            {"role": "tool", "name": "g", "tool_call_id": "2", "content": json.dumps([1, 2])}]
    system, contents = llm._to_contents(msgs)
    assert system == "sys"
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1] is raw  # raw provider content is replayed verbatim (thought signatures)
    assert len(contents[2].parts) == 2 and contents[2].parts[1].function_response.response == {"result": [1, 2]}


def test_tool_schema_conversion():
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]
    t = llm._tool_config(tools)[0]
    assert t.function_declarations[0].name == "f"


def test_chat_meters_tokens(monkeypatch):
    monkeypatch.setattr(llm, "_call_gemini", lambda *a: llm.ChatResult(text="hi", input_tokens=10, output_tokens=3))
    with llm.metering() as m:
        r = llm.chat([{"role": "user", "content": "x"}])
    assert r.text == "hi" and (m.input_tokens, m.output_tokens, m.llm_calls) == (10, 3, 1)


def test_missing_model_config_fails_loudly(monkeypatch):
    monkeypatch.delenv("GEMINI_CHAT_MODEL")
    with pytest.raises(RuntimeError, match="GEMINI_CHAT_MODEL"):
        llm.chat_model()


def test_metrics_cost_matches_formula(tmp_path):
    import metrics
    row = {"input_tokens": 1000, "output_tokens": 200, "latency_ms": 5, "status": "answered", "citations": ["d"],
           "trace": [{"llm_calls": 1, "tg_calls": [{}]}]}
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps(row) + "\n")
    assert metrics.summarise(p)["cost_usd_total"] == pytest.approx((1000 * 0.30 + 200 * 2.50) / 1e6, abs=1e-4)


def test_metrics_requires_prices(monkeypatch):
    import metrics
    monkeypatch.delenv("PRICE_IN_PER_M")
    with pytest.raises(SystemExit):
        metrics.prices()


def test_toolbox_refuses_mismatched_index(tmp_path, monkeypatch):
    from tools import graph_tools
    (tmp_path / "chunks.jsonl").write_text(json.dumps({"chunk_id": "a#0", "doc_id": "a", "title": "t", "idx": 0, "text": "x"}) + "\n")
    np.save(tmp_path / "chunk_emb.npy", np.zeros((1, 8), dtype=np.float32))
    (tmp_path / "chunk_emb.meta.json").write_text(json.dumps({"model": "old-model", "dim": 8}))
    monkeypatch.setattr(graph_tools, "RESULTS", tmp_path)
    with pytest.raises(RuntimeError, match="index mismatch"):
        graph_tools.Toolbox()


def test_coding_errors_are_not_retried(monkeypatch):
    n = {"c": 0}

    def bug(*a):
        n["c"] += 1
        raise AttributeError("bug")

    monkeypatch.setattr(llm, "_call_gemini", bug)
    with pytest.raises(AttributeError):
        llm.chat([{"role": "user", "content": "x"}])
    assert n["c"] == 1
