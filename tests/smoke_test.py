"""Offline smoke test: no TigerGraph, no model provider. Fakes both and runs two questions end to end,
then checks the round two answer contract (statuses, token sums, TigerGraph steps, query log).

  python tests/smoke_test.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
tmp = Path(tempfile.mkdtemp())
os.environ["TG_QUERY_LOG"] = str(tmp / "tg_query_log.jsonl")
os.environ["SKIP_BUILD_MANIFEST"] = "1"
for k, v in {"GEMINI_API_KEY": "x", "GEMINI_CHAT_MODEL": "fake-chat", "GEMINI_EMBED_MODEL": "fake-embed", "GEMINI_EMBED_DIM": "4",
             "PRICE_IN_PER_M": "0.30", "PRICE_OUT_PER_M": "2.50"}.items():
    os.environ[k] = v
os.environ.setdefault("TG_HOST", "http://fake")

import numpy as np  # noqa: E402

import llm  # noqa: E402
import tg  # noqa: E402
from tools import graph_tools  # noqa: E402

DOCS = {
    "la-s1": {"title": "Scoreboard: men's 100 m final", "source": "LA28 live timing", "source_type": "scoreboard capture", "published": "2028-07-20T17:00:00Z", "authority_tier": 4, "trust": 0.5, "is_source_record": 1},
    "la-s2": {"title": "Jury of Appeal decision: men's 100 m", "source": "Jury of Appeal", "source_type": "jury decision", "published": "2028-07-21T01:00:00Z", "authority_tier": 1, "trust": 1.0, "is_source_record": 1},
    "la-s3": {"title": "Daily Sport: Smith wins 100 m", "source": "Daily Sport", "source_type": "news item", "published": "2028-07-21T16:00:00Z", "authority_tier": 5, "trust": 0.3, "is_source_record": 1},
    "Q1": {"title": "Athletics at the 2016 Summer Olympics - Men's 100 metres", "is_source_record": 0},
}
CHUNKS = [{"chunk_id": f"{d}#0", "doc_id": d, "title": a["title"], "idx": 0, "text": f"text of {a['title']}", "is_source_record": a["is_source_record"]} for d, a in DOCS.items()]


class Resp:
    def __init__(self, data, code=200):
        self.status_code, self._d, self.text = code, data, json.dumps(data)

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def fake_rest(method, path, **kw):
    p = path.split("?")[0].split("/")
    params = kw.get("params") or {}
    if p[1] == "query":  # installed queries: native vector search (document and source-only), the only ones this test uses
        qn = p[3]
        if qn == "docs_exist":
            return Resp({"error": False, "results": [{"docs": [{"v_id": i, "attributes": {"doc_id": i}} for i in kw["json"]["ids"] if i in DOCS]}]})
        cands = [c for c in CHUNKS if qn != "source_chunk_vector_search" or c["is_source_record"]]
        dist = {c["chunk_id"]: round(0.1 * i, 3) for i, c in enumerate(cands)}
        return Resp({"error": False, "results": [{"Res": [{"v_id": c["chunk_id"], "attributes": {"doc_id": c["doc_id"], "idx": 0}} for c in cands]},
                                                 {"distances": dist}]})
    if p[3] == "vertices" and p[4] == "Doc":
        if len(p) > 5:
            d = DOCS.get(p[5])
            return Resp({"results": [{"v_id": p[5], "attributes": d}]} if d else {"error": True, "message": "not found"}, 200 if d else 400)
        return Resp({"results": [{"v_id": k, "attributes": v} for k, v in DOCS.items() if v["is_source_record"]]})
    if p[3] == "vertices" and p[4] == "Chunk":
        did = params["filter"].split('"')[1]
        return Resp({"results": [{"v_id": c["chunk_id"], "attributes": c} for c in CHUNKS if c["doc_id"] == did]})
    if p[3] == "vertices":  # Sport, Games, Venue, Nation, Athlete, Event names: this test has none
        return Resp({"results": []})
    raise AssertionError(path)


SCRIPTS = {
    "Who won the men's 100 m at LA 2028?": [
        [("source_records", {"about": "men's 100 m final LA 2028"})],
        [("finish", {"status": "answered", "answer": "Jones", "explanation": "The jury decision (18:00) overturned the scoreboard; the later news item repeats the provisional result.", "doc_ids": ["la-s2", "la-s1", "made-up-id"]})],
    ],
    "What colour was the mascot's hat?": [
        [("vector_search", {"query": "mascot hat colour"})],
        [("finish", {"status": "not_in_corpus", "answer": "", "explanation": "No document mentions it.", "doc_ids": []})],
    ],
}


def fake_gemini(model, system, contents, tools, json_mode, temperature, max_tokens):
    """Stands in for llm._call_gemini: scripted tool calls per question, fixed token usage."""
    q = contents[0].parts[0].text
    turn = sum(1 for c in contents if c.role == "model")
    calls = [llm.ToolCall(id=f"c{turn}{i}", name=n, args=a) for i, (n, a) in enumerate(SCRIPTS[q][turn])]
    return llm.ChatResult(tool_calls=calls, input_tokens=1000 + turn, output_tokens=50)


def fake_embed(model, texts, task_type, dim):
    return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


tg._rest = fake_rest
llm._call_gemini, llm._embed_call = fake_gemini, fake_embed
(tmp / "results").mkdir()
with open(tmp / "results" / "chunks.jsonl", "w") as f:
    for c in CHUNKS:
        f.write(json.dumps(c) + "\n")
np.save(tmp / "results" / "chunk_emb.npy", np.eye(len(CHUNKS), 4, dtype=np.float32))
(tmp / "results" / "chunk_emb.meta.json").write_text(json.dumps({"model": "fake-embed", "dim": 4, "rows": len(CHUNKS)}))
graph_tools.RESULTS = tmp / "results"

import run_questions  # noqa: E402

qfile, afile = tmp / "q.jsonl", tmp / "a.jsonl"
qfile.write_text("".join(json.dumps({"qid": f"t{i}", "question": q}) + "\n" for i, q in enumerate(SCRIPTS)))
sys.argv = ["run_questions.py", str(qfile), str(afile), "--workers", "2"]
run_questions.main()

rows = [json.loads(l) for l in open(afile)]
for r in rows:
    assert list(r)[:9] == list(run_questions.KEYS), list(r)
    assert r["input_tokens"] == sum(s["input_tokens"] for s in r["trace"])
    assert r["output_tokens"] == sum(s["output_tokens"] for s in r["trace"])
    assert abs(sum(s["ms"] for s in r["trace"]) - r["latency_ms"]) <= max(50, 0.2 * r["latency_ms"])
a, b = rows
assert a["status"] == "answered" and a["answer"] == "Jones", a
assert a["citations"] == ["la-s2", "la-s1"], a["citations"]  # an id that no tool returned is dropped
assert any(s["tigergraph"] for s in a["trace"])
assert b["status"] == "not_in_corpus" and b["answer"] is None and b["citations"] == [], b
log = [json.loads(l) for l in open(os.environ["TG_QUERY_LOG"])]
tg_steps = {(r["qid"], s["step"]) for r in rows for s in r["trace"] if s["tigergraph"]}
assert {(x["qid"], x["step"]) for x in log} == tg_steps, "query log and traces disagree"
print(json.dumps(a, indent=1)[:2500])
import reconcile  # noqa: E402
problems = reconcile.check_all(rows, log)
assert problems == [], problems
assert (tmp / "a.jsonl.manifest.json").exists(), "run manifest missing"
import metrics  # noqa: E402
m = metrics.summarise(str(afile), 100.0, "smoke test")
assert m["answers_with_tigergraph_step"] == 2 and m["status_counts"]["not_in_corpus"] == 1, m
print(json.dumps(m))
print("SMOKE TEST PASSED:", len(rows), "answers,", len(log), "TigerGraph calls logged")
