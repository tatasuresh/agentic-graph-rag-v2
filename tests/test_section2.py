"""Section 2 tests (agent finalisation gate, no truncation, find_events unknowns, name normalisation, hybrid retrieval).
No network: TigerGraph REST and the model provider are faked.   python -m pytest tests/test_section2.py   (or run directly)
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import conftest  # noqa: E402,F401  (sets fake env)
import numpy as np  # noqa: E402

import llm  # noqa: E402
import tg  # noqa: E402
from pipelines import agentic  # noqa: E402
from tools import graph_tools  # noqa: E402
from tools.graph_tools import BM25, Toolbox, _event_key, _fold, _page  # noqa: E402

EVENTS = [  # events_filter rows: competitors/nations -1 = not recorded
    {"v_id": "E1", "attributes": {"doc_id": "E1", "title": "Judo at the 2012 Summer Olympics - Men's +100kg", "sport": "Judo", "event": "Men's +100kg", "games": "2012 Summer Olympics", "year": 2012, "venue": "ExCeL", "date": "3 August 2012", "competitors": 20, "nations": 20, "medals": ["gold: Teddy Riner (FRA)"]}},
    {"v_id": "E2", "attributes": {"doc_id": "E2", "title": "Judo at the 2016 Summer Olympics - Men's +100 kg", "sport": "Judo", "event": "Men's +100 kg", "games": "2016 Summer Olympics", "year": 2016, "venue": "Carioca Arena 2", "date": "12 August 2016", "competitors": -1, "nations": 31, "medals": []}},
    {"v_id": "E3", "attributes": {"doc_id": "E3", "title": "Judo at the 2020 Summer Olympics - Men's 60 kg", "sport": "Judo", "event": "Men's 60 kg", "games": "2020 Summer Olympics", "year": 2020, "venue": "Nippon Budokan", "date": "24 July 2021", "competitors": 5, "nations": 5, "medals": []}},
]
CHUNKS = [{"chunk_id": f"d{i}#0", "doc_id": f"d{i}", "title": t, "idx": 0, "text": x, "is_source_record": 0}
          for i, (t, x) in enumerate([("Alpha", "The archery stoppage was reported by Tolliver at the field."), ("Beta", "Unrelated text about swimming heats."),
                                      ("Gamma", "Dorrington arrived late to the venue."), ("Delta", "General notes about volleyball.")])]
NAMES = {"Athlete": ["Ole Einar Bjørndalen", "Simone Biles"], "Nation": ["JPN", "FRA"], "Sport": ["Judo"], "Games": ["2012 Summer Olympics"], "Venue": ["ExCeL"]}


class Resp:
    def __init__(self, data, code=200):
        self.status_code, self._d, self.text = code, data, json.dumps(data)

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


STATE = {"vector_fails": False}


def fake_rest(method, path, **kw):
    p = path.split("?")[0].split("/")
    if p[1] == "query":
        if p[3] == "docs_exist":
            return Resp({"error": False, "results": [{"docs": [{"v_id": i, "attributes": {"doc_id": i}} for i in kw["json"]["ids"]]}]})
        if p[3] == "events_filter":
            return Resp({"error": False, "results": [{"events": EVENTS}]})
        if p[3] == "chunk_vector_search":
            if STATE["vector_fails"]:
                return Resp({"error": True, "message": "index not ready"})
            return Resp({"error": False, "results": [{"Res": []}, {"distances": {"d1#0": 0.1, "d0#0": 0.5}}]})
        raise AssertionError(path)
    if p[3] == "vertices" and p[4] in NAMES:
        return Resp({"results": [{"v_id": n, "attributes": {}} for n in NAMES[p[4]]]})
    if p[3] == "vertices" and p[4] == "Event":
        return Resp({"results": [{"v_id": e["v_id"], "attributes": {"title": e["attributes"]["title"]}} for e in EVENTS]})
    if p[3] == "vertices" and p[4] == "Doc":
        return Resp({"results": [{"v_id": p[5], "attributes": {}}]} if len(p) > 5 else {"results": []})
    raise AssertionError(path)


def make_toolbox():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "results").mkdir()
    with open(tmp / "results" / "chunks.jsonl", "w") as f:
        for c in CHUNKS:
            f.write(json.dumps(c) + "\n")
    np.save(tmp / "results" / "chunk_emb.npy", np.eye(len(CHUNKS), 4, dtype=np.float32))
    (tmp / "results" / "chunk_emb.meta.json").write_text(json.dumps({"model": "fake-embed", "dim": 4, "rows": len(CHUNKS)}))
    graph_tools.RESULTS = tmp / "results"
    tg._rest = fake_rest
    llm._embed_call = lambda model, texts, task_type, dim: [[1.0, 0.0, 0.0, 0.0] for _ in texts]
    return Toolbox()


# ----------------------------------------------------------------------------- pure functions
def test_event_key_matches_spelling_variants():
    assert _event_key("Women's judo 78 kg category", "Judo") == _event_key("Women's 78 kg", "Judo")
    assert _event_key("Men's +100kg", "Judo") == _event_key("Men's +100 kg", "Judo")
    assert _event_key("Men's 60 kg", "Judo") != _event_key("Men's 66 kg", "Judo")


def test_fold_strips_accents():
    assert _fold("Bjørndalen") == _fold("Bjorndalen") == "bjorndalen"


def test_page_reports_truncation():
    part, meta = _page(list(range(100)), 0, 40)
    assert len(part) == 40 and meta["truncated"] and meta["next_offset"] == 40 and meta["total"] == 100
    part, meta = _page(list(range(100)), 80, 40)
    assert len(part) == 20 and "truncated" not in meta


def test_bm25_finds_rare_names():
    bm = BM25([c["title"] + " " + c["text"] for c in CHUNKS])
    assert bm.search("Tolliver")[0][0] == 0 and bm.search("Dorrington")[0][0] == 2


def test_render_never_cuts_json_and_flags_truncation():
    out = {"count": 500, "events": [{"doc_id": f"Q{i}", "title": "x" * 80} for i in range(500)]}
    text = agentic.render(out, {"offset": 0}, cap=4000)
    back = json.loads(text)  # still valid JSON
    rows = back["events"]["rows"]            # lists of flat dicts are sent as columns + rows (key names once)
    assert back["events"]["columns"] == ["doc_id", "title"]
    assert back["truncated"] and back["omitted"] == 500 - len(rows) and back["next_offset"] == len(rows)
    assert len(text) <= 4000
    small = {"count": 1, "events": [{"doc_id": "Q1"}]}
    assert "truncated" not in json.loads(agentic.render(small))


def test_tabulate_is_lossless_and_only_for_uniform_flat_lists():
    rows = [{"a": i, "b": str(i)} for i in range(5)]
    t = agentic.tabulate({"x": rows})["x"]
    assert [dict(zip(t["columns"], r)) for r in t["rows"]] == rows
    assert agentic.tabulate({"x": rows[:3]})["x"] == rows[:3]                       # too short: unchanged
    assert agentic.tabulate({"x": rows[:4] + [{"a": 1}]})["x"][0] == rows[0]        # different keys: unchanged
    nested = [{"a": i, "m": [1]} for i in range(5)]
    assert agentic.tabulate(nested) == nested                                       # nested values: unchanged


def test_source_records_diagnostics_go_to_the_trace_not_the_model():
    out = {"count": 1, "records": [{"doc_id": "S1", "text": "t", "selected_because": ["linked:event:E"], "scores": {"bm25": 1.0}}],
           "retrieval": {"linked": 1}, "how_to_weigh": "long guidance"}
    slim, diag = agentic.slim_source_records(out)
    assert "retrieval" not in slim and "how_to_weigh" not in slim and "scores" not in slim["records"][0]
    assert slim["records"][0]["selected_because"] == ["linked:event:E"]
    assert diag == {"retrieval": {"linked": 1}, "scores": {"S1": {"bm25": 1.0}}}


# ----------------------------------------------------------------------------- tools
def test_find_events_unknown_counts_never_pass_a_numeric_bound():
    tb = make_toolbox()
    r = tb.find_events(sport="Judo", max_competitors=10)
    assert [e["doc_id"] for e in r["events"]] == ["E3"] and r["unknown_competitors"] == 1  # E2 (-1) is not "small"
    r = tb.find_events(sport="Judo", min_competitors=10)
    assert [e["doc_id"] for e in r["events"]] == ["E1"] and r["unknown_competitors"] == 1
    assert "unknown_competitors" not in tb.find_events(sport="Judo")


def test_find_events_include_medals_and_paging():
    tb = make_toolbox()
    r = tb.find_events(sport="Judo", include_medals=True, limit=2)
    assert r["count"] == 3 and len(r["events"]) == 2 and r["truncated"] and r["next_offset"] == 2
    assert r["events"][0]["medals"] == ["gold: Teddy Riner (FRA)"]
    assert tb.find_events(sport="Judo", offset=2, limit=2)["events"][0]["doc_id"] == "E3"


def test_link_entity_is_accent_insensitive_and_uses_whole_words():
    tb = make_toolbox()
    top = tb.link_entity("Bjorndalen")[0]
    assert top["type"] == "Athlete" and top["id"] == "Ole Einar Bjørndalen"


def test_vector_search_fuses_bm25_and_records_the_retriever():
    tb = make_toolbox()
    STATE["vector_fails"] = False
    hits = tb.vector_search("Tolliver", k=3)
    assert tb.last_retriever == "tigergraph_vector+bm25"
    assert hits[0]["doc_id"] == "d0" and "bm25" in hits[0]["retrievers"]  # rare name found lexically and by dense rank


def test_vector_search_falls_back_to_numpy_and_says_so():
    tb = make_toolbox()
    STATE["vector_fails"] = True
    try:
        tb.vector_search("anything", k=2)
        assert tb.last_retriever == "numpy_fallback+bm25" and "tigergraph_vector failed" in tb.fallback_reason
    finally:
        STATE["vector_fails"] = False


# ----------------------------------------------------------------------------- finalisation gate
def _steps(*tools, tg_tools=()):
    return [{"tool": t, "tigergraph": t in tg_tools} for t in tools]


def fin(**kw):
    return agentic.normalise_final({"status": "answered", "answer": "x", "explanation": "e", "doc_ids": ["d1"], **kw})


def test_gate_not_in_corpus_needs_a_tigergraph_lookup_and_a_text_search():
    f = fin(status="not_in_corpus", answer="", doc_ids=[])
    assert agentic.gate_problems(f, _steps("link_entity"), set())[0]  # no text search
    assert agentic.gate_problems(f, _steps("vector_search"), set())[0]  # no TigerGraph lookup recorded
    assert not agentic.gate_problems(f, _steps("find_events", "vector_search", tg_tools=("find_events",)), set())[0]


def test_gate_partial_needs_a_stated_gap():
    s = _steps("find_events", tg_tools=("find_events",))
    assert agentic.gate_problems(fin(status="partial"), s, {"d1"})[0]
    assert not agentic.gate_problems(fin(status="partial", missing_facts=["the 2020 edition"]), s, {"d1"})[0]
    assert not agentic.gate_problems(fin(status="partial", conflicts=["A says 40, B says 42"]), s, {"d1"})[0]


def test_gate_answered_needs_citations_that_were_read_and_no_gap():
    s = _steps("find_events", tg_tools=("find_events",))
    assert agentic.gate_problems(fin(), s, set())[0]            # cited d1 never appeared in a tool result
    assert not agentic.gate_problems(fin(), s, {"d1"})[0]
    assert agentic.gate_problems(fin(missing_facts=["something"]), s, {"d1"})[0]


def test_finalize_never_lets_an_unsupported_status_through():
    s = _steps("link_entity", tg_tools=("link_entity",))
    status, answer, expl, cited, _ = agentic.finalize(fin(status="not_in_corpus", answer="", doc_ids=[]), s, set())
    assert status == "partial" and answer is None and "search was not completed" in expl     # not_in_corpus without text search
    status, answer, *_ = agentic.finalize(fin(), s, set())                                  # answered, nothing read
    assert status == "partial"
    status, answer, *_ = agentic.finalize(fin(status="partial"), s, {"d1"})                 # empty gap claim, but complete and cited
    assert status == "answered" and answer == "x"
    status, answer, *_ = agentic.finalize(fin(status="not_in_corpus", answer="leftover"), _steps("find_events", "vector_search", tg_tools=("find_events",)), set())
    assert status == "not_in_corpus" and answer is None


def test_finish_keeps_a_long_list_intact():
    items = [f"item {i}" for i in range(25)]
    f = agentic.normalise_final({"status": "answered", "answer": items, "explanation": "e", "doc_ids": ["d1"]})
    assert json.loads(f["answer"]) == items
    status, answer, *_ = agentic.finalize(f, _steps("find_events", tg_tools=("find_events",)), {"d1"})
    assert status == "answered" and len(json.loads(answer)) == 25


def test_doc_ids_are_collected_from_nested_tool_results():
    out = {"table": [{"nation": "JPN", "gold_event_doc_ids": ["Q1", "Q2"]}], "events": [{"doc_id": "Q3"}], "id": "JPN"}
    assert agentic._doc_ids_in(out, set()) == {"Q1", "Q2", "Q3"}


# ----------------------------------------------------------------------------- the loop: rejection and recovery
def _scripted_run(script, forced=None):
    """Run agentic.run with a scripted model. script: list of turns, each a list of (tool, args)."""
    tb = make_toolbox()
    tg._rest = fake_rest
    turns = iter(script)

    def fake_gemini(model, system, contents, tools, json_mode, temperature, max_tokens):
        if json_mode:  # the forced final answer after the step budget
            return llm.ChatResult(text=json.dumps(forced), input_tokens=100, output_tokens=10)
        return llm.ChatResult(tool_calls=[llm.ToolCall(id=f"c{i}", name=n, args=a) for i, (n, a) in enumerate(next(turns))],
                              input_tokens=100, output_tokens=10)
    llm._call_gemini = fake_gemini
    return agentic.run("question", tb, "t")


def test_loop_rejects_unsearched_not_in_corpus_then_accepts_after_search():
    res = _scripted_run([
        [("finish", {"status": "not_in_corpus", "answer": "", "explanation": "none", "doc_ids": []})],      # rejected: nothing searched
        [("find_events", {"sport": "Judo"})],
        [("vector_search", {"query": "Tolliver"})],
        [("finish", {"status": "not_in_corpus", "answer": "", "explanation": "searched both", "doc_ids": []})],
    ])
    assert res["status"] == "not_in_corpus" and res["answer"] is None and res["gate_rejections"] == 1
    assert [s["tool"] for s in res["trace"]].count("finish_rejected") == 1
    assert res["input_tokens"] == sum(s["input_tokens"] for s in res["trace"])


def test_loop_forced_answer_cannot_claim_answered_without_evidence():
    forced = {"status": "answered", "answer": "Judo has 3 events", "explanation": "guess", "doc_ids": ["never-read"]}
    res = _scripted_run([[("find_events", {"sport": "Judo", "limit": i + 1})] for i in range(agentic.MAX_STEPS)], forced)
    assert res["stop_reason"] == "step_budget_forced_answer"
    assert res["status"] == "partial" and res["citations"] == []   # cited document never appeared in a tool result


def test_unparseable_forced_answer_is_a_system_error_not_not_in_corpus():
    res = _scripted_run([[("find_events", {"sport": "Judo", "limit": i + 1})] for i in range(agentic.MAX_STEPS)], forced="not a dict")
    assert res["status"] != "not_in_corpus" and res["error"] == "unparseable_final_answer"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:
                print("FAIL", name)
                raise
    print("SECTION 2 TESTS PASSED")
