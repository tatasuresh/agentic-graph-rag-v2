"""Judge tests (no network): every question is scored, not_in_corpus counts, partial needs its gap, errors are not 'wrong'."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import conftest  # noqa: E402,F401

from eval import judge_round2 as jr  # noqa: E402

TMP = Path(tempfile.mkdtemp())
GOLD = [
    {"qid": "a", "question": "list?", "status": "answered", "answer": [{"x": 1}, {"x": 2}], "gold_doc_ids": ["D1", "D2"]},
    {"qid": "b", "question": "one?", "status": "answered", "answer": "Riner", "gold_doc_ids": ["D3"]},
    {"qid": "c", "question": "absent?", "status": "not_in_corpus", "answer": None, "gold_doc_ids": []},
    {"qid": "d", "question": "partial?", "status": "partial", "answer": {"found": [1], "not_in_corpus": [2]}, "gold_doc_ids": ["D4"]},
    {"qid": "e", "question": "boom?", "status": "answered", "answer": "z", "gold_doc_ids": []},
]
ANS = [
    {"qid": "a", "status": "answered", "answer": "1,2,3", "explanation": "", "citations": ["D1", "X"]},          # extra item
    {"qid": "b", "status": "answered", "answer": "Riner", "explanation": "", "citations": ["D3"]},
    {"qid": "c", "status": "answered", "answer": "invented", "explanation": "", "citations": []},                # invention: wrong
    {"qid": "d", "status": "partial", "answer": "1", "explanation": "2 is missing", "citations": ["D4"]},
    {"qid": "e", "status": "answered", "answer": "z", "explanation": "", "citations": []},
]
JUDGE = {
    "list?": {"reference_facts": [{"fact": "1", "found": True}, {"fact": "2", "found": True}], "system_facts_total": 3, "system_facts_wrong": 1, "failure_reason": "extra_items"},
    "one?": {"reference_facts": [{"fact": "Riner", "found": True}], "system_facts_total": 1, "system_facts_wrong": 0, "failure_reason": "none"},
    "partial?": {"reference_facts": [{"fact": "1", "found": True}], "system_facts_total": 1, "system_facts_wrong": 0, "gap_stated": True, "failure_reason": "none"},
}


class R:
    def __init__(self, t):
        self.text = t


def fake_chat(messages, **k):
    body = messages[0]["content"]
    for q, j in JUDGE.items():
        if f"Question: {q}" in body:
            return R(json.dumps(j))
    raise RuntimeError("judge provider down")     # question e


def _files():
    q, a = TMP / "q.jsonl", TMP / "answers_public.jsonl"
    q.write_text("".join(json.dumps(g) + "\n" for g in GOLD))
    a.write_text("".join(json.dumps(r) + "\n" for r in ANS))
    return q, a


def test_all_questions_scored_not_in_corpus_counts_and_judge_error_is_not_wrong():
    q, a = _files()
    s = jr.run(q, a, "judge-x", None, chat=fake_chat)
    assert s["questions"] == 5 and s["scored"] == 4 and s["judge_failures"] == ["e"]
    j = {x["qid"]: x for x in map(json.loads, open(TMP / "answers_public.judged.jsonl"))}
    assert j["c"]["correct"] is False and j["c"]["failure_reason"] == "wrong_status"     # the invented not_in_corpus counts
    assert j["b"]["correct"] is True and j["d"]["correct"] is True                     # partial with its gap stated
    assert j["a"]["correct"] is False and j["a"]["failure_reason"] == "extra_items" and j["a"]["precision"] == 0.667
    assert j["e"]["correct"] is None and "judge provider down" in j["e"]["judge_error"]
    assert s["accuracy_pct"] == 40.0                     # 2 of all 5 questions: the judge failure is not silently dropped
    assert s["by_style"]["not_in_corpus"] == {"correct": 0, "total": 1} and s["by_style"]["partial"] == {"correct": 1, "total": 1}
    assert s["by_failure_reason"] == {"extra_items": 1, "wrong_status": 1}


def test_partial_without_its_gap_and_wrong_status_fail():
    g = GOLD[3]
    j = {"reference_facts": [{"fact": "1", "found": True}], "system_facts_total": 1, "system_facts_wrong": 0, "gap_stated": False}
    assert jr.decide(g, {"status": "partial"}, j)["failure_reason"] == "gap_not_stated"
    assert jr.decide(g, {"status": "answered"}, {**j, "gap_stated": True})["failure_reason"] == "wrong_status"


def test_system_error_line_is_never_correct_and_citations_are_scored():
    assert jr.decide(GOLD[1], {"status": "error", "error": "x"}, {})["failure_reason"] == "system_error"
    assert jr.cite_scores(["D1", "X"], ["D1", "D2"]) == (0.5, 0.5) and jr.cite_scores([], []) == (None, None)


def test_manual_override_is_applied_and_reported():
    q, a = _files()
    m = TMP / "manual.json"
    m.write_text(json.dumps({"overrides": {"a": {"correct": True, "reason": "extra item is a valid synonym"}}}))
    s = jr.run(q, a, "judge-x", str(m), chat=fake_chat)
    assert s["manual_overrides_applied"] == ["a"] and s["accuracy_pct"] == 60.0 and "1 manual" in s["method"]


def test_same_model_is_recorded_as_not_independent():
    import os
    os.environ["JUDGE_MODEL"] = ""          # a real .env may set it
    q, a = _files()
    s = jr.run(q, a, None, None, chat=fake_chat)
    assert s["judge_independent_of_system_model"] is False and "not independent" in s["method"]


def test_claude_judge_uses_the_anthropic_backend_and_is_independent():
    assert jr.pick_chat("claude-opus-5-5") is jr.anthropic_chat and jr.pick_chat("gemini-x") is jr.llm.chat
    assert jr.pick_chat("claude-opus-5-5", fake_chat) is fake_chat
    q, a = _files()
    s = jr.run(q, a, "claude-opus-5-5", None, chat=fake_chat)
    assert s["judge_provider"] == "anthropic" and s["judge_independent_of_system_model"] is True and "anthropic" in s["method"]
    import os
    old = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        jr.anthropic_chat([{"role": "user", "content": "x"}], model="claude-opus-5-5")
        raise AssertionError("must need the key")
    except RuntimeError as e:
        assert "ANTHROPIC_API_KEY" in str(e)
    finally:
        if old:
            os.environ["ANTHROPIC_API_KEY"] = old


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); n += 1
    print(f"JUDGE TESTS PASSED ({n})")
