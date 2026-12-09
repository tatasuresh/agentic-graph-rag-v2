"""Section 4 tests: claim-level evidence ledger and citation checker. No network.
    python -m pytest tests/test_section4.py     (or run directly)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import conftest  # noqa: E402,F401

from pipelines import evidence as ev  # noqa: E402


def ledger():
    L = ev.Ledger()
    L.record("get_chunks", {"doc_id": "D-OMNIUM", "text": "The women's omnium final was held at Carson Velodrome. Maja Nyborg won gold."})
    L.record("source_records", {"records": [
        {"doc_id": "S-VENUE", "title": "Venue bulletin", "text": "The omnium moved to Dignity Health Sports Park."},
        {"doc_id": "S-OTHER", "title": "Catering", "text": "Lunch is served at noon in the village."}]})
    L.record("find_events", {"count": 2, "events": [
        {"doc_id": "E-1", "title": "2012 Men's 100 metres", "nations": 70, "year": 2012},
        {"doc_id": "E-2", "title": "2016 Men's 100 metres", "nations": 78, "year": 2016}]})
    return ledger_ok(L)


def ledger_ok(L):
    return L


def final(answer, facts=None, doc_ids=()):
    return {"answer": answer, "explanation": "", "doc_ids": list(doc_ids),
            "found_facts": [{"fact": f, "doc_ids": d} for f, d in (facts or [])]}


def test_invented_id_fails():
    kept, rej = ev.check_citations(final("Maja Nyborg won gold", [("Maja Nyborg won gold", ["D-NOPE"])]), ledger())
    assert kept == [] and rej[0]["reason"].startswith("invented")


def test_unrelated_existing_id_fails():
    kept, rej = ev.check_citations(final("Maja Nyborg won gold in the omnium", [("Maja Nyborg won gold in the omnium", ["S-OTHER"])]), ledger())
    assert kept == [] and rej[0]["reason"].startswith("unrelated")


def test_contradicting_id_fails():
    L = ledger()
    f = final("The omnium was held at Carson Velodrome", [("The omnium was held at Carson Velodrome", ["S-VENUE"])])
    # the passage is about the omnium venue, so it passes the token check; the adjudicator then rejects it
    kept, rej = ev.check_citations(f, L, adjudicate=lambda items: ["contradicts"] * len(items))
    assert kept == [] and rej[0]["reason"] == "contradicts the claim"


def test_supported_multi_document_answer_passes():
    f = final("Maja Nyborg won gold at Carson Velodrome; the later bulletin moved the omnium to Dignity Health Sports Park",
              [("Maja Nyborg won gold at Carson Velodrome", ["D-OMNIUM"]),
               ("the omnium moved to Dignity Health Sports Park", ["S-VENUE"])])
    kept, rej = ev.check_citations(f, ledger(), adjudicate=lambda items: ["supports"] * len(items))
    assert kept == ["D-OMNIUM", "S-VENUE"] and rej == []


def test_id_failing_one_claim_but_supporting_another_stays():
    f = final("x", [("Maja Nyborg won gold", ["D-OMNIUM"]), ("lunch at noon", ["D-OMNIUM"])])
    kept, rej = ev.check_citations(f, ledger())
    assert kept == ["D-OMNIUM"] and rej == []


def test_top_level_ids_are_checked_against_the_answer():
    kept, rej = ev.check_citations(final("Maja Nyborg won gold", doc_ids=["D-OMNIUM", "S-OTHER", "D-GHOST"]), ledger())
    assert kept == ["D-OMNIUM"] and {r["doc_id"] for r in rej} == {"S-OTHER", "D-GHOST"}


def test_adjudicator_only_for_source_questions_or_thin_ledger():
    calls = []
    def adj(items):
        calls.append(items)
        return ["supports"] * len(items)
    L = ev.Ledger()
    L.record("get_chunks", {"doc_id": "D1", "text": "Maja Nyborg won gold"})
    f = final("Maja Nyborg won gold", [("Maja Nyborg won gold", ["D1"])])
    ev.check_citations(f, L, adjudicate=adj)
    assert calls == []                          # graph or document question with a fact ledger: no extra model call
    ev.check_citations(final("Maja Nyborg won gold", doc_ids=["D1"]), L, adjudicate=adj)
    assert len(calls) == 1                      # thin ledger (no found_facts): adjudicate
    ev.check_citations(final("Maja Nyborg won gold", [("Maja Nyborg won gold", ["D-OMNIUM"])]), ledger(), adjudicate=adj)
    assert len(calls) == 2                      # the run used source_records: adjudicate


def test_aggregate_citations_are_the_contributing_rows_and_capped():
    L = ev.Ledger()
    L.record("find_events", {"events": [{"doc_id": f"E{i}", "title": f"{2000 + i} Men's 100 metres", "nations": 70 + i} for i in range(9)]})
    f = final("9 Men's 100 metres events had 70 or more nations")
    got = ev.aggregate_citations(f, L)
    assert 0 < len(got) <= ev.MAX_AUTO_CITATIONS and set(got) <= {f"E{i}" for i in range(9)}


def test_aggregate_citations_empty_when_nothing_overlaps():
    assert ev.aggregate_citations(final("completely different zebra topic"), ledger()) == []


def test_adjudicator_failure_never_rejects():
    def boom(*a, **k):
        raise RuntimeError("down")
    items = [{"claim": "c", "passage": "p"}] * 2
    assert ev.llm_adjudicator(boom)(items) == ["supports", "supports"]


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); n += 1
    print(f"SECTION 4 TESTS PASSED ({n})")
