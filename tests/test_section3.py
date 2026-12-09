"""Section 3 tests: source authority, time zones, claims and recall of source_records. No network.

The claim chains are built from the committed classification manifest (ingest/source_manifest.json, keyed by document
id) and the real synthetic records in corpus.jsonl, so they test the fixtures of the real records, not a toy.
    python -m pytest tests/test_section3.py     (or run directly)
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import conftest  # noqa: E402,F401
import numpy as np  # noqa: E402

import llm  # noqa: E402
import tg  # noqa: E402
from ingest import source_meta as sm_mod  # noqa: E402
from ingest.claims import build_source_graph  # noqa: E402
from ingest.source_classify import load_manifest  # noqa: E402
from ingest.source_links import EventResolver, claim_relations, resolve_loose, to_utc  # noqa: E402
from tools import graph_tools  # noqa: E402
from tools.graph_tools import Toolbox  # noqa: E402

MANIFEST = load_manifest()
CORPUS = ROOT / "corpus.jsonl"

EVENTS = [  # the LA 2028 events the source records are about (same fields as the Event vertices)
    {"doc_id": "E-OMNIUM", "sport": "Cycling", "event": "Women's omnium", "year": 2028, "venue": "Carson Velodrome"},
    {"doc_id": "E-100M", "sport": "Athletics", "event": "Men's 100 metres", "year": 2028, "venue": "Los Angeles Memorial Coliseum"},
    {"doc_id": "E-AP10", "sport": "Shooting", "event": "Women's 10 metre air pistol", "year": 2028, "venue": "Prado Shooting Range"},
    {"doc_id": "E-ARCH", "sport": "Archery", "event": "Women's individual", "year": 2028, "venue": "Prado Shooting Range"},
    {"doc_id": "E-OLD", "sport": "Athletics", "event": "Men's 100 metres", "year": 2016, "venue": "Estadio Olimpico"},
]
ATHLETES = ["Maja Nyborg", "Sipho Asante-Mensah", "Aurélien Bouchardy", "Ondřej Bondarchuk", "Haoran Jing", "Zuzana Dvořáček"]
MEDALS = {"E-100M": {"Ondřej Bondarchuk", "Haoran Jing", "Sipho Asante-Mensah"}, "E-OMNIUM": {"Maja Nyborg"}}


def _graph():
    docs = {}
    for line in open(CORPUS, encoding="utf-8"):
        d = json.loads(line)
        if d["doc_id"] in MANIFEST:
            m = sm_mod.source_meta(d, MANIFEST)
            docs[d["doc_id"]] = {"title": d["title"], "text": d["text"], "published_utc": m["published"]}
    return build_source_graph(docs, MANIFEST, EVENTS, ATHLETES, MEDALS)


G = _graph()
CLAIMS = {c["claim_id"]: c for c in G["claims"]}


def _rel(frm_doc, rel, to_doc):
    return any(r == rel and CLAIMS[f]["doc_id"] == frm_doc and CLAIMS[t]["doc_id"] == to_doc for f, r, t in G["relations"])


# ------------------------------------------------------------------------------ time and tiers
def test_times_are_normalised_to_utc_across_zones():
    assert to_utc("2028-07-23 22:15 PDT (UTC−07:00)") == "2028-07-24T05:15:00Z"
    assert to_utc("2029-02-10 14:00 CET (UTC+01:00)") == "2029-02-10T13:00:00Z"
    assert to_utc("2028-07-15 18:30 PDT") == to_utc("2028-07-16 01:30 UTC")  # the same instant in two zones
    assert to_utc("2028-07-15") == "2028-07-15T00:00:00"  # no zone: stays naive, never pretended to be UTC


def test_every_source_record_is_classified_and_no_keyword_table_remains():
    assert len(MANIFEST) == 39 and all(1 <= r["authority_tier"] <= 6 and r["reason"] for r in MANIFEST.values())
    assert not hasattr(sm_mod, "TRUST_TIERS") and not hasattr(sm_mod, "trust_of")


def test_signed_or_certified_records_outrank_drafts_blogs_and_tourism_pages():
    t = {k: v["authority_tier"] for k, v in MANIFEST.items()}
    assert t["SYN-LA28-S030"] == 1 and t["SYN-LA28-S031"] == 1 and t["SYN-LA28-S038"] == 1
    assert t["SYN-LA28-S037"] > t["SYN-LA28-S030"] and t["SYN-LA28-S005"] > t["SYN-LA28-S030"]
    assert t["SYN-LA28-S013"] >= 5 and t["SYN-LA28-S016"] >= 5          # fan blog, spectator blog
    assert t["SYN-LA28-S010"] <= 2 and t["SYN-LA28-S004"] == 1         # entry certificate, signed participation certificate


# ------------------------------------------------------------------------------ claim chains (the four public scenarios)
def test_omnium_venue_final_assignment_supersedes_draft_and_recycled_tourism_page():
    assert _rel("SYN-LA28-S030", "SUPERSEDES", "SYN-LA28-S037")
    assert _rel("SYN-LA28-S030", "SUPERSEDES", "SYN-LA28-S005")      # the July 27 page repeats draft v0.7 and must not win
    cur = [c for c in G["claims"] if c["predicate"] == "venue" and c["event_id"] == "E-OMNIUM" and c["status"] == "current"]
    assert [c["value"] for c in cur] == ["Carson Velodrome"]


def test_100m_bronze_official_decision_beats_scoreboard_and_later_blog():
    assert _rel("SYN-LA28-S031", "SUPERSEDES", "SYN-LA28-S011")
    assert _rel("SYN-LA28-S031", "SUPERSEDES", "SYN-LA28-S016")      # the July 24 blog is later but a blog
    cur = [c["value"] for c in G["claims"] if c["event_id"] == "E-100M" and c["predicate"] == "medal_result" and c["slot"] == "bronze" and c["status"] == "current"]
    assert cur == ["Sipho Asante-Mensah"]
    assert MANIFEST["SYN-LA28-S031"]["effective_utc"] == "2028-07-24T05:15:00Z"


def test_registered_and_competing_counts_are_different_claims():
    s4 = {c["predicate"]: c["value"] for c in G["claims"] if c["doc_id"] == "SYN-LA28-S004"}
    assert s4["registered_count"] == "42" and s4["competitor_count"] == "40"
    assert not any(CLAIMS[f]["doc_id"] == CLAIMS[t]["doc_id"] for f, _, t in G["relations"])
    # the newsletter that says "42 shooters lined up" is a lower-tier competitor_count; the signed certificate supersedes it
    assert _rel("SYN-LA28-S004", "SUPERSEDES", "SYN-LA28-S024")


def test_unverified_pause_durations_are_disputed_and_absence_of_record_is_not_proof():
    assert _rel("SYN-LA28-S003", "DISPUTES", "SYN-LA28-S027") or _rel("SYN-LA28-S027", "DISPUTES", "SYN-LA28-S003")
    assert not any(r == "SUPERSEDES" and CLAIMS[f]["doc_id"] == "SYN-LA28-S028" for f, r, t in G["relations"])
    s28 = [c for c in G["claims"] if c["doc_id"] == "SYN-LA28-S028"]
    assert s28 and all(c["kind"] == "absence_of_record" for c in s28)


def test_nationality_at_the_games_is_not_contradicted_by_a_later_transfer():
    at_games = [c for c in G["claims"] if c["subject"] == "Maja Nyborg" and c["predicate"] == "nation_at_games"]
    now = [c for c in G["claims"] if c["subject"] == "Maja Nyborg" and c["predicate"] == "current_nationality"]
    assert at_games and now and all(c["status"] == "current" for c in at_games)


# ------------------------------------------------------------------------------ pure claim logic and linking
def _c(i, doc, tier, value, eff="", kind="final", pred="venue", **kw):
    return {"claim_id": i, "doc_id": doc, "subject_key": "x", "predicate": pred, "slot": "", "value": value, "value_utc": "",
            "authority_tier": tier, "kind": kind, "effective_utc": eff, **kw}


def test_equal_tier_latest_effective_wins_and_equal_time_is_disputed():
    rel = claim_relations([_c("a", "d1", 3, "A", "2028-01-01T00:00:00Z"), _c("b", "d2", 3, "B", "2028-02-01T00:00:00Z")])
    assert rel == [("b", "SUPERSEDES", "a")]
    assert claim_relations([_c("a", "d1", 3, "A"), _c("b", "d2", 3, "B")]) == [("a", "DISPUTES", "b")]


def test_a_provisional_claim_never_supersedes_and_same_value_is_corroboration():
    assert claim_relations([_c("a", "d1", 1, "A", kind="provisional"), _c("b", "d2", 5, "B")]) == [("a", "DISPUTES", "b")]
    assert claim_relations([_c("a", "d1", 1, "A"), _c("b", "d2", 5, "a")]) == []


def test_tied_slot_values_in_one_record_are_not_conflicts():
    a1, a2 = _c("a1", "d1", 1, "Delaunay", pred="medal_result"), _c("a2", "d1", 1, "Wroblewski", pred="medal_result")
    b = _c("b", "d2", 6, "Delaunay", pred="medal_result")
    assert claim_relations([a1, a2, b]) == []


def test_event_resolver_needs_the_whole_event_name_and_the_edition():
    r = EventResolver(EVENTS)
    assert r.resolve("women's omnium", "Cycling") == ["E-OMNIUM"]
    assert r.resolve("men's 100 metres final", "athletics") == ["E-100M"]      # 2028 only, not the 2016 edition
    assert r.resolve("women's individual", "Cycling") == []                    # another sport
    assert resolve_loose(EVENTS[:4], "where was the women's omnium moved") == ["E-OMNIUM"]
    assert resolve_loose(EVENTS[:4], "weather in Los Angeles") == []


# ------------------------------------------------------------------------------ source_records recall and honesty
def _rec(did, text, tier, pub, eff=""):
    return did, {"title": did, "source": "s", "source_type": "t", "published": pub, "authority_tier": tier,
                 "tier_reason": "r", "effective_time": eff}, text


SRC = [_rec("PROV", "Draft allocation. Women's omnium, 24-26 July: Long Beach Arena.", 4, "2028-06-15T20:00:00Z"),
       _rec("FINAL", "Final assignment v1.0 replaces the earlier draft. Carson Velodrome, 24-26 July.", 1, "2028-07-01T16:00:00Z"),
       _rec("NOISE", "Women's 25 metre pistol starters record.", 1, "2028-07-27T18:30:00Z")]
STATE = {"dense_fails": False}


class Resp:
    def __init__(self, data):
        self.status_code, self._d, self.text = 200, data, json.dumps(data)

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


def fake_rest(method, path, **kw):
    p = path.split("?")[0].split("/")
    if p[1] == "query":
        if p[3] == "source_docs_about":  # FINAL is linked to the omnium by an ABOUT edge, whatever its text says
            return Resp({"error": False, "results": [{"docs": []}, {"event_articles": [{"v_id": "E-OMNIUM", "attributes": {"doc_id": "E-OMNIUM", "title": "Cycling - Women's omnium"}}]},
                                                     {"linked": {"PROV": ["event:E-OMNIUM"], "FINAL": ["event:E-OMNIUM"]}}]})
        if p[3] == "source_chunk_vector_search":  # similarity only finds the provisional draft and the noise
            return Resp({"error": False, "results": [{"Res": []}, {"distances": {"PROV#0": 0.1, "NOISE#0": 0.4}}]})
        raise AssertionError(path)
    if p[3] == "vertices" and p[4] == "Doc":
        return Resp({"results": [{"v_id": d, "attributes": a} for d, a, _ in SRC]})
    if p[3] == "vertices" and p[4] == "Event":
        return Resp({"results": [{"v_id": e["doc_id"], "attributes": {**e, "title": e["event"]}} for e in EVENTS]})
    if p[3] == "vertices" and p[4] == "Athlete":
        return Resp({"results": [{"v_id": n, "attributes": {}} for n in ATHLETES]})
    if p[3] == "vertices":
        return Resp({"results": []})
    raise AssertionError(path)


def make_toolbox():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "results").mkdir()
    chunks = [{"chunk_id": f"{d}#0", "doc_id": d, "title": d, "idx": 0, "text": t, "is_source_record": 1} for d, _, t in SRC]
    with open(tmp / "results" / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    np.save(tmp / "results" / "chunk_emb.npy", np.eye(len(chunks), 4, dtype=np.float32))
    (tmp / "results" / "chunk_emb.meta.json").write_text(json.dumps({"model": "fake-embed", "dim": 4, "rows": len(chunks)}))
    graph_tools.RESULTS = tmp / "results"
    tg._rest = fake_rest
    llm._embed_call = lambda model, texts, task_type, dim: [[1.0, 0.0, 0.0, 0.0] for _ in texts]
    return Toolbox()


def test_source_records_returns_the_decisive_record_even_when_it_is_not_similar_or_lexical():
    tb = make_toolbox()
    out = tb.source_records("women's omnium venue", k=1)
    by = {r["doc_id"]: r for r in out["records"]}
    assert "PROV" in by and "FINAL" in by                                   # both the provisional and the decisive record
    assert by["FINAL"]["selected_because"] == ["linked:event:E-OMNIUM"]     # selected only through the ABOUT link, and it says so
    assert by["PROV"]["selected_because"][0] == "linked:event:E-OMNIUM" and "similarity" in by["PROV"]["selected_because"]
    assert out["retrieval"]["resolved_events"] == ["E-OMNIUM"] and out["retrieval"]["linked"] == 2
    assert out["event_articles"][0]["doc_id"] == "E-OMNIUM"
    ids = [r["doc_id"] for r in out["records"]]
    assert ids.index("FINAL") < ids.index("PROV")                           # most authoritative first inside the linked group
    assert all("authority_tier" in r and "published_utc" in r for r in out["records"])


def test_source_records_does_not_cut_linked_records_at_k():
    tb = make_toolbox()
    out = tb.source_records("women's omnium venue", k=1)
    assert {"PROV", "FINAL"} <= {r["doc_id"] for r in out["records"]}


def test_get_chunks_marks_the_local_fallback_and_never_looks_like_a_tigergraph_read():
    tb = make_toolbox()
    out = tb.get_chunks("FINAL")                                            # the fake graph has no Chunk vertices: local copy
    assert out["source"] == "local_fallback" and "Carson" in out["text"]


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"SECTION 3 TESTS PASSED ({n})")
