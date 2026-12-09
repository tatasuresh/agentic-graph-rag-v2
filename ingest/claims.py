"""Build Claim vertices and the SUPERSEDES / DISPUTES / ABOUT edges from the source manifest. Deterministic given the manifest.

  build_source_graph(docs, manifest, events, athlete_names) -> {"docs": {...}, "claims": [...], "relations": [...], "about": [...], "about_athlete": [...]}

A Claim is one checkable statement taken from one source record: (subject, predicate, slot, value) with its own validity
interval, the record's authority tier, its effective time, and a kind (final, provisional, unverified, absence_of_record).
The manifest is produced once by ingest/source_classify.py and committed, so this step needs no LLM and no network.
"""
import re

from ingest.source_links import EventResolver, claim_relations, fold, resolve_athletes

_PLACE = {"1": "gold", "1st": "gold", "first": "gold", "gold": "gold", "2": "silver", "2nd": "silver", "second": "silver",
          "silver": "silver", "3": "bronze", "3rd": "bronze", "third": "bronze", "bronze": "bronze"}
_ATHLETE_PREDICATES = {"nation_at_games", "current_nationality", "athlete_identity", "disciplinary_decision"}


def _looks_like_person(s):
    return bool(re.match(r"^[^\W\d_]+(?:[\s'\-.][^\W\d_]+)+$", s or "", re.U)) and fold(s).strip() not in _PLACE


def _normalise_medal(c):
    """medal_result is stored as (event, slot=place, value=athlete) however the record phrased it
    ("Smith, 3", "gold: Smith", "Smith = bronze")."""
    value, subject, slot = c["value"].strip(), c["subject"].strip(), c.get("slot", "")
    if fold(value) in _PLACE and _looks_like_person(subject):
        return subject, _PLACE[fold(value)] if not slot else slot
    if slot in _PLACE.values() or fold(slot) in _PLACE:
        return value, _PLACE.get(fold(slot), slot)
    return value, slot


def link_doc(doc_entities, title, text, resolver):
    sport, event = doc_entities.get("sport", ""), doc_entities.get("event", "")
    for mention, sp in ((event, sport), (title, ""), (f"{sport} {event}", "")):
        if mention:
            hits = resolver.resolve(mention, sp, text)
            if hits:
                return hits
    return []


def build_source_graph(docs, manifest, events, athlete_names, medals=None):
    """docs: {doc_id: {"title", "text", "published_utc"}} for source records only.
    medals: {event_id: set(athlete names)}; a record that names athletes but no event is linked to the event(s) where most
    of those athletes medalled (same edition)."""
    resolver = EventResolver(events)
    claims, about, about_ath, doc_rows = [], [], [], {}
    for doc_id, rec in sorted(manifest.items()):
        d = docs.get(doc_id)
        if not d:
            continue
        ent = rec.get("entities") or {}
        evs = link_doc(ent, d["title"], d["text"], resolver)
        aths = sorted(set(resolve_athletes(d["text"], athlete_names)) | set(a for a in ent.get("athletes", []) if a in athlete_names))
        if not evs and aths and medals:
            cover = {e: len(set(aths) & medals.get(e, set())) for e in {x["doc_id"] for x in resolver.events}}
            top = max(cover.values(), default=0)
            evs = sorted(e for e, n in cover.items() if n == top and n >= 1)
        for e in evs:
            about.append((doc_id, e))
        for a in aths:
            about_ath.append((doc_id, a))
        doc_rows[doc_id] = {"events": evs, "athletes": aths}
        eff = rec.get("effective_utc") or d["published_utc"]
        for i, c in enumerate(rec.get("claims", [])):
            pred, subject, value, slot = c["predicate"], c["subject"], c["value"], c.get("slot", "")
            if pred == "medal_result":
                value, slot = _normalise_medal(c)
            ev = evs[0] if len(evs) == 1 else ""
            if pred in _ATHLETE_PREDICATES:
                key = fold(subject).strip()
            elif ev:
                key = ev
            else:
                key = fold(subject).strip()
            claims.append({"claim_id": f"{doc_id}:{i}", "doc_id": doc_id, "subject": subject, "subject_key": key,
                           "event_id": ev, "predicate": pred, "slot": slot, "value": value, "value_utc": c.get("value_utc", ""),
                           "valid_from": c.get("valid_from", ""), "valid_until": c.get("valid_until", ""),
                           "effective_utc": eff, "published_utc": d["published_utc"],
                           "authority_tier": rec["authority_tier"], "kind": c["kind"]})
    rel = claim_relations(claims)
    superseded = {t for _, r, t in rel if r == "SUPERSEDES"}
    disputed = {x for f, r, t in rel if r == "DISPUTES" for x in (f, t)}
    for c in claims:
        c["status"] = "superseded" if c["claim_id"] in superseded else "disputed" if c["claim_id"] in disputed else "current"
    return {"docs": doc_rows, "claims": claims, "relations": rel, "about": about, "about_athlete": about_ath}
