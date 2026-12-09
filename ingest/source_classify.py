"""Classify the source records once, at ingest, and write a reviewable manifest keyed by document id.

  python -m ingest.source_classify corpus.jsonl          # writes ingest/source_manifest.json

For every document that carries a "Source:" and "Published:" header the model reads the full source string (its
parenthetical hints such as "signed", "certificate", "binding", "legacy" carry the signal), the title and the text, and
returns, against one generic rubric:
  authority_tier   1 official decision, or signed / certified / binding record
                   2 registration, entry or accreditation record
                   3 published schedule, bulletin, directory or federation notice
                   4 automated or provisional capture (scoreboard, feed, log export, access system)
                   5 news report or newsletter
                   6 blog, fan or social post, email, voice note, third-party or commercial page
  reason, source_type, effective_time (when the fact became valid; may differ from the publication time),
  entities (sport, event, athletes mentioned) and typed claims (subject, predicate, slot, value, validity, kind).
Temperature 0. The manifest is committed; a record is only re-classified when its text or the rubric version changes,
so `./build.sh` is repeatable and costs nothing once the manifest is current. The manifest is data about documents:
no question text, no question ids.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest.source_meta import source_meta  # noqa: E402
from ingest.source_links import _offset_minutes, to_utc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "ingest" / "source_manifest.json"
RUBRIC_VERSION = "4"

PREDICATES = ["medal_result", "venue", "start_time", "registered_count", "competitor_count", "disciplinary_decision",
              "incident_duration", "nation_at_games", "current_nationality", "athlete_identity", "performance_measure", "other"]

RUBRIC = f"""You classify one source record from a (fictional) sports-event corpus. Read the SOURCE line closely: its
parenthetical hints decide the authority. Return one JSON object, nothing else.

authority_tier (integer, how much weight the record deserves when sources disagree, whatever its date):
 1 = official decision, or a signed, certified, binding or ratified record issued by the body with authority over the
     fact (a jury, a competition director, a chief inspector, a games-operations assignment, a certified register)
 2 = registration, entry or accreditation record or entry certificate (who was entered or registered)
 3 = published schedule, bulletin, directory entry or federation notice
 4 = automated or provisional capture: scoreboard capture, live feed, log or sensor export, access-control system, or a draft or planning document
 5 = news report, newsletter, headline roundup, wire
 6 = blog, fan or social post, spectator note, email, voice note, third-party or commercial page, a coaching memo or model estimate

Other fields:
 reason: one short sentence naming the words in the source line or text that fixed the tier.
 source_type: two to four lowercase words (e.g. "jury decision", "scoreboard capture", "fan blog", "draft allocation").
 effective_time: when the stated fact became valid or happened, as "YYYY-MM-DD HH:MM" plus the zone as written in the
   text (e.g. "2028-07-23 22:15 PDT"); null if the text gives none. It can differ from the publication time (a record
   may state a decision effective at an earlier or later time).
 entities: {{"sport": str|null, "event": str|null (event name without the sport, e.g. "women's omnium"), "athletes": [full names mentioned]}}
 claims: the checkable facts the record states about the entities above. Each claim:
   subject: the entity the claim is about (event name with sport, or athlete full name)
   predicate: one of {PREDICATES}
   slot: a qualifier that separates claims of the same predicate: "gold", "silver" or "bronze" for medal_result;
     "scheduled" or "actual" for start_time and venue ("scheduled" = a plan, schedule, allocation, assignment or notice of
     change; "actual" = what the record says really happened, e.g. a start log); "" otherwise
   value: the claimed value, short (a name, a venue, a time with zone, a number, a duration)
   valid_from, valid_until: when the claim is valid, "YYYY-MM-DD" or null (e.g. a nationality change takes effect on a date)
   kind: "final" if the record states it as settled by the authority; "provisional" if it is a draft, a provisional capture,
     a recycled earlier value or says it is subject to change; "unverified" if it is hearsay, an estimate or a rumour;
     "absence_of_record" if it only says a log or register contains no entry (that is NOT evidence the thing did not happen).
 nation_at_games is the nation an athlete represented at the Games in question (an entry certificate, or a statement that
 results are credited to a nation, is this). current_nationality is the nationality at the time of writing: give it a
 valid_from (the date it starts, or the record's own date) so that a later transfer does not contradict an earlier Games result.
 Use predicate "registered_count" for entered or registered numbers and "competitor_count" for athletes who competed or started.
 For medal_result put the athlete's full name in value and the place in slot (one claim per medallist). For nation_at_games
 and current_nationality give the value as the three-letter NOC code when the text gives or implies it (e.g. "CZE", "NOR").
 Do not invent claims; state only what the text says. No claims for pure marketing text.
"""


def _sha(text: str) -> str:
    return hashlib.sha1((RUBRIC_VERSION + RUBRIC + text).encode("utf-8")).hexdigest()[:16]


def load_manifest(path=MANIFEST):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {}


def classify_one(doc: dict) -> dict:
    import llm
    sm = source_meta(doc)
    body = doc["text"]
    user = (f"TITLE: {doc.get('title')}\nSOURCE LINE: {sm['source']}\nPUBLISHED: {sm['published']}\n\nTEXT:\n{body[:3500]}")
    r = llm.chat([{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}],
                 temperature=0.0, max_tokens=1500, response_format={"type": "json_object"})
    try:
        data = json.loads(r.text)
    except Exception:
        s = r.text
        data = json.loads(s[s.index("{"): s.rindex("}") + 1])
    return data


def _clean(data: dict, doc: dict, published_raw: str) -> dict:
    tier = int(data.get("authority_tier") or 0)
    tier = tier if 1 <= tier <= 6 else 0
    eff = data.get("effective_time")
    # the zone of an effective time that names none is the zone of the record's own timestamp
    default = _offset_minutes(published_raw)
    ent = data.get("entities") or {}
    claims = []
    for c in data.get("claims") or []:
        if not isinstance(c, dict) or not c.get("predicate") or c.get("value") in (None, ""):
            continue
        pred = c["predicate"] if c["predicate"] in PREDICATES else "other"
        kind = c.get("kind") if c.get("kind") in ("final", "provisional", "unverified", "absence_of_record") else "unverified"
        value = str(c["value"])
        vu = to_utc(value, default) if pred == "start_time" and _offset_minutes(value) is not None else ""
        claims.append({"subject": str(c.get("subject") or ""), "predicate": pred, "slot": str(c.get("slot") or "").lower(),
                       "value": value, "value_utc": vu, "valid_from": (c.get("valid_from") or "")[:10],
                       "valid_until": (c.get("valid_until") or "")[:10], "kind": kind})
    return {"authority_tier": tier, "reason": str(data.get("reason") or "")[:240],
            "source_type": str(data.get("source_type") or "")[:60],
            "effective_time": str(eff)[:40] if eff else "",
            "effective_utc": to_utc(str(eff), default) if eff else "",
            "entities": {"sport": ent.get("sport") or "", "event": ent.get("event") or "",
                         "athletes": [str(a) for a in (ent.get("athletes") or [])]},
            "claims": claims}


def classify_corpus(corpus, manifest_path=MANIFEST, refresh=False):
    """Return {doc_id: record}; classify only records that are new or whose text changed."""
    manifest = load_manifest(manifest_path)
    todo = []
    for line in open(corpus, encoding="utf-8"):
        d = json.loads(line)
        sm = source_meta(d)
        if sm["is_source_record"]:
            h = _sha(d["text"])
            if refresh or manifest.get(d["doc_id"], {}).get("hash") != h:
                todo.append((d, sm, h))
    for n, (d, sm, h) in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] classifying {d['doc_id']}  {d.get('title')}")
        rec = _clean(classify_one(d), d, sm["published_raw"])
        rec["hash"] = h
        manifest[d["doc_id"]] = rec
        Path(manifest_path).write_text(json.dumps(dict(sorted(manifest.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"manifest: {len(manifest)} records ({len(todo)} classified now) -> {manifest_path}")
    return manifest


if __name__ == "__main__":
    classify_corpus(sys.argv[1] if len(sys.argv) > 1 else ROOT / "corpus.jsonl", refresh="--refresh" in sys.argv)
