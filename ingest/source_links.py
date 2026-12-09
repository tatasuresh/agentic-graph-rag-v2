"""Deterministic helpers for source records: time zones and entity linking. No LLM, no question text.

  to_utc(text, default_offset)   "2028-07-23 22:15 PDT (UTC−07:00)" -> "2028-07-24T05:15:00Z"
  EventResolver(events)          match a free-text event mention ("women's omnium", sport "Cycling") to Event vertices
  claim_relations(claims)        SUPERSEDES / DISPUTES edges between claims, from authority tier and effective time
"""
import re
import unicodedata

_DT = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?:[T ]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?")
_OFFSET = re.compile(r"UTC\s*([+\-−])\s*(\d{1,2})(?::?(\d{2}))?|([+\-−])(\d{2}):?(\d{2})\s*$|\bZ\b")
_ABBR = {"PDT": -7, "PST": -8, "CET": 1, "CEST": 2, "UTC": 0, "GMT": 0, "BST": 1, "EDT": -4, "EST": -5}


def _offset_minutes(s):
    """Offset in minutes from "(UTC−07:00)", "+01:00", "Z" or a zone abbreviation; None when the text has none."""
    m = _OFFSET.search(s or "")
    if m:
        if m.group(0).strip() == "Z":
            return 0
        sign, hh, mm = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(4), m.group(5), m.group(6))
        mins = int(hh) * 60 + int(mm or 0)
        return -mins if sign in "-−" else mins
    for ab, h in _ABBR.items():
        if re.search(rf"\b{ab}\b", s or ""):
            return h * 60
    return None


def to_utc(text, default_offset=None):
    """Normalise a timestamp with a zone to UTC ("YYYY-MM-DDTHH:MM:SSZ"). Sorting naive local strings is wrong across zones.
    Without a zone the value is returned as a naive string ("...", no Z) unless default_offset (minutes) is given."""
    from datetime import datetime, timedelta
    s = (text or "").strip()
    m = _DT.search(s)
    if not m:
        return ""
    y, mo, d, hh, mi, ss = m.groups()
    dt = datetime(int(y), int(mo), int(d), int(hh or 0), int(mi or 0), int(ss or 0))
    off = _offset_minutes(s[m.end():])
    if off is None:
        off = default_offset
    if off is None:
        return dt.strftime("%Y-%m-%dT%H:%M:%S")
    return (dt - timedelta(minutes=off)).strftime("%Y-%m-%dT%H:%M:%SZ")


def fold(s):
    s = unicodedata.normalize("NFKD", (s or "").replace("ø", "o").replace("Ø", "O").replace("ł", "l").replace("đ", "d"))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


_STOP = {"the", "a", "of", "at", "and", "in", "s", "event", "events", "olympic", "olympics", "summer", "games", "individual"}
_ALIASES = {"metres": "metre", "meters": "metre", "meter": "metre", "m": "metre", "womens": "women", "mens": "men",
            "woman": "women", "man": "men", "men": "men", "women": "women"}


def _toks(s):
    t = re.sub(r"(\d)([a-z])", r"\1 \2", fold(s).replace("'", " "))
    out = set()
    for w in re.findall(r"\+?[a-z0-9]+", t):
        w = _ALIASES.get(w, w)
        if w not in _STOP:
            out.add(w)
    return out


class EventResolver:
    """Match a free-text mention to Event vertices of one edition (default: the newest games in `events`).

    An event matches when the mention covers every word of the event name (gender, discipline, distance) and
    names the sport (or the sport is passed separately). Several matches are all returned, ranked by the share
    of mention words they explain, so "women's individual archery" does not match "Women's team"."""

    def __init__(self, events, year=None):
        evs = [e for e in events if e.get("year")]
        year = year or max((e["year"] for e in evs), default=None)
        self.events = [e for e in evs if e["year"] == year] if year else evs

    def resolve(self, mention, sport="", text=""):
        """Events matching `mention`. When the mention names no sport, the event's venue appearing in `text` stands in."""
        mt = _toks(f"{sport} {mention}")
        ft = " " + re.sub(r"[^a-z0-9]+", " ", fold(text)) + " "
        out = []
        for e in self.events:
            et, st = _toks(e["event"]), _toks(e["sport"])
            if not et or not et <= mt:
                continue
            venue = re.sub(r"[^a-z0-9]+", " ", fold(e.get("venue", ""))).strip()
            if not (st and st <= mt) and not (venue and f" {venue} " in ft):
                continue
            out.append((len(et | (st if st <= mt else set())) / max(len(mt), 1), e["doc_id"]))
        if not out:
            return []
        out.sort(key=lambda x: (-x[0], x[1]))
        best = out[0][0]
        return [d for s, d in out if s >= best - 1e-9]


def resolve_loose(events, text, max_ties=6):
    """Query-time linking of free text that need not name the sport: events whose whole name appears in `text`.
    The most specific (longest) event names win; if more than `max_ties` events tie the text is ambiguous and nothing is linked."""
    mt = _toks(text)
    scored = []
    for e in events:
        et, st = _toks(e["event"]), _toks(e["sport"])
        if et and et <= mt:
            scored.append((len(et) + 1.5 * len(st & mt), e["doc_id"]))
    if not scored:
        return []
    best = max(s for s, _ in scored)
    top = sorted(d for s, d in scored if s >= best - 1e-9)
    return top if len(top) <= max_ties else []


def resolve_athletes(text, names):
    """Athlete names (full name, accent-insensitive, whole words) that appear in `text`."""
    t = " " + re.sub(r"[^a-z0-9]+", " ", fold(text)) + " "
    found = []
    for n in names:
        nn = re.sub(r"[^a-z0-9]+", " ", fold(n)).strip()
        if len(nn) > 5 and " " in nn and f" {nn} " in t:
            found.append(n)
    return sorted(set(found))


# ---------------------------------------------------------------------------------------- claims
def _overlap(a, b):
    """Do the validity intervals [valid_from, valid_until] of two claims overlap? Missing bounds are open."""
    af, au = a.get("valid_from") or "", a.get("valid_until") or "9999"
    bf, bu = b.get("valid_from") or "", b.get("valid_until") or "9999"
    return af <= bu and bf <= au


def claim_relations(claims):
    """SUPERSEDES / DISPUTES edges between claims about the same thing (same subject, predicate and slot) whose
    values differ and whose validity intervals overlap.
      - only a claim of kind "final" can supersede; provisional, unverified, absence-of-record claims cannot
      - the more authoritative claim (lower authority_tier) supersedes the less authoritative, whatever the dates
      - among equal tiers the later effective time supersedes; equal effective times (or neither known) -> DISPUTES
      - same value: corroboration, no edge
    Returns [(from_claim_id, "SUPERSEDES"|"DISPUTES", to_claim_id)]."""
    groups = {}
    for c in claims:
        groups.setdefault((c["subject_key"], c["predicate"], c.get("slot", "")), []).append(c)
    edges = []

    def val(c):
        return c.get("value_utc") or fold(str(c["value"])).strip()  # the same instant written in two zones is one value

    for cs in groups.values():
        by_doc = {}
        for c in cs:
            by_doc.setdefault(c["doc_id"], set()).add(val(c))  # a record may list several values for one slot (a tied bronze)
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                if a["doc_id"] == b["doc_id"] or val(a) in by_doc[b["doc_id"]] or val(b) in by_doc[a["doc_id"]] or not _overlap(a, b):
                    continue
                win = None
                ta, tb = a["authority_tier"], b["authority_tier"]
                if ta != tb:
                    win = a if ta < tb else b
                else:
                    ea, eb = a.get("effective_utc") or "", b.get("effective_utc") or ""
                    if ea and eb and ea != eb:
                        win = a if ea > eb else b
                if win is not None and win["kind"] == "final":
                    lose = b if win is a else a
                    edges.append((win["claim_id"], "SUPERSEDES", lose["claim_id"]))
                else:
                    edges.append((a["claim_id"], "DISPUTES", b["claim_id"]))
    return edges
