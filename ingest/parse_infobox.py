"""Deterministic parsing of corpus documents into structured records.

Olympic event pages carry an `[Infobox Olympic event]` block with typed fields;
we parse it with regexes (no LLM), derive sport/games from the title, and split
the body into chunks for embedding.
"""
import json
import re
from pathlib import Path

CORPUS = Path(__file__).resolve().parents[1] / "corpus.jsonl"
TITLE_RE = re.compile(r"^(?P<sport>.+?) at the (?P<games>\d{4} (?:Summer|Winter) Olympics)")
FIELD_RE = re.compile(r"^  (\w+): ?(.*)$", re.M)


def load_docs(path: Path = CORPUS):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def split_infobox(text: str):
    """Return (infobox_name, fields, body). Only the first infobox block is parsed into fields."""
    head, _, body = text.partition("\n\n")
    m = re.match(r"\[(Infobox [^\]]+)\]", head)
    name = m.group(1) if m else None
    fields = {k: v.strip() for k, v in FIELD_RE.findall(head)} if name else {}
    return name, fields, (body if name else text)


def to_int(s):
    if s is None:
        return None
    m = re.search(r"\d[\d,]*", s)
    return int(m.group(0).replace(",", "")) if m else None


def parse_olympic_event(doc: dict):
    name, f, body = split_infobox(doc["text"])
    if name != "Infobox Olympic event":
        return None
    tm = TITLE_RE.match(doc["title"])
    games = tm.group("games") if tm else f.get("games", "")
    year = int(games[:4]) if games[:4].isdigit() else None
    season = "Summer" if "Summer" in games else "Winter" if "Winter" in games else ""
    medals = []
    for medal in ("gold", "silver", "bronze"):
        for suffix in ("", "2", "3"):
            ath = f.get(medal + suffix)
            if ath:
                medals.append({"medal": medal, "athlete": ath, "noc": f.get(f"{medal}NOC{suffix}", "")})
    return {
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "sport": tm.group("sport") if tm else "",
        "games": games,
        "year": year,
        "season": season,
        "event": f.get("event", ""),
        "venue": f.get("venue", ""),
        "date": f.get("date") or f.get("dates") or "",
        "competitors": to_int(f.get("competitors")),
        "nations": to_int(f.get("nations")),
        "medals": medals,
    }


def chunk_text(text: str, max_chars: int = 1800, overlap: int = 200):
    """Paragraph-aware chunking; infobox kept in the first chunk."""
    paras = [p for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- generic infobox facts
BLOCK_RE = re.compile(r"^\[(Infobox [^\]\n]+)\]\n((?:  [^\n]*(?:\n|$))*)", re.M)
_UNITS = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "lakh": 1e5, "crore": 1e7}
_SYMBOLS = {"$": "USD", "£": "GBP", "€": "EUR", "₹": "INR", "¥": "JPY"}
_MONEY_RE = re.compile(r"^\s*(?P<sym>[$£€₹¥])?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?:[-–—to]+\s*[$£€₹¥]?\s*\d[\d,]*(?:\.\d+)?)?\s*"
                       r"(?P<unit>thousand|million|billion|lakh|crore)?\b", re.I)


def parse_money(value: str):
    """'$55 million' -> (55000000.0, 'USD'); '50.9 crore' -> (509000000.0, 'INR'). Ranges use their lower bound.
    Returns None unless the value starts with a currency symbol or carries a money unit (so years and counts stay text)."""
    m = _MONEY_RE.match(value or "")
    if not m or not (m.group("sym") or m.group("unit")):
        return None
    num = float(m.group("num").replace(",", ""))
    unit = (m.group("unit") or "").lower()
    cur = _SYMBOLS.get(m.group("sym") or "") or ("INR" if unit in ("lakh", "crore") else "")
    return num * _UNITS.get(unit, 1.0), cur


def parse_facts(doc: dict):
    """Every field of every infobox block of a document as a generic key/value fact (no LLM, no per-question parsing).
    Repeated keys keep their order (`ord`), e.g. several officeholder terms: predecessor, predecessor2, ..."""
    facts = []
    for b, m in enumerate(BLOCK_RE.finditer(doc["text"])):
        for o, (k, v) in enumerate(FIELD_RE.findall(m.group(0))):
            v = v.strip()
            if not v:
                continue
            money = parse_money(v)
            facts.append({"fact_id": f"{doc['doc_id']}|{b}|{k}", "doc_id": doc["doc_id"], "infobox": m.group(1), "fkey": k,
                          "fvalue": v[:1000], "value_num": money[0] if money else -1.0,
                          "currency": money[1] if money else "", "ord": o})
    return facts


if __name__ == "__main__":
    n = 0
    for d in load_docs():
        r = parse_olympic_event(d)
        if r:
            n += 1
            if n <= 2:
                print(json.dumps(r, ensure_ascii=False, indent=1))
    print("olympic events parsed:", n)
