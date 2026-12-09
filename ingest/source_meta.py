"""Source metadata for round two documents (headers parsed here; the authority tier comes from the manifest).

The LA 2028 source records say who published them and when; some are provisional, out of date or wrong,
and none says so about itself. We keep that metadata on the Doc vertex so the agent can weigh sources:
  source        who published it (e.g. a results service, a jury, a newspaper, a blog)
  source_type   kind of record, from the classification manifest (ingest/source_classify.py)
  authority_tier 1 (official / signed) .. 6 (blog, email, fan), set by the manifest and never by keywords
  published     publication time normalised to UTC
  synthetic     1 for the fictional LA 2028 documents

Field names are read from the JSON keys first, then from "Key: value" header lines at the top of the text.
Run `python -m ingest.source_meta corpus.jsonl` to print which keys the corpus actually uses.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ingest.source_links import to_utc  # noqa: E402

SOURCE_KEYS = ("source", "source_name", "publisher", "outlet", "author", "issued_by", "from")
TYPE_KEYS = ("source_type", "record_type", "doc_type", "document_type", "kind", "type", "category")
TIME_KEYS = ("published_at", "publication_time", "published", "publication_date", "timestamp", "issued_at",
             "as_of", "datetime", "date", "time")
HEADER_RE = re.compile(r"^([A-Za-z][A-Za-z _-]{1,30}):\s*(.+?)\s*$")

def trust_from_tier(tier: int) -> float:
    """Derived, monotone number for the Doc.trust attribute: tier 1 (official) = 1.0 ... tier 6 = 0.17; 0 = unclassified.
    The authority tier itself comes from the classification manifest (ingest/source_classify.py), never from keywords."""
    return 0.5 if not tier else round((7 - tier) / 6, 2)


def _norm_key(k):
    return re.sub(r"[^a-z]", "_", k.lower()).strip("_")


def _pick(d, keys):
    for k in keys:
        v = d.get(k)
        if v not in (None, "", [], {}):
            return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return ""


def _header(text, max_lines=12):
    out = {}
    for line in (text or "").splitlines()[:max_lines]:
        if not line.strip() or line.lstrip().startswith("["):
            continue  # blank lines and the bracketed synthetic-document notice sit above the header
        m = HEADER_RE.match(line)
        if m:
            out[_norm_key(m.group(1))] = m.group(2)
        else:
            break  # header block ends at the first line that is not "Key: value"
    return out


def normalise_time(s: str) -> str:
    """Return a sortable ISO-ish string; unknown formats are kept as they are."""
    s = (s or "").strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?", s)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        return f"{y}-{mo}-{d}T{hh or '00'}:{mm or '00'}:{ss or '00'}"
    try:
        from datetime import datetime
        for fmt in ("%d %B %Y %H:%M", "%d %B %Y", "%B %d, %Y %H:%M", "%B %d, %Y", "%d %b %Y %H:%M", "%d %b %Y"):
            try:
                return datetime.strptime(s, fmt).strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                pass
    except Exception:
        pass
    return s


def source_meta(doc: dict, manifest: dict = None) -> dict:
    meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    flat = {**{_norm_key(k): v for k, v in meta.items()}, **{_norm_key(k): v for k, v in doc.items() if k != "text"}}
    hdr = _header(doc.get("text", ""))
    source = _pick(flat, SOURCE_KEYS) or _pick(hdr, SOURCE_KEYS)
    stype = _pick(flat, TYPE_KEYS) or _pick(hdr, TYPE_KEYS)
    published = _pick(flat, TIME_KEYS) or _pick(hdr, TIME_KEYS)
    synthetic = 1 if doc.get("synthetic") is True or meta.get("synthetic") is True else 0
    is_rec = 1 if (synthetic and (source or stype) and published) else 0
    out = {"synthetic": synthetic, "source": str(source)[:200], "source_type": str(stype)[:100],
           "published_raw": str(published)[:60],
           # UTC, so records written in PDT and CET sort correctly; a value without a zone stays as written
           "published": (to_utc(str(published)) or normalise_time(str(published)))[:40],
           "is_source_record": is_rec, "authority_tier": 0, "tier_reason": "", "effective_time": ""}
    rec = (manifest or {}).get(doc.get("doc_id")) if is_rec else None
    if rec:
        out.update(authority_tier=int(rec.get("authority_tier") or 0), tier_reason=rec.get("reason", "")[:240],
                   source_type=rec.get("source_type") or out["source_type"], effective_time=rec.get("effective_utc", ""))
    out["trust"] = trust_from_tier(out["authority_tier"]) if is_rec else 1.0
    return out


if __name__ == "__main__":
    path = sys.argv[1]
    keys, hdr_keys, tiers, n, nrec = Counter(), Counter(), Counter(), 0, 0
    from ingest.source_classify import load_manifest
    man = load_manifest()
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if not d.get("synthetic"):
            continue
        n += 1
        keys.update(k for k in d if k != "text")
        hdr_keys.update(_header(d.get("text", "")).keys())
        m = source_meta(d, man)
        nrec += m["is_source_record"]
        if m["is_source_record"]:
            tiers[m["authority_tier"]] += 1
    print(f"synthetic docs: {n}, detected as source records: {nrec}")
    print("JSON keys:", dict(keys))
    print("text header keys:", dict(hdr_keys.most_common(20)))
    print("authority tiers in the manifest (0 = not classified yet):", dict(sorted(tiers.items())))
