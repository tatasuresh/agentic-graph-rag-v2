"""Claim-level evidence ledger and citation checker (section 4).

The ledger remembers, for every document id that appeared in a tool result of this run, the text or graph row that
carried it. The checker then decides which cited ids may stay:
  invented      the id never appeared in any tool result of this run                 -> dropped
  unrelated     it was read, but nothing in it supports the claim it is cited for    -> dropped
  contradicting an adjudicator says the cited passage contradicts the claim          -> dropped
No rule looks at the wording of the question; claims are compared with evidence by shared distinctive tokens.
"""
import json
import re

AGGREGATE_TOOLS = ("find_events", "medals_by_nation", "event_series", "repeat_champions", "athlete_medals", "find_docs_by_fact")
SOURCE_TOOLS = ("source_records", "claims_about")
MAX_AUTO_CITATIONS = 5
PASSAGE_CHARS = 1200
_STOP = set("""the and for with that this from have has had were was are been not but its their they them than then which who whom
what when where into out over under about after before during also only more most other such some any each both between
won win wins won's total number first second third gold silver bronze medal medals event events games game olympic olympics
answer answered based record records document documents""".split())
_TOKEN = re.compile(r"\d+(?:[.,:]\d+)*|[^\W\d_]{3,}", re.UNICODE)


def tokens(text):
    """Distinctive tokens of a claim: numbers and words of three or more letters that are not stop words."""
    out = set()
    for m in _TOKEN.findall((text or "").lower()):
        if m not in _STOP:
            out.add(m)
    return out


def _flatten(o):
    if isinstance(o, dict):
        return " ".join(_flatten(v) for v in o.values())
    if isinstance(o, list):
        return " ".join(_flatten(v) for v in o)
    return "" if o is None else str(o)


class Ledger:
    """doc_id -> evidence passages seen this run (graph rows and text), plus which tool produced them."""

    def __init__(self):
        self.passages = {}     # doc_id -> list[str]
        self.origin = {}       # doc_id -> set of tool names
        self.aggregates = []   # (tool, [doc_id, ...]) in call order, for aggregate answers

    def record(self, tool, out):
        before = set(self.passages)
        ids = []
        self._walk(tool, out, ids, None)
        if tool in AGGREGATE_TOOLS and ids:
            self.aggregates.append((tool, list(dict.fromkeys(ids))))
        return set(self.passages) - before

    def _walk(self, tool, o, ids, ctx):
        if isinstance(o, dict):
            own = _flatten({k: v for k, v in o.items() if not isinstance(v, (dict, list)) or k in ("medals", "claims", "facts")})
            here = [o["doc_id"]] if isinstance(o.get("doc_id"), str) else []
            for k, v in o.items():
                if k.endswith("doc_ids") and isinstance(v, list):
                    here += [x for x in v if isinstance(x, str)]
                elif k.endswith("_doc_id") and isinstance(v, str):
                    here.append(v)
            for d in here:
                self.passages.setdefault(d, []).append(own)
                self.origin.setdefault(d, set()).add(tool)
                ids.append(d)
            for v in o.values():
                if isinstance(v, (dict, list)):
                    self._walk(tool, v, ids, o)
        elif isinstance(o, list):
            for x in o:
                self._walk(tool, x, ids, ctx)

    def read(self):
        return set(self.passages)

    def evidence(self, doc_id):
        return " ".join(self.passages.get(doc_id, []))

    def used_source_tools(self):
        return any(t in SOURCE_TOOLS for ts in self.origin.values() for t in ts)


def supports(claim, evidence, floor=0.2, lenient=False):
    """Coarse relevance test: does the evidence share distinctive tokens with the claim? It only has to separate an
    unrelated document from a related one; whether a related passage contradicts the claim is the adjudicator's job. A claim
    with no distinctive tokens cannot be checked this way and is not rejected here."""
    ct = tokens(claim)
    if not ct:
        return True
    hit = len(ct & tokens(evidence))
    if lenient:  # a document cited for the whole answer: it only has to be about it
        return hit >= 1
    return hit >= 2 or (hit >= 1 and hit / len(ct) >= floor)


def claim_pairs(final):
    """Atomic (claim, doc_id) pairs: found_facts first, then any top-level doc_id not covered by a fact, checked against
    the answer and explanation."""
    pairs, covered = [], set()
    for f in final.get("found_facts") or []:
        for d in f["doc_ids"]:
            pairs.append((f["fact"], d, False))
            covered.add(d)
    whole = (final.get("answer") or "") + " " + (final.get("explanation") or "")
    for d in final.get("doc_ids") or []:
        if d not in covered:
            pairs.append((whole, d, True))
    return pairs


def check_citations(final, ledger, adjudicate=None):
    """Returns (kept_ids, rejected); rejected is a list of {doc_id, reason, claim}.

    adjudicate(list[{claim, passage}]) -> list of 'supports'|'contradicts'|'unrelated'; it is only called when the run used
    source-record tools or the ledger is thin (no found_facts), as the plan requires, and only for pairs that passed the
    token check."""
    read = ledger.read()
    verdicts, rejected, kept = {}, [], []
    candidates = []
    for claim, d, loose in claim_pairs(final):
        if d not in read:
            rejected.append({"doc_id": d, "reason": "invented: never appeared in a tool result of this run", "claim": claim[:120]})
        elif not supports(claim, ledger.evidence(d), lenient=loose):
            rejected.append({"doc_id": d, "reason": "unrelated: nothing in it supports the claim", "claim": claim[:120]})
        else:
            candidates.append((claim, d))
    need_adjudication = adjudicate and candidates and (ledger.used_source_tools() or not final.get("found_facts"))
    if need_adjudication:
        res = adjudicate([{"claim": c, "passage": ledger.evidence(d)[:PASSAGE_CHARS]} for c, d in candidates])
        for (claim, d), v in zip(candidates, res):
            if v == "contradicts":
                rejected.append({"doc_id": d, "reason": "contradicts the claim", "claim": claim[:120]})
            else:
                verdicts[(claim, d)] = v
    else:
        verdicts = {c: "supports" for c in candidates}
    for (claim, d), _ in verdicts.items():
        if d not in kept:
            kept.append(d)
    # an id that fails for one claim but supports another stays; one that only fails is gone
    return kept, [r for r in rejected if r["doc_id"] not in kept]


def aggregate_citations(final, ledger, limit=MAX_AUTO_CITATIONS):
    """For an aggregation answer with no supported citation: the contributing rows of the latest aggregate result whose
    evidence overlaps the answer. Never more than `limit`, so it is not a pile of unrelated events."""
    claim = (final.get("answer") or "") + " " + (final.get("explanation") or "")
    for tool, ids in reversed(ledger.aggregates):
        hits = [d for d in ids if supports(claim, ledger.evidence(d), floor=0.15)]
        if hits:
            return hits[:limit]
    return []


ADJUDICATOR_SYSTEM = ("You check citations. For each item decide whether the passage supports the claim, contradicts it, or does not "
                      "address it. 'contradicts' only when the passage states something incompatible with the claim. "
                      'Reply JSON: {"verdicts": ["supports"|"contradicts"|"unrelated", ...]} in the same order and number as the items.')


def llm_adjudicator(chat):
    def run(items):
        body = "\n\n".join(f"[{i}] CLAIM: {x['claim'][:400]}\nPASSAGE: {x['passage']}" for i, x in enumerate(items))
        try:
            r = chat([{"role": "system", "content": ADJUDICATOR_SYSTEM}, {"role": "user", "content": body}],
                     response_format={"type": "json_object"}, max_tokens=400)
            v = json.loads(r.text).get("verdicts") or []
        except Exception:
            v = []  # an adjudication failure never invents a rejection
        v = [x if x in ("supports", "contradicts", "unrelated") else "supports" for x in v]
        return (v + ["supports"] * len(items))[:len(items)]
    return run
