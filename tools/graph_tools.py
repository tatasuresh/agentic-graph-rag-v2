"""Retrieval / graph tools shared by the pipelines.

Each tool is owned by a named specialised agent so traces can report which agent acted:
  EntityLinker      -> link_entity
  Retriever         -> vector_search, get_chunks (document text read from TigerGraph Chunk vertices)
  SourceInspector   -> source_records (round two: dated, attributed LA 2028 records, filtered in TigerGraph)
  GraphTraverser    -> get_event, previous_games, previous_edition
  Aggregator        -> find_events (filter / count / rank over typed Event attributes in TigerGraph)
  EvidenceEvaluator -> check_evidence (LLM, in agent pipeline)

Round two: the Aggregator and GraphTraverser tools run installed GSQL queries (ingest/queries.gsql); the Retriever fuses
TigerGraph native vector search (numpy fallback, always recorded) with BM25 by reciprocal rank fusion.
"""
import difflib
import json
import math
import os
import re
import threading
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import tg
from ingest.source_links import resolve_athletes, resolve_loose
from llm import embed

RESULTS = Path(__file__).resolve().parents[1] / "results"


_STOP = {"to", "and", "the", "at", "of", "on", "in"}


_WORD = re.compile(r"[a-z0-9]+")


def _toks(s):
    return {t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if t not in _STOP}


def _fold(s):
    """Lower-case and strip accents, so Bjørndalen/Bjorndalen and Éphémère/Ephemere compare equal."""
    s = unicodedata.normalize("NFKD", (s or "").replace("ø", "o").replace("Ø", "O").replace("ł", "l").replace("đ", "d"))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


_EVENT_NOISE = {"category", "event", "events", "competition", "the", "s", "individual", "olympic", "olympics"}


def _event_key(event, sport=""):
    """Normalised key of an event name, so editions spelled differently compare equal:
    "Women's judo 78 kg category" == "Women's 78 kg", "Men's +100kg" == "Men's +100 kg". The sport words are dropped."""
    t = re.sub(r"(\d)([a-z])", r"\1 \2", _fold(event))
    sport_words = set(_WORD.findall(_fold(sport)))
    toks = [w for w in re.findall(r"\+?[a-z0-9]+", t.replace("'", " ")) if w not in _EVENT_NOISE and w not in sport_words]
    return " ".join(sorted(toks))


def _page(items, offset=0, limit=40):
    """Slice a result list and say so when it was cut, so the agent can ask for the next page instead of guessing."""
    offset, limit = max(int(offset or 0), 0), max(int(limit or 40), 1)
    part = items[offset:offset + limit]
    meta = {"total": len(items)}
    if offset + limit < len(items):
        meta.update(truncated=True, shown=len(part), next_offset=offset + limit)
    return part, meta


def _neg(t):
    """Sort key that puts later ISO times first inside an ascending sort."""
    return tuple(-ord(ch) for ch in t)


def _squash(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())




_BM25_STOP = {"the", "of", "and", "in", "at", "to", "a", "an", "is", "was", "for", "on", "by", "with", "as", "that", "it"}


class BM25:
    """Small deterministic BM25 over the chunk texts (no dependency). Rare names are exactly what dense search misses."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.post = defaultdict(list)  # term -> [(doc index, tf)]
        self.len = []
        for i, t in enumerate(texts):
            toks = [w for w in _WORD.findall(_fold(t)) if w not in _BM25_STOP]
            self.len.append(len(toks))
            for w, c in Counter(toks).items():
                self.post[w].append((i, c))
        self.n = len(texts)
        self.avg = (sum(self.len) / self.n) if self.n else 1.0

    def search(self, query, k=30):
        scores = defaultdict(float)
        for w in set(_WORD.findall(_fold(query))) - _BM25_STOP:
            plist = self.post.get(w)
            if not plist:
                continue
            idf = math.log(1 + (self.n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, tf in plist:
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


class Toolbox:
    def __init__(self):
        self.chunks = [json.loads(l) for l in open(RESULTS / "chunks.jsonl", encoding="utf-8")]
        self.emb = np.load(RESULTS / "chunk_emb.npy")
        self._check_index()
        self._cid = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.bm25 = BM25([c["title"] + " " + c["text"] for c in self.chunks])
        self.vector_backend = os.getenv("VECTOR_BACKEND", "tigergraph").lower()  # "tigergraph" or "numpy"
        self._tl = threading.local()  # per-thread: questions run concurrently on one Toolbox
        self._names = None
        self._events_all = None

    @property
    def last_retriever(self):
        """Which retriever served this thread's latest search (the agent copies it into the trace step)."""
        return getattr(self._tl, "retriever", None)

    @last_retriever.setter
    def last_retriever(self, v):
        self._tl.retriever = v

    @property
    def fallback_reason(self):
        return getattr(self._tl, "reason", None)

    @fallback_reason.setter
    def fallback_reason(self, v):
        self._tl.reason = v

    def _check_index(self):
        """Refuse an index built with another model or dimension, or for other chunks (run ./build.sh)."""
        import llm
        mp = RESULTS / "chunk_emb.meta.json"
        if not mp.exists():
            raise RuntimeError("results/chunk_emb.meta.json is missing: the embedding index has no recorded model. Run ./build.sh corpus.jsonl")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        want = (llm.embed_model(), llm.embed_dim())
        if (meta["model"], meta["dim"]) != want or self.emb.shape != (len(self.chunks), want[1]):
            raise RuntimeError(f"embedding index mismatch: index is {meta['model']}/{meta['dim']} with shape {self.emb.shape}, "
                               f"config is {want[0]}/{want[1]} with {len(self.chunks)} chunks. Run ./build.sh corpus.jsonl")
        self._check_build_manifest(want)

    def _check_build_manifest(self, want):
        """results/build_manifest.json must describe the corpus, chunks and embedding model in use (set
        SKIP_BUILD_MANIFEST=1 only in tests)."""
        if os.getenv("SKIP_BUILD_MANIFEST") == "1":
            return
        from ingest import build_manifest as bm
        m = bm.load()
        if m is None:
            raise RuntimeError("results/build_manifest.json is missing. Run ./build.sh corpus.jsonl (or python -m ingest.build_manifest corpus.jsonl)")
        corpus = os.getenv("CORPUS_PATH") or (RESULTS.parent / "corpus.jsonl")
        problems = bm.validate(m, want[0], want[1], len(self.chunks), bm.sha256_file(RESULTS / "chunks.jsonl"), corpus)
        if problems:
            raise RuntimeError("build manifest does not match: " + "; ".join(problems) + ". Run ./build.sh corpus.jsonl")

    # ------------------------------------------------------------------ Retriever
    def _dense(self, q, k, sources_only=False):
        """Top-k chunks by cosine similarity: TigerGraph native vector search, numpy as an explicit fallback.
        Returns ([(chunk index, similarity)], retriever label); the reason for a fallback is kept in self.fallback_reason."""
        self.fallback_reason = None
        if self.vector_backend == "tigergraph":
            try:
                name = "source_chunk_vector_search" if sources_only else "chunk_vector_search"
                res = tg.run_query(name, body={"qv": [float(x) for x in q], "k": int(k)})
                dist = next(r["distances"] for r in res if "distances" in r)
                out = [(self._cid[cid], 1.0 - float(d)) for cid, d in dist.items() if cid in self._cid]
                if out:
                    out.sort(key=lambda x: -x[1])  # the vertex list is not ordered by distance; the map is the truth
                    return out[:k], "tigergraph_vector"
            except Exception as e:  # recorded below: a fallback is never silent
                reason = f"tigergraph_vector failed: {str(e)[:120]}"
            else:
                reason = "tigergraph_vector returned no rows"
        else:
            reason = "VECTOR_BACKEND=numpy"
        qq = np.asarray(q, dtype=np.float32)
        qq = qq / (np.linalg.norm(qq) + 1e-9)
        sims = self.emb @ qq
        if sources_only:
            mask = np.array([bool(c.get("is_source_record")) for c in self.chunks])
            sims = np.where(mask, sims, -2.0)
        idx = np.argsort(-sims)[:k]
        self.fallback_reason = reason
        return [(int(i), float(sims[i])) for i in idx], "numpy_fallback"

    def vector_search(self, query: str, k: int = 5):
        """Hybrid retrieval: dense (TigerGraph vector search) and BM25, fused by reciprocal rank fusion (k=60)."""
        q = embed(query)[0]
        dense, label = self._dense(q, max(k * 4, 20))
        lex = self.bm25.search(query, max(k * 4, 20))
        score, via = defaultdict(float), defaultdict(list)
        for rank, (i, _) in enumerate(dense):
            score[i] += 1.0 / (60 + rank)
            via[i].append(label)
        for rank, (i, _) in enumerate(lex):
            score[i] += 1.0 / (60 + rank)
            via[i].append("bm25")
        dsim = dict(dense)
        self.last_retriever = f"{label}+bm25"
        top = sorted(score, key=lambda i: (-score[i], i))[:k]
        return [{**self.chunks[i], "score": round(dsim.get(i, 0.0), 4), "fused": round(score[i], 4), "retrievers": via[i]} for i in top]

    def get_chunks(self, doc_id: str, max_chars: int = 3000):
        """Document text from TigerGraph (Doc -HAS_CHUNK-> Chunk), with the Doc's source metadata.
        If TigerGraph returns nothing the local copy of the same chunks is used and the result says so."""
        rows = tg.vertices("Chunk", filter=f'doc_id="{doc_id}"', limit=200)
        origin = "tigergraph"
        if rows:
            rows.sort(key=lambda r: r["attributes"]["idx"])
            text = "\n".join(r["attributes"]["text"] for r in rows)
        else:  # REST filters can miss ids with unusual characters
            origin = "local_fallback"
            text = "\n".join(c["text"] for c in self.chunks if c["doc_id"] == doc_id)
            if not text:
                return {"error": f"no document {doc_id}"}
        out = {"doc_id": doc_id, "text": text[:max_chars], "source": origin}
        if len(text) > max_chars:
            out["truncated"] = True
            out["total_chars"] = len(text)
        meta = self.doc_meta(doc_id)
        if meta.get("is_source_record"):
            out["source_record"] = {k: meta.get(k) for k in ("source", "source_type", "authority_tier", "tier_reason", "published", "effective_time")}
        return out

    def doc_meta(self, doc_id: str):
        v = tg.vertices("Doc", vid=doc_id)
        return v[0]["attributes"] if v else {}

    def verify_docs(self, doc_ids):
        """Keep only cited doc_ids that exist as Doc vertices in TigerGraph (drops invented citations)."""
        ids = [d for d in dict.fromkeys(doc_ids) if d]
        if not ids:
            return []
        res = tg.run_query("docs_exist", body={"ids": ids})   # one TigerGraph call for all the citations
        found = {x["attributes"]["doc_id"] if "attributes" in x else x["doc_id"] for r in res for x in r.get("docs", [])}
        return [d for d in ids if d in found]

    # ------------------------------------------------------------- SourceInspector
    def _resolve_entities(self, text):
        """Events (LA 2028 edition, by whole event name) and athletes (full names) mentioned in free text, from TigerGraph names."""
        if self._events_all is None:
            self._events_all = [dict(v["attributes"], doc_id=v["v_id"]) for v in
                                tg.vertices("Event", limit=5000, select="sport,event,year,venue")]
            yr = max((e["year"] for e in self._events_all if e.get("year")), default=None)
            self._events_all = [e for e in self._events_all if e.get("year") == yr]
        names = [label for vt, _id, label, _f, _t in self._load_names() if vt == "Athlete"]
        return resolve_loose(self._events_all, text), resolve_athletes(text, names)

    def source_records(self, about: str, k: int = 6):
        """Round two: the dated, attributed source records about a topic, each with its authority tier and why it was selected.
        Candidates, in this order: (1) records linked by ABOUT edges to the events / athletes named in `about`
        (TigerGraph query source_docs_about; ALL of them are returned: they are few and the decisive one may look
        unlike the question), (2) records matching names, dates and ids lexically (BM25), (3) similar chunks (vector search
        restricted to source records). Lexical and similarity add at most `k` records beyond the linked ones.
        Linked records come first, each group ordered most authoritative first, then latest effective time."""
        docs = {r["v_id"]: r["attributes"] for r in
                tg.vertices("Doc", filter="is_source_record=1", limit=5000,
                            select="title,source,source_type,published,authority_tier,tier_reason,effective_time")}
        if not docs:
            return {"count": 0, "records": [], "note": "no source records in the graph"}
        why, score = defaultdict(list), {}
        evs, aths = self._resolve_entities(about)
        articles = []
        if evs or aths:
            res = tg.run_query("source_docs_about", body={"event_ids": evs, "athletes": aths})
            part = {k2: v for r in res for k2, v in r.items()}
            for did, links in (part.get("linked") or {}).items():
                for ln in sorted(links):
                    why[did].append("linked:" + ln)
            articles = [{"doc_id": a["attributes"]["doc_id"], "title": a["attributes"]["title"]} for a in part.get("event_articles", [])]
        lex = []
        for i, sc in self.bm25.search(about, 400):
            c = self.chunks[i]
            if c.get("is_source_record") and c["doc_id"] in docs and c["doc_id"] not in [d for d, _ in lex]:
                lex.append((c["doc_id"], sc))
        q = embed(about)[0]
        hits, label = self._dense(q, max(k * 4, 24), sources_only=True)
        self.last_retriever = label
        sim = []
        for i, s_ in hits:
            c = self.chunks[i]
            if c["doc_id"] in docs and c["doc_id"] not in [d for d, _ in sim]:
                sim.append((c["doc_id"], s_))
        linked = set(why)
        budget = k if not linked else max(2, k // 2)  # records beyond the linked ones: fewer when the entity link already found some
        extra = 0
        for tag, lst in (("lexical", lex), ("similarity", sim)):
            for did, sc in lst:
                if did in linked or did in why or extra < budget:
                    if did not in linked and did not in why:
                        extra += 1
                    why[did].append(tag)
                    score.setdefault(did, {})[tag] = round(sc, 3)
        recs = []
        for did in why:
            a = docs[did]
            txt = "\n".join(c["text"] for c in self.chunks if c["doc_id"] == did)
            recs.append({"doc_id": did, "title": a.get("title"), "source": a.get("source"), "source_type": a.get("source_type"),
                         "authority_tier": a.get("authority_tier"), "tier_reason": a.get("tier_reason"),
                         "published_utc": a.get("published"), "effective_utc": a.get("effective_time") or None,
                         "selected_because": why[did], "scores": score.get(did, {}), "text": txt[:1200]})
        # linked records first (they are about this entity), then the rest; inside each group the most authoritative first
        recs.sort(key=lambda r: (0 if any(w.startswith("linked:") for w in r["selected_because"]) else 1,
                                 r["authority_tier"] or 9, _neg(r["effective_utc"] or r["published_utc"] or "")))
        return {"count": len(recs), "records": recs, "event_articles": articles,
                "retrieval": {"resolved_events": evs, "resolved_athletes": aths, "linked": len(linked),
                              "lexical_candidates": len(lex), "similarity_candidates": len(sim)},
                "how_to_weigh": "authority_tier 1 = official or signed decision ... 6 = blog, fan or email. The more authoritative "
                                "record outranks the others whatever their dates; among equal tiers the latest effective_utc wins "
                                "(not the latest publication: a later page may repeat older data). If equally authoritative records "
                                "disagree and nothing settles it, report both and use status partial. A log with no entry is not "
                                "proof that something did not happen."}

    def claims_about(self, about: str):
        """Typed claims (subject, predicate, slot, value) about the events / athletes named in `about`, read from TigerGraph
        (Claim vertices with SUPERSEDES and DISPUTES edges): which claim is current, which was superseded and by what."""
        evs, aths = self._resolve_entities(about)
        claims, rels = {}, set()
        runs = [{"event_id": e} for e in evs] + [{"subject_contains": a} for a in aths]
        if not runs and 3 <= len(about.strip()) <= 60:
            runs = [{"subject_contains": about.strip().lower()}]
        for params in runs:
            res = tg.run_query("claims_about", **params)
            part = {k2: v for r in res for k2, v in r.items()}
            for c in part.get("claims", []):
                claims[c["attributes"]["claim_id"]] = c["attributes"]
            rels.update(part.get("relations", []))
        groups = defaultdict(list)
        for c in claims.values():
            groups[(c["event_id"] or c["subject"], c["predicate"], c["slot"])].append(c)
        out = []
        for (subj, pred, slot), cs in sorted(groups.items(), key=lambda x: str(x[0])):
            cs.sort(key=lambda c: (c["authority_tier"] or 9, _neg(c["effective_utc"] or "")))
            out.append({"about": subj, "predicate": pred, "slot": slot or None,
                        "claims": [{k2: c[k2] for k2 in ("claim_id", "doc_id", "value", "kind", "authority_tier", "effective_utc",
                                                         "published_utc", "valid_from", "valid_until", "status") if c.get(k2) not in ("", None)}
                                   for c in cs]})
        part_, meta = _page(out, 0, 40)
        return {"resolved_events": evs, "resolved_athletes": aths, "groups": part_, **meta,
                "relations": sorted(r.replace("|", " ") for r in rels)[:80],
                "how_to_read": "status current = nothing more authoritative contradicts it; superseded = a final claim from a more "
                               "authoritative (or, at equal tier, later) record replaced it; disputed = equally authoritative "
                               "records disagree. Claims of kind unverified or absence_of_record are not facts."}

    # ---------------------------------------------------------------- EntityLinker
    def _load_names(self):
        if self._names is None:
            names = []
            for vt in ("Sport", "Games", "Venue", "Nation", "Athlete"):
                for v in tg.vertices(vt, limit=20000):
                    names.append((vt, v["v_id"], v["v_id"]))
            for v in tg.vertices("Event", limit=5000, select="title"):
                names.append(("Event", v["v_id"], v["attributes"]["title"]))
            self._names = [(vt, vid, label, _fold(label), set(_WORD.findall(_fold(label)))) for vt, vid, label in names]
        return self._names

    @staticmethod
    def _norm(s):
        return re.sub(r"[^a-z0-9 ]", " ", _fold(s))

    def link_entity(self, text: str, types=("Sport", "Games", "Venue", "Event", "Athlete", "Nation"), k: int = 5):
        """Fuzzy, accent-insensitive match of free text to graph names. Nation ids are NOC codes (e.g. JPN)."""
        t = self._norm(text)
        toks = set(t.split())
        scored = []
        for vt, vid, label, _f, ltoks in self._load_names():
            if vt not in types or not ltoks:
                continue
            ln = self._norm(label)
            overlap = len(toks & ltoks) / len(ltoks)          # how much of the name the text covers
            qcover = len(toks & ltoks) / len(toks) if toks else 0  # how much of the text the name covers (a surname alone)
            substr = 1.0 if ln.strip() and f" {ln.strip()} " in f" {t} " else 0.0  # whole words, so "jor" is not in "bjorndalen"
            if vt in ("Athlete", "Nation") and not substr and max(overlap, qcover) < 0.5:
                continue  # many names: skip the slow edit-distance on clear non-matches
            ratio = difflib.SequenceMatcher(None, t, ln).ratio() if len(t) < 120 else 0
            partial = 0.85 * qcover if vt == "Athlete" and qcover == 1 else 0
            scored.append((max(substr, 0.9 * overlap, ratio, partial), vt, vid, label))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        return [{"type": vt, "id": vid, "label": label, "score": round(s, 2)} for s, vt, vid, label in scored[:k]]

    # ------------------------------------------------------------------ Aggregator
    def find_events(self, sport=None, games=None, year=None, season=None, min_competitors=None,
                    max_competitors=None, min_nations=None, max_nations=None, venue=None, date_contains=None,
                    name_contains=None, sort_by=None, descending=True, limit=40, offset=0, count_only=False,
                    include_medals=False):
        """Filter / count / rank events. Exact sport, games, year and season filters run inside TigerGraph
        (installed query events_filter, medals included in the same call); the fuzzy ones (venue, date, title) run on that
        small result. Unknown competitor/nation counts are stored as -1: they never pass a numeric bound, and are reported."""
        m = re.match(r"\s*(\d{4})\s+(Summer|Winter)", games or "")
        if m:
            year, season = year or int(m.group(1)), season or m.group(2)
        res = tg.run_query("events_filter", sport=sport or "", games=games or "", year=int(year or 0), season=season or "",
                           with_medals=1 if include_medals else 0)
        rows = [{**r["attributes"], "doc_id": r["v_id"]} for r in res[0]["events"]]
        if venue:  # whitespace/punctuation/accent-insensitive: the corpus has typos like "TechnologyUniversity"
            fv = _squash(_fold(venue))
            rows = [r for r in rows if fv in _squash(_fold(r["venue"])) or _squash(_fold(r["venue"])) in fv]
        narrowed = False
        if date_contains:  # token-subset match, so "August 12, 2008" matches "12 August 2008" and "3 to 4 August"
            want = _toks(date_contains)
            rows = [r for r in rows if want and want <= (_toks(r["date"]) | {str(r["year"])})]
            exact = [r for r in rows if _toks(r["date"]) | {str(r["year"])} == want | {str(r["year"])}
                     and (not venue or _squash(venue) == _squash(r["venue"]))]
            if exact and len(exact) < len(rows):
                rows, narrowed = exact, True
        if name_contains:
            nc = _fold(name_contains)
            rows = [r for r in rows if nc in _fold(r["title"])]
        out = {}
        for field, lo, hi in (("competitors", min_competitors, max_competitors), ("nations", min_nations, max_nations)):
            if lo is None and hi is None:
                continue
            unknown = [r for r in rows if r[field] is None or r[field] < 0]
            out[f"unknown_{field}"] = len(unknown)  # events whose count is not recorded: neither small nor large
            rows = [r for r in rows if r[field] is not None and r[field] >= 0
                    and (lo is None or r[field] > lo) and (hi is None or r[field] < hi)]
        if sort_by in ("competitors", "nations", "year"):
            rows = [r for r in rows if r[sort_by] is not None and r[sort_by] >= 0]
            rows.sort(key=lambda r: (r[sort_by], r["doc_id"]), reverse=bool(descending))
        out["count"] = len(rows)
        if narrowed:
            out["note_exact"] = "narrowed to events whose recorded date and venue match exactly"
        if not count_only:
            page, meta = _page(rows, offset, limit)
            out["events"] = [self._compact_event(r, include_medals) for r in page]
            out.update({k: v for k, v in meta.items() if k != "total"})
        return out

    @staticmethod
    def _compact_event(r, with_medals):
        e = {"doc_id": r["doc_id"], "title": r["title"], "competitors": r["competitors"], "nations": r["nations"],
             "date": r["date"], "venue": r["venue"]}
        if with_medals:
            order = {"gold": 0, "silver": 1, "bronze": 2}
            e["medals"] = sorted(r.get("medals") or [], key=lambda s: (order.get(s.split(":")[0], 3), s))
        return e

    def medals_by_nation(self, sport: str, games: str, medal: str = None, limit=60, offset=0):
        """Medal table of one sport at one Games, computed in TigerGraph (installed query medals_by_nation)."""
        r = tg.run_query("medals_by_nation", sport=sport, games=games)[0]
        table = defaultdict(lambda: {"gold": [], "silver": [], "bronze": []})
        for kind in ("gold", "silver", "bronze"):
            for noc, evs in r[kind].items():
                table[noc][kind] = sorted(evs)
        rows = [{"nation": n, "gold": len(v["gold"]), "silver": len(v["silver"]), "bronze": len(v["bronze"]),
                 "total": sum(len(x) for x in v.values()),
                 "gold_event_doc_ids": v["gold"]} for n, v in table.items()]
        key = medal if medal in ("gold", "silver", "bronze") else None
        rows.sort(key=lambda x: ((-x[key], -x["gold"], -x["total"]) if key else (-x["gold"], -x["silver"], -x["bronze"]), x["nation"]))
        page, meta = _page(rows, offset, limit)
        out = {"sport": sport, "games": games, "events_in_sport": r["events_in_sport"], "nations": len(rows), "table": page}
        out.update({k: v for k, v in meta.items() if k != "total"})
        if key:
            top = rows[0][key] if rows else 0
            out["leaders_by_" + key] = [x["nation"] for x in rows if x[key] == top and top]
        return out

    def event_series(self, sport: str, event_name: str, season: str = None):
        """One named event across all Games, oldest first, with the editions that have the most and fewest nations.
        Event names are matched on a normalised key (installed query event_series returns the sport's events)."""
        rows = tg.run_query("event_series", sport=sport, season=season or "")[0]["editions"]
        want = _event_key(event_name, sport)
        eds = sorted(({**e["attributes"], "doc_id": e["v_id"]} for e in rows
                      if _event_key(e["attributes"]["event"], sport) == want), key=lambda e: (e["year"], e["doc_id"]))
        out = {"sport": sport, "event": event_name, "editions": [
            {"doc_id": e["doc_id"], "games": e["games"], "event_name": e["event"], "nations": e["nations"],
             "competitors": e["competitors"], "venue": e["venue"], "date": e["date"], "gold": e["gold"]} for e in eds]}
        for field in ("nations", "competitors"):
            known = [e for e in eds if e[field] is not None and e[field] >= 0]
            if known:
                hi, lo = max(e[field] for e in known), min(e[field] for e in known)
                out[f"most_{field}"] = {"value": hi, "games": [e["games"] for e in known if e[field] == hi]}
                out[f"fewest_{field}"] = {"value": lo, "games": [e["games"] for e in known if e[field] == lo]}
            out[f"unknown_{field}"] = [e["games"] for e in eds if e[field] is None or e[field] < 0]
        if not eds:
            near = sorted({e["attributes"]["event"] for e in rows if want and set(want.split()) & set(_event_key(e["attributes"]["event"], sport).split())})
            out["note"] = "no event with that name in this sport; similar names: " + "; ".join(near[:12])
        return out

    def athlete_medals(self, name: str):
        """Every medal of one athlete (installed query athlete_medals; uses the reverse edge Athlete -> Event)."""
        r = tg.run_query("athlete_medals", name=name)[0]["medals"]
        meds = sorted(({**m["attributes"], "doc_id": m["v_id"]} for m in r), key=lambda m: (m["year"], m["doc_id"]))
        out = {"athlete": name, "count": sum(len(m["medal"]) for m in meds),
               "medals": [{"doc_id": m["doc_id"], "games": m["games"], "year": m["year"], "sport": m["sport"],
                           "event": m["event"], "medal": ",".join(m["medal"])} for m in meds]}
        if not meds:
            out["note"] = "no medals recorded under that exact name: try link_entity(types=['Athlete']) for the spelling"
        return out

    def repeat_champions(self, sport: str, season: str = None, min_games: int = 2, limit=60, offset=0):
        """Athletes with gold in the same event at min_games or more Games (installed query repeat_champions;
        the same event spelled differently across editions is matched on a normalised key)."""
        rows = tg.run_query("repeat_champions", sport=sport, season=season or "", min_games=int(min_games))[0]["rows"]
        grouped, label = defaultdict(set), {}
        for row in rows:
            athlete, event, games = row.split("|")
            k = (athlete, _event_key(event, sport))
            grouped[k].add(games)
            label.setdefault(k, event)
        res = [{"athlete": a, "event": label[(a, k)], "games": sorted(g)} for (a, k), g in grouped.items() if len(g) >= int(min_games)]
        res.sort(key=lambda x: (x["event"], x["athlete"]))
        page, meta = _page(res, offset, limit)
        out = {"sport": sport, "count": len(res), "champions": page}
        out.update({k: v for k, v in meta.items() if k != "total"})
        return out

    # ------------------------------------------------------------------ infobox facts
    def doc_facts(self, doc_id: str, key_contains: str = None):
        """All infobox facts of one document (installed query doc_facts), in document order."""
        r = tg.run_query("doc_facts", doc_id=doc_id)[0]["facts"]
        facts = sorted((f["attributes"] for f in r), key=lambda f: (f["infobox"], f["ord"]))
        if key_contains:
            facts = [f for f in facts if key_contains.lower() in f["key"].lower()]
        rows = [{"infobox": f["infobox"], "key": f["key"], "value": f["value"],
                 **({"value_num": f["value_num"], "currency": f["currency"]} if f["value_num"] >= 0 else {})} for f in facts]
        page, meta = _page(rows, 0, 80)
        out = {"doc_id": doc_id, "facts": page}
        out.update({k: v for k, v in meta.items() if k != "total"})
        return out

    def find_docs_by_fact(self, key: str, value_contains: str = "", infobox: str = "", min_num: float = None, limit=60, offset=0):
        """Documents whose infobox has `key` with a value containing the text (installed query find_docs_by_fact)."""
        r = tg.run_query("find_docs_by_fact", fkey=key, value_contains=value_contains, infobox=infobox,
                         min_num=-1.0 if min_num is None else float(min_num), limit_n=5000)[0]["facts"]
        rows = sorted(({"doc_id": f["attributes"]["doc_id"], "infobox": f["attributes"]["infobox"],
                        "value": f["attributes"]["value"],
                        **({"value_num": f["attributes"]["value_num"], "currency": f["attributes"]["currency"]}
                           if f["attributes"]["value_num"] >= 0 else {})} for f in r), key=lambda x: x["doc_id"])
        titles = {d["v_id"]: d["attributes"]["title"] for d in tg.vertices("Doc", limit=5000, select="title")} if rows else {}
        for x in rows:
            x["title"] = titles.get(x["doc_id"])
        page, meta = _page(rows, offset, limit)
        out = {"key": key, "count": len(rows), "docs": page}
        out.update({k: v for k, v in meta.items() if k != "total"})
        return out

    # -------------------------------------------------------------- GraphTraverser
    def get_event(self, doc_id: str):
        v = tg.vertices("Event", vid=doc_id)
        if not v:
            return {"error": f"no event {doc_id}"}
        a = v[0]["attributes"]
        medals = [{"medal": e["attributes"]["medal"], "athlete": e["to_id"], "noc": e["attributes"]["noc"]}
                  for e in tg.edges("Event", doc_id, "MEDAL", "Athlete")]
        order = {"gold": 0, "silver": 1, "bronze": 2}
        medals.sort(key=lambda m: order.get(m["medal"], 3))
        prev = [e["to_id"] for e in tg.edges("Event", doc_id, "PREV_EDITION", "Event")]
        return {"doc_id": doc_id, **a, "medals": medals, "previous_edition_doc_ids": prev}

    def previous_games(self, games: str):
        return [e["to_id"] for e in tg.edges("Games", games, "PREV_GAMES", "Games")]

    def previous_edition(self, doc_id: str):
        return [e["to_id"] for e in tg.edges("Event", doc_id, "PREV_EDITION", "Event")]
