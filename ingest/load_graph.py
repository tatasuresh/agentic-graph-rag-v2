"""Load the corpus into TigerGraph and build the local chunk-embedding index.

Usage:  python -m ingest.load_graph [--skip-embed] [--skip-graph]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tg  # noqa: E402
from ingest.parse_infobox import CORPUS, chunk_text, load_docs, parse_facts, parse_olympic_event, split_infobox  # noqa: E402
from ingest.claims import build_source_graph  # noqa: E402
from ingest.source_classify import classify_corpus, load_manifest  # noqa: E402
from ingest.source_meta import source_meta  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
BATCH = 400


VERTEX_TYPES = ("Claim", "Fact", "Chunk", "Doc", "Event", "Athlete", "Nation", "Venue", "Sport", "Games")


def clear_graph(confirm):
    """--rebuild: delete every vertex (and with it every edge) of the graph and the local index files, so that a rebuild
    from a changed corpus leaves no stale documents. Refuses unless `confirm` equals the graph name."""
    if confirm != tg.GRAPH:
        raise SystemExit(f"--rebuild deletes ALL data in graph {tg.GRAPH}. Re-run with --confirm-graph {tg.GRAPH} to proceed.")
    for vt in VERTEX_TYPES:
        r = tg._rest("DELETE", f"/graph/{tg.GRAPH}/vertices/{vt}", timeout=600)
        if r.status_code >= 400:
            raise SystemExit(f"could not clear {vt}: {r.status_code} {r.text[:200]}")
        print(f"cleared {vt}")
    for f in ("chunks.jsonl", "chunk_emb.npy", "chunk_emb.meta.json", "build_manifest.json"):
        (RESULTS / f).unlink(missing_ok=True)


def flush(vs, es):
    tg.upsert(vs or None, es or None)


def build_graph(corpus=CORPUS):
    docs = list(load_docs(corpus))
    events = [e for e in (parse_olympic_event(d) for d in docs) if e]
    print(f"{len(docs)} docs, {len(events)} olympic events")

    # --- Doc + Chunk + HAS_CHUNK -------------------------------------------------------
    chunks_meta = []
    # authority tiers and claims come from the classification manifest (ingest/source_classify.py); new or changed
    # records are classified now, everything else is read from the committed file
    manifest = classify_corpus(corpus) if (os.getenv("SKIP_CLASSIFY") != "1") else load_manifest()
    src_docs = {}
    batch_v, batch_e = defaultdict(dict), {}
    n = 0
    for d in tqdm(docs, desc="docs/chunks"):
        name, _, _ = split_infobox(d["text"])
        sm = source_meta(d, manifest)
        if sm["is_source_record"]:
            src_docs[d["doc_id"]] = {"title": d.get("title", ""), "text": d["text"], "published_utc": sm["published"]}
        sm.pop("published_raw", None)
        batch_v["Doc"][d["doc_id"]] = {"title": d.get("title", ""), "doctype": name or "article", **sm}
        for i, ch in enumerate(chunk_text(d["text"])):
            cid = f"{d['doc_id']}#{i}"
            batch_v["Chunk"][cid] = {"doc_id": d["doc_id"], "idx": i, "text": ch}
            batch_e.setdefault("Doc", {}).setdefault(d["doc_id"], {}).setdefault("HAS_CHUNK", {}).setdefault("Chunk", {})[cid] = {}
            chunks_meta.append({"chunk_id": cid, "doc_id": d["doc_id"], "title": d.get("title", ""), "idx": i, "text": ch,
                                "is_source_record": sm["is_source_record"]})
        n += 1
        if n % 150 == 0:
            flush(batch_v, batch_e)
            batch_v, batch_e = defaultdict(dict), {}
    flush(batch_v, batch_e)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks_meta:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(chunks_meta)} chunks")

    # --- generic infobox facts (every infobox block except Olympic events, which have typed Event vertices) ------
    fv, fe, nf, total = defaultdict(dict), {}, 0, 0
    for d in tqdm(docs, desc="facts"):
        for f in parse_facts(d):
            if f["infobox"] == "Infobox Olympic event":
                continue
            fv["Fact"][f["fact_id"]] = {k: v for k, v in f.items() if k != "fact_id"}
            fe.setdefault("Doc", {}).setdefault(d["doc_id"], {}).setdefault("HAS_FACT", {}).setdefault("Fact", {})[f["fact_id"]] = {}
            nf += 1
            total += 1
            if nf % 400 == 0:
                flush(fv, fe)
                fv, fe = defaultdict(dict), {}
    flush(fv, fe)
    print(f"{total} infobox facts")

    # --- Olympic entities ----------------------------------------------------------------
    games_seen = {}
    for e in events:
        games_seen[e["games"]] = {"year": e["year"] or 0, "season": e["season"]}
    # chronological chain per season -> PREV_GAMES
    by_season = defaultdict(list)
    for g, a in games_seen.items():
        by_season[a["season"]].append((a["year"], g))
    games_edges = {"Games": {}}
    for season, lst in by_season.items():
        lst.sort()
        for (_, prev), (_, cur) in zip(lst, lst[1:]):
            games_edges["Games"].setdefault(cur, {}).setdefault("PREV_GAMES", {}).setdefault("Games", {})[prev] = {}
    flush({"Games": {g: a for g, a in games_seen.items()}}, games_edges)

    # PREV_EDITION: same sport + event within the same season, previous year available
    key_map = defaultdict(list)
    for e in events:
        key_map[(e["sport"], e["season"], e["event"].strip().lower())].append(e)
    prev_edition = {}
    for lst in key_map.values():
        lst.sort(key=lambda x: x["year"] or 0)
        for p, c in zip(lst, lst[1:]):
            prev_edition[c["doc_id"]] = p["doc_id"]

    vs, es, n = defaultdict(dict), {}, 0
    for e in tqdm(events, desc="events"):
        did = e["doc_id"]
        vs["Event"][did] = {"title": e["title"], "sport": e["sport"], "event": e["event"], "games": e["games"],
                            "year": e["year"] or 0, "season": e["season"], "venue": e["venue"], "date_str": e["date"],
                            "competitors": e["competitors"] if e["competitors"] is not None else -1,
                            "nations": e["nations"] if e["nations"] is not None else -1}
        if e["sport"]:
            vs["Sport"][e["sport"]] = {}
        if e["venue"]:
            vs["Venue"][e["venue"]] = {}
        ev = es.setdefault("Event", {}).setdefault(did, {})
        ev.setdefault("IN_GAMES", {}).setdefault("Games", {})[e["games"]] = {}
        if e["sport"]:
            ev.setdefault("IN_SPORT", {}).setdefault("Sport", {})[e["sport"]] = {}
        if e["venue"]:
            ev.setdefault("HELD_AT", {}).setdefault("Venue", {})[e["venue"]] = {}
        if did in prev_edition:
            ev.setdefault("PREV_EDITION", {}).setdefault("Event", {})[prev_edition[did]] = {}
        for m in e["medals"]:
            vs["Athlete"][m["athlete"]] = {}
            # one edge per (event, athlete); medal type is an edge attribute
            ev.setdefault("MEDAL", {}).setdefault("Athlete", {})[m["athlete"]] = {"medal": m["medal"], "noc": m["noc"]}
            # reverse edge (Athlete -> Event): lets GSQL walk an athlete's career without scanning events
            es.setdefault("Athlete", {}).setdefault(m["athlete"], {}).setdefault("MEDAL_OF", {}).setdefault("Event", {})[did] = {"medal": m["medal"], "noc": m["noc"]}
            if m["noc"]:
                vs["Nation"][m["noc"]] = {}
                ev.setdefault("MEDAL_NATION", {}).setdefault("Nation", {})[m["noc"]] = {"medal": m["medal"]}
        es.setdefault("Doc", {}).setdefault(did, {}).setdefault("IS_EVENT", {}).setdefault("Event", {})[did] = {}
        n += 1
        if n % 100 == 0:
            flush(vs, es)
            vs, es = defaultdict(dict), {}
    flush(vs, es)
    print("graph loaded")

    # --- source records: Claim vertices, ABOUT edges, SUPERSEDES / DISPUTES (from the manifest, deterministic) -----------
    athletes = {m["athlete"] for e in events for m in e["medals"]}
    medals = {e["doc_id"]: {m["athlete"] for m in e["medals"]} for e in events}
    ev_rows = [{"doc_id": e["doc_id"], "sport": e["sport"], "event": e["event"], "year": e["year"], "venue": e["venue"]} for e in events]
    sg = build_source_graph(src_docs, manifest, ev_rows, athletes, medals)
    vs, es = defaultdict(dict), {}
    for c in sg["claims"]:
        cid = c["claim_id"]
        vs["Claim"][cid] = {k: v for k, v in c.items() if k != "claim_id"}
        ce = es.setdefault("Claim", {}).setdefault(cid, {})
        ce.setdefault("CLAIM_FROM", {}).setdefault("Doc", {})[c["doc_id"]] = {}
        if c["event_id"]:
            ce.setdefault("CLAIM_ABOUT", {}).setdefault("Event", {})[c["event_id"]] = {}
    for frm, rel, to in sg["relations"]:
        es.setdefault("Claim", {}).setdefault(frm, {}).setdefault(rel, {}).setdefault("Claim", {})[to] = {}
    for doc_id, ev in sg["about"]:
        es.setdefault("Doc", {}).setdefault(doc_id, {}).setdefault("ABOUT", {}).setdefault("Event", {})[ev] = {}
    for doc_id, a in sg["about_athlete"]:
        es.setdefault("Doc", {}).setdefault(doc_id, {}).setdefault("ABOUT_ATHLETE", {}).setdefault("Athlete", {})[a] = {}
    flush(vs, es)
    print(f"{len(sg['claims'])} claims, {len(sg['relations'])} SUPERSEDES/DISPUTES, {len(sg['about'])} ABOUT, {len(sg['about_athlete'])} ABOUT_ATHLETE")


def build_embeddings():
    """Embed every chunk (document task type) into results/chunk_emb.npy plus chunk_emb.meta.json (model, dimension).
    Resumable, but only against a partial file written with the same model and dimension."""
    import llm
    model, dim = llm.embed_model(), llm.embed_dim()
    chunks = [json.loads(l) for l in open(RESULTS / "chunks.jsonl", encoding="utf-8")]
    out, meta = RESULTS / "chunk_emb.npy", RESULTS / "chunk_emb.meta.json"
    safe = "".join(ch if ch.isalnum() else "_" for ch in model)
    part = RESULTS / f"chunk_emb.partial.{safe}.{dim}.npy"
    for stale in (out, meta):  # an old index must never be paired with new chunks if this build fails midway
        stale.unlink(missing_ok=True)
    texts = [c["title"] + chr(10) + c["text"] for c in chunks]
    vecs = list(np.load(part)) if part.exists() else []  # resume after interruption
    B = llm.EMBED_BATCH
    for n, i in enumerate(tqdm(range(len(vecs), len(texts), B), desc="embedding", initial=len(vecs) // B, total=-(-len(texts) // B))):
        vecs.extend(llm.embed(texts[i:i + B], kind="document"))
        if n % 10 == 0:
            np.save(part, np.asarray(vecs, dtype=np.float32))
    arr = np.asarray(vecs, dtype=np.float32)
    assert arr.shape == (len(chunks), dim), f"index shape {arr.shape} != ({len(chunks)}, {dim})"
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    np.save(out, arr)
    meta.write_text(json.dumps({"model": model, "dim": dim, "rows": len(chunks), "task_type": "RETRIEVAL_DOCUMENT"}), encoding="utf-8")
    part.unlink(missing_ok=True)
    print("embeddings", arr.shape, "model", model)


def upsert_vectors(batch=150):
    """Load every chunk vector from the local index into TigerGraph (Chunk.emb), verify, and wait for the HNSW index.
    The local .npy stays as the fallback retriever. Refuses to run when the index metadata does not match the config."""
    import time
    import llm
    meta = json.loads((RESULTS / "chunk_emb.meta.json").read_text(encoding="utf-8"))
    if (meta["model"], meta["dim"]) != (llm.embed_model(), llm.embed_dim()):
        raise SystemExit(f"index is {meta['model']}/{meta['dim']} but config is {llm.embed_model()}/{llm.embed_dim()}")
    chunks = [json.loads(l) for l in open(RESULTS / "chunks.jsonl", encoding="utf-8")]
    emb = np.load(RESULTS / "chunk_emb.npy")
    assert emb.shape[0] == len(chunks), "index and chunks.jsonl disagree: run ./build.sh"
    for i in tqdm(range(0, len(chunks), batch), desc="vectors -> TigerGraph"):
        tg.upsert({"Chunk": {c["chunk_id"]: {"emb": emb[i + j].astype(float).round(6).tolist()}
                             for j, c in enumerate(chunks[i:i + batch])}})
    for _ in range(120):
        if tg.vector_status() == "Ready_for_query":
            break
        time.sleep(5)
    else:
        raise SystemExit("vector index did not become Ready_for_query")
    # verify: a sample of chunks must find themselves as their own nearest neighbour through TigerGraph search
    rng = np.random.default_rng(0)
    sample = rng.choice(len(chunks), size=20, replace=False)
    bad = 0
    for i in sample:
        r = tg.run_query("chunk_vector_search", body={"qv": emb[i].astype(float).tolist(), "k": 1})
        top = next(iter(r[1]["distances"])) if len(r) > 1 and r[1].get("distances") else None
        bad += top != chunks[i]["chunk_id"]
    if bad:
        raise SystemExit(f"vector verification failed: {bad}/20 sample chunks did not retrieve themselves")
    print(f"{len(chunks)} chunk vectors in TigerGraph, index ready, 20/20 self-retrieval check passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-graph", action="store_true")
    ap.add_argument("--skip-embed", action="store_true", help="reuse results/chunk_emb.npy")
    ap.add_argument("--vectors-only", action="store_true", help="only (re)load the local index into TigerGraph")
    ap.add_argument("--corpus", default=str(CORPUS), help="path to corpus.jsonl")
    ap.add_argument("--rebuild", action="store_true", help="clear the graph and the local index first (needs --confirm-graph)")
    ap.add_argument("--confirm-graph", default="", help="the graph name, to confirm --rebuild")
    a = ap.parse_args()
    if a.rebuild:
        clear_graph(a.confirm_graph)
    if a.vectors_only:
        upsert_vectors()
        sys.exit(0)
    if not a.skip_graph:
        build_graph(Path(a.corpus))
    if not a.skip_embed:
        build_embeddings()
    upsert_vectors()
    from ingest import build_manifest
    print("build manifest:", json.dumps(build_manifest.write(a.corpus)))
