"""Build manifest: what the graph and the local index were built from.

  python -m ingest.build_manifest corpus.jsonl      # (re)write results/build_manifest.json from the files on disk

Written at the end of every build. Toolbox checks it before answering, so a changed corpus, another embedding model or
dimension, or an index paired with other chunks fails with a clear message instead of giving wrong answers.
"""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PATH = RESULTS / "build_manifest.json"
SCHEMA_VERSION = "r2.3"   # bump when ingest/schema.gsql changes the vertex or edge types


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_revision():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        return (rev or "unknown") + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def build(corpus):
    meta = json.loads((RESULTS / "chunk_emb.meta.json").read_text(encoding="utf-8"))
    chunks = [json.loads(l) for l in open(RESULTS / "chunks.jsonl", encoding="utf-8") if l.strip()]
    return {"corpus_sha256": sha256_file(corpus), "corpus_file": Path(corpus).name,
            "documents": len({c["doc_id"] for c in chunks}), "chunks": len(chunks),
            "chunks_sha256": sha256_file(RESULTS / "chunks.jsonl"),
            "embedding_model": meta["model"], "embedding_dim": meta["dim"], "index_rows": meta["rows"],
            "schema_version": SCHEMA_VERSION, "code_revision": code_revision(),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def write(corpus, path=PATH):
    m = build(corpus)
    Path(path).write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def validate(manifest, embed_model, embed_dim, n_chunks, chunks_sha256=None, corpus=None):
    """Problems between the manifest and what is about to be used; [] means consistent."""
    p = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        p.append(f"schema version {manifest.get('schema_version')} != code {SCHEMA_VERSION}")
    if (manifest.get("embedding_model"), manifest.get("embedding_dim")) != (embed_model, embed_dim):
        p.append(f"built with embeddings {manifest.get('embedding_model')}/{manifest.get('embedding_dim')}, configured {embed_model}/{embed_dim}")
    if manifest.get("chunks") != n_chunks:
        p.append(f"manifest has {manifest.get('chunks')} chunks, results/chunks.jsonl has {n_chunks}")
    if chunks_sha256 and manifest.get("chunks_sha256") != chunks_sha256:
        p.append("results/chunks.jsonl is not the file the index was built from")
    if corpus and Path(corpus).exists() and manifest.get("corpus_sha256") != sha256_file(corpus):
        p.append(f"{Path(corpus).name} changed since the build")
    return p


def load(path=PATH):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


if __name__ == "__main__":
    print(json.dumps(write(sys.argv[1] if len(sys.argv) > 1 else ROOT / "corpus.jsonl"), indent=2))
