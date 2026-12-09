#!/usr/bin/env bash
# Build everything from the corpus:  ./build.sh corpus.jsonl
# 1. create the graph, or add the round two attributes to an existing one (never drops data)
# 2. install the GSQL queries behind the agent tools (ingest/queries.gsql)
# 3. classify the source records (authority tier, effective time, typed claims) into ingest/source_manifest.json;
#    only new or changed records cost an LLM call, so a rebuild with the committed manifest is free
# 4. load docs, chunks, events, medals and source metadata into TigerGraph
# 5. build the chunk embedding index, load the vectors into TigerGraph (Chunk.emb) and verify them
# 6. write results/build_manifest.json (corpus hash, counts, embedding model, schema version, code revision; the agent
#    refuses to answer if it does not match) and the vertex and edge counts by type to graph_counts.json
# To rebuild from a CHANGED corpus without stale data:  python -m ingest.load_graph --rebuild --confirm-graph <graph name> --corpus corpus.jsonl
set -euo pipefail
cd "$(dirname "$0")"
CORPUS="${1:?usage: ./build.sh corpus.jsonl}"
CORPUS="$(cd "$(dirname "$CORPUS")" && pwd)/$(basename "$CORPUS")"
PY="${PYTHON:-python}"
[ -f .env ] || { echo "missing .env (copy .env.example and fill it in)"; exit 1; }
echo "== preflight"; "$PY" preflight.py
echo "== source records in this corpus"; "$PY" -m ingest.source_meta "$CORPUS"
echo "== schema";      "$PY" -m ingest.setup_schema
echo "== queries";     "$PY" -m ingest.install_queries
echo "== classify source records"; "$PY" -m ingest.source_classify "$CORPUS"
rm -f results/chunk_emb.partial*.npy
echo "== load graph";  "$PY" -m ingest.load_graph --corpus "$CORPUS"
echo "== counts";      "$PY" graph_counts.py graph_counts.json
