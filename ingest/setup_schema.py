"""Create the graph, or bring an existing graph up to the current schema. Safe to re-run; never drops data.

  python -m ingest.setup_schema

Steps, each skipped when already present:
  1. graph (or round two Doc attributes on a round one graph)
  2. Claim vertex + ABOUT, CLAIM_FROM, SUPERSEDES, DISPUTES edges and Doc.authority_tier (round two source records)
     Fact vertex + HAS_FACT (generic infobox facts), MEDAL_OF (reverse of MEDAL: Athlete -> Event)
  3. vector attribute Chunk.emb (COSINE, dimension of the configured embedding model).
     An existing attribute with another dimension is an error: the dimension is fixed at creation.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEW_DOC_ATTRS = ("synthetic INT, source STRING, source_type STRING, published STRING, "
                 "trust DOUBLE, is_source_record INT")


SOURCE_ATTRS = "authority_tier INT, tier_reason STRING, effective_time STRING"
CLAIM_VERTEX = ('ADD VERTEX Claim(PRIMARY_ID claim_id STRING, doc_id STRING, subject STRING, subject_key STRING, event_id STRING, '
                'predicate STRING, slot STRING, value STRING, value_utc STRING, valid_from STRING, valid_until STRING, '
                'effective_utc STRING, published_utc STRING, authority_tier INT, kind STRING, status STRING) '
                'WITH primary_id_as_attribute="true";')


def _job(name, body, glob=False):
    """Run a schema change job. Vertex types shared with the global schema (Doc, Chunk) need a global job."""
    if glob:
        head, kind = "USE GLOBAL", "GLOBAL SCHEMA_CHANGE JOB " + name
        stmts = [head, "CREATE GLOBAL SCHEMA_CHANGE JOB " + name + " {", body, "}", "RUN GLOBAL SCHEMA_CHANGE JOB " + name, "DROP JOB " + name]
    else:
        stmts = ["USE GRAPH " + tg.GRAPH, "CREATE SCHEMA_CHANGE JOB " + name + " FOR GRAPH " + tg.GRAPH + " {", body, "}",
                 "RUN SCHEMA_CHANGE JOB " + name, "DROP JOB " + name]
    stmts = chr(10).join(stmts)
    out = tg.gsql(stmts)
    print(out)
    if "error" in out.lower() or "failed" in out.lower():
        raise RuntimeError(f"schema change {name} failed")


def vector_dim(ls: str):
    m = re.search(r"emb\s*\(\s*DIMENSION\s*=\s*(\d+)", ls, re.I) or re.search(r"VECTOR[^\n]*emb[^\n]*?(\d{2,5})", ls, re.I)
    return int(m.group(1)) if m else None


def main():
    import llm
    dim = llm.embed_dim()
    schema = (ROOT / "ingest" / "schema.gsql").read_text(encoding="utf-8-sig").replace("AgenticOlympics", tg.GRAPH)
    ls = tg.gsql(f"USE GRAPH {tg.GRAPH}\nLS")
    # LS on a missing graph still prints the global "Vertex Types" header, so test for the graph itself
    if "does not exist" in ls or f"---- Graph {tg.GRAPH}" not in ls:
        print(f"creating graph {tg.GRAPH}")
        print(tg.gsql(schema))
        ls = tg.gsql(f"USE GRAPH {tg.GRAPH}\nLS")
    if "is_source_record" not in ls:
        print(f"adding round two attributes to Doc in {tg.GRAPH}")
        _job("r2_doc_attrs", f"ALTER VERTEX Doc ADD ATTRIBUTE ({NEW_DOC_ATTRS});", glob=True)
        ls = tg.gsql(f"USE GRAPH {tg.GRAPH}\nLS")
    if "authority_tier" not in ls:
        print("adding authority_tier / tier_reason / effective_time to Doc")
        _job("r3_doc_source_attrs", f"ALTER VERTEX Doc ADD ATTRIBUTE ({SOURCE_ATTRS});", glob=True)
        ls = tg.gsql(f"USE GRAPH {tg.GRAPH}" + chr(10) + "LS")
    adds = []
    if "VERTEX Claim(" not in ls:
        adds += [CLAIM_VERTEX, "ADD UNDIRECTED EDGE ABOUT(FROM Doc, TO Event);", "ADD UNDIRECTED EDGE ABOUT_ATHLETE(FROM Doc, TO Athlete);",
                 "ADD UNDIRECTED EDGE CLAIM_FROM(FROM Claim, TO Doc);", "ADD UNDIRECTED EDGE CLAIM_ABOUT(FROM Claim, TO Event);",
                 "ADD DIRECTED EDGE SUPERSEDES(FROM Claim, TO Claim);", "ADD UNDIRECTED EDGE DISPUTES(FROM Claim, TO Claim);"]
    if "VERTEX Fact(" not in ls:
        adds.append('ADD VERTEX Fact(PRIMARY_ID fact_id STRING, doc_id STRING, infobox STRING, fkey STRING, fvalue STRING, '
                    'value_num DOUBLE, currency STRING, ord INT) WITH primary_id_as_attribute="true";')
        adds.append("ADD DIRECTED EDGE HAS_FACT(FROM Doc, TO Fact);")
    if "EDGE MEDAL_OF(" not in ls:
        adds.append("ADD DIRECTED EDGE MEDAL_OF(FROM Athlete, TO Event, medal STRING, noc STRING);")
    if adds:
        print("adding graph types:", [a.split("(")[0] for a in adds])
        _job("r2_graph_types", "\n".join(adds))
        ls = tg.gsql(f"USE GRAPH {tg.GRAPH}\nLS")
    have = vector_dim(ls)
    if have is None:
        print(f"adding vector attribute Chunk.emb (dimension {dim}, COSINE)")
        _job("r2_chunk_vector", f'ALTER VERTEX Chunk ADD VECTOR ATTRIBUTE emb(DIMENSION={dim}, METRIC="COSINE");', glob=True)
    elif have != dim:
        raise SystemExit(f"Chunk.emb exists with dimension {have} but the configured embedding dimension is {dim}. "
                         "The dimension is fixed at creation: drop the attribute (or use a fresh graph) and rebuild.")
    else:
        print(f"Chunk.emb already present (dimension {dim})")
    print("schema ready")


if __name__ == "__main__":
    main()
