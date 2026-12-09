"""Create and install the GSQL queries in ingest/queries.gsql on the configured graph. Safe to re-run.

  python -m ingest.install_queries
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    src = (ROOT / "ingest" / "queries.gsql").read_text(encoding="utf-8").replace("@G@", tg.GRAPH)
    names = [l.split("QUERY", 1)[1].split("(")[0].strip() for l in src.splitlines() if l.startswith("CREATE OR REPLACE QUERY")]
    out = tg.gsql(f"USE GRAPH {tg.GRAPH}\n{src}\nINSTALL QUERY ALL", timeout=900)
    print(out[-1500:])
    import re
    m = re.search(r"failed: (\d+)", out)
    shown = tg.gsql(f"USE GRAPH {tg.GRAPH}" + chr(10) + "SHOW QUERY *")
    missing = [n for n in names if f"QUERY {n}(" not in shown]
    # a query saved with a semantic error is listed as "# draft" and cannot be called: fail loudly
    missing += re.findall(r"# draft[^" + chr(10) + r"]*" + chr(10) + r"CREATE OR REPLACE QUERY (\w+)", shown)
    if "semantic check fails" in out.lower() or (m and int(m.group(1))) or missing:
        raise SystemExit(f"query creation/installation reported errors (missing: {missing}); see above")
    print("queries:", ", ".join(names))


if __name__ == "__main__":
    main()
