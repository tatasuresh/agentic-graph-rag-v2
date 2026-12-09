"""python -m medalmind build corpus.jsonl            same steps as ./build.sh
   python -m medalmind run questions.jsonl answers.jsonl [--workers N] [--rerun-failed]    same as ./run.sh
   python -m medalmind preflight                      configuration and TigerGraph check (wakes Savanna)
Works on Windows without Git Bash or WSL; the bash scripts remain for Linux and macOS."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def sh(*args, env=None):
    r = subprocess.run([PY, *args], cwd=ROOT, env={**os.environ, **(env or {})})
    if r.returncode:
        sys.exit(r.returncode)


def build(corpus):
    corpus = str(Path(corpus).resolve())
    if not (ROOT / ".env").exists():
        sys.exit("missing .env (copy .env.example and fill it in)")
    sh("preflight.py")
    sh("-m", "ingest.source_meta", corpus)
    sh("-m", "ingest.setup_schema")
    sh("-m", "ingest.install_queries")
    sh("-m", "ingest.source_classify", corpus)
    for f in (ROOT / "results").glob("chunk_emb.partial*.npy"):
        f.unlink()
    sh("-m", "ingest.load_graph", "--corpus", corpus)
    sh("graph_counts.py", "graph_counts.json")


def run(questions, answers, extra):
    sh("preflight.py")
    log = ROOT / "logs" / (Path(answers).stem + ".tg_query_log.jsonl")
    log.parent.mkdir(exist_ok=True)
    if "--rerun-failed" not in extra:   # a re-run of failed lines appends to the log of the original run
        log.write_text("", encoding="utf-8")
    r = subprocess.run([PY, "run_questions.py", questions, answers, *extra], cwd=ROOT, env={**os.environ, "TG_QUERY_LOG": str(log)})
    if (ROOT / "answers_public.jsonl").exists() and (ROOT / "answers_hidden.jsonl").exists():
        sh("metrics.py", "answers_public.jsonl", "answers_hidden.jsonl")
    sys.exit(r.returncode)


def main(argv):
    if len(argv) >= 2 and argv[0] == "build":
        build(argv[1])
    elif len(argv) >= 3 and argv[0] == "run":
        run(argv[1], argv[2], argv[3:])
    elif argv and argv[0] == "preflight":
        sh("preflight.py", *argv[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
