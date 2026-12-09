"""Repository contract tests (no network): the submission path is clean of baselines, question wording, qids and answers,
and .env.example lists exactly the keys the code reads."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import conftest  # noqa: E402,F401

SUBMISSION_DIRS = ("pipelines", "tools", "ingest", "eval", "medalmind")
SKIP = {".venv", "__pycache__", "archive", "tests", "hackathon-resources-round2"}


def code_files():
    out = [p for p in ROOT.glob("*.py")]
    for d in SUBMISSION_DIRS:
        out += list((ROOT / d).rglob("*.py"))
    return [p for p in out if not (set(p.relative_to(ROOT).parts) & SKIP)]


def test_submission_path_imports_no_baseline_or_archive():
    banned = {"archive", "rag", "graphrag", "adaptive"}
    for p in code_files():
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            names = [a.name for a in node.names] if isinstance(node, ast.ImportFrom) else []
            for m in mods + names:
                assert not (set(m.split(".")) & banned), f"{p.relative_to(ROOT)} imports {m}"


def test_round1_baselines_are_archived():
    for f in ("pipelines/rag.py", "pipelines/graphrag.py", "pipelines/adaptive.py", "eval/run.py", "dashboard", "deck"):
        assert not (ROOT / f).exists(), f"{f} must live under archive/round1"
    assert (ROOT / "archive/round1/README.md").exists()


def test_no_qids_or_question_wording_in_code():
    qid = re.compile(r"r2-(pub|hid)-\d+|\bpub-\d{3}\b")
    for p in code_files():
        text = p.read_text(encoding="utf-8")
        assert not qid.search(text), f"{p.relative_to(ROOT)} mentions a question id"
    # no pattern is ever applied to the question text
    for p in (ROOT / "pipelines").glob("*.py"):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            assert not re.search(r"\bre\.\w+\([^)]*\b(question|q)\b", line), f"{p.name}:{i} applies a regex to the question"


def test_env_example_lists_exactly_the_keys_the_code_reads():
    listed = set(re.findall(r"^([A-Z][A-Z0-9_]+)=", (ROOT / ".env.example").read_text(encoding="utf-8"), re.M))
    used = set()
    for p in code_files():
        used |= set(re.findall(r"(?:getenv|environ(?:\.get)?|_need)\(?\[?\s*[\"']((?:(?:GEMINI|TG|PRICE|LLM|VECTOR)_[A-Z0-9_]+)|JUDGE_MODEL|ANTHROPIC_API_KEY)[\"']", p.read_text(encoding="utf-8")))
    used -= {"TG_QUERY_LOG"}          # set by run.sh per run, not configuration
    assert used <= listed, f"read but not in .env.example: {sorted(used - listed)}"
    assert listed <= used, f"in .env.example but never read: {sorted(listed - used)}"


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); n += 1
    print(f"HYGIENE TESTS PASSED ({n})")
