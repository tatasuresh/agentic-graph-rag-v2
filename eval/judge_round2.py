"""Public-set accuracy for round two, scored per fact.

  python -m eval.judge_round2 questions_public.jsonl answers_public.jsonl [--judge-model MODEL] [--manual eval/manual_adjudication.json]

For every one of the questions (nothing is dropped, including the not_in_corpus and partial references):
  status      the system status must equal the reference status (graded in code, not by the model)
  facts       an LLM judge compares the system answer with the reference as atomic facts (list items, numbers, years):
              recall = reference facts found, precision = system facts that are right; f1 is the score
  gap         for a partial reference: the answer must state the part the corpus lacks
  citations   cited ids against the reference supporting documents (recall and precision, in code)
A question is correct when the status matches, recall and precision are 1, and (for partial) the gap is stated.
Writes <answers>.judged.jsonl (one record per question) and <answers>.accuracy.json (accuracy, method, by style, by
failure reason, judge failures), which metrics.py reads. Judge errors are counted, never turned into "wrong"; the run
exits 1 if any occurred. The judge model comes from --judge-model or JUDGE_MODEL (e.g. claude-opus-5-5, which uses the Anthropic
API and ANTHROPIC_API_KEY) and should differ from, and be no weaker than, the system model; if it is the same, that is
written into the method. eval/manual_adjudication.json holds
reviewed overrides for semantic cases (qid -> {"correct": bool, "reason": str}); they are applied last and reported.
Judge tokens are not counted in the answer metrics.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm  # noqa: E402

REASONS = ("none", "wrong_value", "missing_items", "extra_items", "wrong_status", "gap_not_stated", "system_error")
PROMPT = """You grade a question-answering system against a reference, fact by fact.
Question: {q}
Reference status: {gold_status}
Reference answer (JSON): {gold}
Reference note: {note}
System status: {status}
System answer: {pred}
System explanation: {expl}

Split the reference answer into atomic facts (each list item, name, number, year or value is one fact). Then check each against
the system answer (minor spelling, diacritics, formatting and ordering do not matter; numbers and names do).
Reply JSON only:
{{"reference_facts": [{{"fact": str, "found": true|false}}],
  "system_facts_total": int,        // atomic facts the system answer asserts that answer the question
  "system_facts_wrong": int,        // of those, how many contradict the reference, or are extra items added to a requested list
  "gap_stated": true|false|null,    // only if the reference status is partial: does the system say which part is missing from the corpus
  "failure_reason": "none|wrong_value|missing_items|extra_items|gap_not_stated",
  "comment": str}}
Extras: when the question asks for a list or set of items, an item the reference does not contain counts as wrong. Explanatory detail
in a free-text answer (reasons, times, rankings, background) that does not contradict the reference and is not an answer item is NOT
wrong: do not count it in system_facts_total or system_facts_wrong.
If the reference answer is empty (not_in_corpus), return reference_facts [] and system_facts_total 0 unless the system asserted a value."""


def first(d, *keys):
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def style(g):
    """Style of a question from its reference (status and answer shape), not from its wording."""
    st, a = g.get("status") or "answered", g.get("answer")
    if st != "answered":
        return st
    return "list" if isinstance(a, list) and len(a) > 1 else "object" if isinstance(a, dict) else "single_value"


def cite_scores(cited, gold):
    cited, gold = set(cited or []), set(gold or [])
    if not gold:
        return (None, None)
    return (len(cited & gold) / len(gold), (len(cited & gold) / len(cited)) if cited else 0.0)


def decide(g, r, j):
    """Pure scoring from the judge's JSON and the status. Returns the per-question record fields."""
    gold_status, status = g.get("status") or "answered", r.get("status")
    rec = {"status_ok": status == gold_status}
    if r.get("error"):
        return {**rec, "correct": False, "recall": 0.0, "precision": 0.0, "f1": 0.0, "failure_reason": "system_error"}
    if gold_status == "not_in_corpus":
        ok = status == "not_in_corpus" and not (r.get("answer") or "").strip()
        return {**rec, "correct": ok, "recall": 1.0 if ok else 0.0, "precision": 1.0 if ok else 0.0, "f1": 1.0 if ok else 0.0,
                "failure_reason": "none" if ok else "wrong_status"}
    facts = j.get("reference_facts") or []
    found = sum(1 for f in facts if f.get("found"))
    recall = found / len(facts) if facts else 0.0
    total, wrong = max(int(j.get("system_facts_total") or 0), 0), max(int(j.get("system_facts_wrong") or 0), 0)
    precision = (max(total - wrong, 0) / total) if total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    gap_ok = True if gold_status != "partial" else bool(j.get("gap_stated"))
    correct = rec["status_ok"] and recall == 1.0 and precision == 1.0 and gap_ok
    reason = "none" if correct else ("wrong_status" if not rec["status_ok"] else "gap_not_stated" if not gap_ok
                                      else j.get("failure_reason") if j.get("failure_reason") in REASONS else "wrong_value")
    return {**rec, "correct": correct, "recall": round(recall, 3), "precision": round(precision, 3), "f1": round(f1, 3),
            "gap_stated": j.get("gap_stated"), "failure_reason": reason, "judge_comment": j.get("comment", "")[:300]}


def anthropic_chat(messages, model=None, response_format=None, max_tokens=1500, **_):
    """Judge call through the Anthropic API (a different provider from the system). Same result shape as llm.chat."""
    import anthropic
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set (needed when GEMINI_JUDGE_MODEL / --judge-model names a claude-* model)")
    r = anthropic.Anthropic(api_key=key).messages.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in ("user", "assistant")])
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
    if text.startswith("```"):   # tolerate a fenced JSON reply
        text = text.strip("`").removeprefix("json").strip()
    return type("R", (), {"text": text})()


def pick_chat(model, chat=None):
    """The judge call for `model`: Anthropic for claude-* models, the system provider otherwise (tests inject `chat`)."""
    if chat is not None:
        return chat
    return anthropic_chat if (model or "").startswith("claude") else llm.chat


def judge_one(g, r, model, chat=llm.chat):
    gold_status = g.get("status") or "answered"
    if r.get("error") or gold_status == "not_in_corpus":   # decided in code
        return {}
    out = chat([{"role": "user", "content": PROMPT.format(
        q=first(g, "question", "q", "text"), gold_status=gold_status, gold=json.dumps(g.get("answer"), ensure_ascii=False)[:3000],
        note=g.get("note") or "", status=r.get("status"), pred=(r.get("answer") or "(none)")[:3000], expl=(r.get("explanation") or "")[:1500])}],
        model=model, response_format={"type": "json_object"}, max_tokens=1500)
    return json.loads(out.text)


def run(questions, answers, model=None, manual=None, chat=None):
    gold = {}
    for line in open(questions, encoding="utf-8"):
        if line.strip():
            g = json.loads(line)
            gold[first(g, "qid", "id", "question_id")] = g
    recs = [json.loads(l) for l in open(answers, encoding="utf-8") if l.strip()]
    by_qid = {r["qid"]: r for r in recs}
    missing = [q for q in gold if q not in by_qid]
    model = model or os.getenv("JUDGE_MODEL") or None
    chat = pick_chat(model, chat)
    manual = json.load(open(manual, encoding="utf-8")).get("overrides", {}) if manual and os.path.exists(manual) else {}

    def grade(qid):
        g, r = gold[qid], by_qid.get(qid) or {"qid": qid, "status": None, "error": "no answer line"}
        out = {"qid": qid, "style": style(g), "gold_status": g.get("status") or "answered", "status": r.get("status")}
        try:
            out.update(decide(g, r, judge_one(g, r, model, chat)))
        except Exception as e:   # a judge failure is reported, never scored as a wrong answer
            out.update({"correct": None, "judge_error": f"{type(e).__name__}: {str(e)[:200]}"})
            return out
        cr, cp = cite_scores(r.get("citations"), g.get("gold_doc_ids"))
        out.update({"citation_recall": cr, "citation_precision": cp})
        if qid in manual:
            out.update({"correct": bool(manual[qid]["correct"]), "manual_override": manual[qid].get("reason", ""), "failure_reason": "none" if manual[qid]["correct"] else out.get("failure_reason")})
        return out

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(grade, list(gold)))
    scored = [x for x in results if x["correct"] is not None]
    failures = [x["qid"] for x in results if x["correct"] is None]
    n = len(results)
    acc = round(100 * sum(1 for x in scored if x["correct"]) / n, 1)
    by_style = defaultdict(lambda: [0, 0])
    for x in scored:
        by_style[x["style"]][0] += x["correct"]
        by_style[x["style"]][1] += 1
    cites = [x["citation_recall"] for x in scored if x.get("citation_recall") is not None]
    cprec = [x["citation_precision"] for x in scored if x.get("citation_precision") is not None]
    system_model = os.getenv("GEMINI_CHAT_MODEL")
    judge_model = model or system_model
    provider = "anthropic" if (judge_model or "").startswith("claude") else "google"
    summary = {
        "accuracy_pct": acc, "questions": n, "scored": len(scored), "judge_failures": failures, "missing_answer_lines": missing,
        "method": (f"per-fact LLM judge ({judge_model}, {provider}"
                   + ("; SAME model as the system, so not independent" if judge_model == system_model else "")
                   + ") plus status check in code; strict: status, recall and precision must all be 1"
                   + (f"; {len(manual)} manual override(s)" if manual else "")),
        "judge_model": judge_model, "judge_provider": provider, "judge_independent_of_system_model": judge_model != system_model,
        "status_accuracy_pct": round(100 * sum(1 for x in scored if x["status_ok"]) / max(1, len(scored)), 1),
        "mean_fact_f1": round(sum(x["f1"] for x in scored) / max(1, len(scored)), 3),
        "mean_citation_recall": round(sum(cites) / len(cites), 3) if cites else None,
        "mean_citation_precision": round(sum(cprec) / len(cprec), 3) if cprec else None,
        "by_style": {k: {"correct": v[0], "total": v[1]} for k, v in sorted(by_style.items())},
        "by_failure_reason": dict(Counter(x["failure_reason"] for x in scored if not x["correct"])),
        "manual_overrides_applied": sorted(q for q in manual if q in gold)}
    base = Path(answers)
    with open(str(base.with_suffix("")) + ".judged.jsonl", "w", encoding="utf-8") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(summary, open(str(base.with_suffix("")) + ".accuracy.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("answers")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--manual", default=str(Path(__file__).with_name("manual_adjudication.json")))
    a = ap.parse_args(argv)
    s = run(a.questions, a.answers, a.judge_model, a.manual)
    print(json.dumps({k: v for k, v in s.items() if k != "manual_overrides_applied"}, indent=2, ensure_ascii=False))
    if s["judge_failures"] or s["missing_answer_lines"]:
        print(f"judge failures: {s['judge_failures']}; missing answer lines: {s['missing_answer_lines']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
