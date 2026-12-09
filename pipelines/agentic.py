"""Pipeline 3: Agentic GraphRAG, round two.

An orchestrator LLM plans an investigation and picks its next action each turn (function calling) from tools owned
by specialised agents. The loop ends when the orchestrator calls `finish`, or the step budget is exhausted (forced answer).

Round two additions:
- Installed GSQL queries behind the Aggregator / GraphTraverser tools (medal tables, event series, careers, repeat champions,
  infobox facts), so TigerGraph does the counting.
- SourceInspector.source_records: dated, attributed records about a topic, so the agent can tell an official decision from a
  provisional or out-of-date claim.
- An evidence-based finalisation gate (`finalize`): the status is checked against what the run actually did and found, in
  code, never trusted from the model alone. `not_in_corpus` needs a TigerGraph lookup and a text search in the trace,
  `partial` needs a stated gap or conflict, `answered` needs citations to documents that were actually read.
- Full trace: one step per orchestrator turn and per tool call; every TigerGraph call is logged with the same timestamp in
  logs/tg_query_log.jsonl (see trace_ctx.py).
No rule looks at the question's wording: the question only ever goes to the LLM.
"""
import json

import trace_ctx
from llm import chat
from pipelines import evidence

MAX_STEPS = 10
ORCH_MAX_TOKENS = 1500     # a `finish` with a long list must not be cut off
FORCED_MAX_TOKENS = 1500
RESULT_CHAR_CAP = 9000     # tool results are trimmed by whole list items, never mid-JSON
MAX_GATE_REJECTIONS = 2

SYSTEM = """You investigate questions over a fixed corpus: Wikipedia-style articles about Olympic events (1896 to Milano Cortina 2026),
film, politician and other biography infoboxes, and fictional Los Angeles 2028 articles with dated source records.
The corpus is the ONLY source of truth, even where it differs from the real world. Never answer from memory.
Every answer must come from tool results, and you must query the TigerGraph graph (every tool below does).

Graph: Event(doc_id, sport, event, games, year, season, venue, date, competitors, nations) with medalists (gold/silver/bronze),
previous editions and Games order. competitors/nations of -1 mean "not recorded": unknown is not small, not zero, not negative.
Doc and Fact vertices hold every infobox field of non-Olympic articles (director, budget, gross, predecessor, successor...).
Games look like "2016 Summer Olympics". Sports look like "Athletics", "Wrestling", "Alpine skiing".

Tools are described in their schemas. Nations are NOC codes (JPN); link_entity gives exact Sport/Games/Venue/Event/Athlete/Nation names.
Structured tools (find_events, medals_by_nation, event_series, repeat_champions, athlete_medals, doc_facts) scan ALL matches: use them for
counts, lists and comparisons; use vector_search/get_chunks for explanations. source_records gives dated LA 2028 records with authority_tier
(1 official or signed ... 6 blog or email) and effective time (UTC). Cut results say truncated and give next_offset.

Weighing sources (fictional LA 2028 records and any conflict): records can be provisional, out of date or wrong without saying so.
Judge by authority_tier and effective time, never by the publication date alone. A lower tier number is more authoritative: an official
or signed decision (tier 1) outranks a scoreboard capture, live timing, news, blog or email whatever their dates; a later item that repeats
an earlier provisional or draft value does not override it. Among equally authoritative records the latest effective_utc wins. If equally
authoritative records disagree and nothing settles it, report both values and use status partial. Distinguish what was scheduled from what
actually happened, and an athlete's nation at the Games from the nation today. Name superseded or disputed values in the explanation.

Answer:
- answer: a short value, a list or compact JSON, whatever the question asks for. Lists must be complete and contain only supported items.
- explanation: the decisive evidence, plus superseded or disputed values.
- status "answered": the corpus fully supports the answer; missing_facts and conflicts are empty.
- status "partial": part is supported, or equally authoritative sources disagree. List exactly what is missing in missing_facts and
  what is unresolved in conflicts. "No entry found" is not evidence that something did not happen; say it is unverified.
- status "not_in_corpus": you searched the graph AND the documents and the corpus does not contain the fact. answer must be empty.
  Do not use it for facts you merely failed to find with one query: try another tool or wording first.
  If the question asks for an official or confirmed value and no authoritative record gives one, the status is not_in_corpus with an
  empty answer: mention unverified claims in the explanation only. If the question asks what the accounts say or what is confirmed
  and the corpus has only unverified or rival claims, report each claim and use partial, naming the unconfirmed part in missing_facts. Answer exactly what was asked: an edition or entry that the
  corpus does not contain is a gap only when the question needs it; for "across the corpus" questions say so in the explanation.
- doc_ids: documents that support the answer, taken from tool results you received. found_facts: each supported fact with its doc_ids.
Pick the cheapest reliable path, do not repeat identical calls, and finish as soon as the evidence is enough."""

_STR = {"type": "string"}
_OFFSET = {"type": "integer", "description": "skip this many rows (use next_offset from a truncated result)"}
TOOLS = [
    {"type": "function", "function": {"name": "link_entity", "description": "EntityLinker: match text to Sport/Games/Venue/Event/Athlete/Nation names in the graph.",
        "parameters": {"type": "object", "properties": {"text": _STR, "types": {"type": "array", "items": {"type": "string", "enum": ["Sport", "Games", "Venue", "Event", "Athlete", "Nation"]}}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "find_events", "description": "Aggregator: filter/count/rank Event vertices (installed query); exact sport/games strings (use link_entity); unknown (-1) counts never pass numeric bounds.",
        "parameters": {"type": "object", "properties": {
            "sport": _STR, "games": {"type": "string", "description": "e.g. '2018 Winter Olympics'"},
            "year": {"type": "integer"}, "season": {"type": "string", "enum": ["Summer", "Winter"]}, "venue": _STR, "date_contains": {"type": "string", "description": "e.g. '12 August 2008'"},
            "include_medals": {"type": "boolean", "description": "attach medalists to each returned event"},
            "min_competitors": {"type": "integer", "description": "strictly greater than"}, "max_competitors": {"type": "integer", "description": "strictly less than"},
            "min_nations": {"type": "integer", "description": "strictly greater than"}, "max_nations": {"type": "integer", "description": "strictly less than"},
            "name_contains": {"type": "string", "description": "substring of event title, case-insensitive"},
            "sort_by": {"type": "string", "enum": ["competitors", "nations", "year"]}, "descending": {"type": "boolean"},
            "limit": {"type": "integer"}, "offset": _OFFSET, "count_only": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "medals_by_nation", "description": "Aggregator: medal table per nation for one sport at one Games.",
        "parameters": {"type": "object", "properties": {"sport": _STR, "games": _STR, "medal": {"type": "string", "enum": ["gold", "silver", "bronze"]}, "limit": {"type": "integer"}, "offset": _OFFSET}, "required": ["sport", "games"]}}},
    {"type": "function", "function": {"name": "event_series", "description": "Aggregator: one named event across every Games (nations, competitors, venue, golds, extremes).",
        "parameters": {"type": "object", "properties": {"sport": _STR, "event_name": _STR, "season": {"type": "string", "enum": ["Summer", "Winter"]}}, "required": ["sport", "event_name"]}}},
    {"type": "function", "function": {"name": "athlete_medals", "description": "GraphTraverser: every medal of one athlete (exact name) with Games, event and medal.",
        "parameters": {"type": "object", "properties": {"name": _STR}, "required": ["name"]}}},
    {"type": "function", "function": {"name": "repeat_champions", "description": "Aggregator: athletes who won GOLD in the same event at two or more different Games, for one sport.",
        "parameters": {"type": "object", "properties": {"sport": _STR, "season": {"type": "string", "enum": ["Summer", "Winter"]}, "min_games": {"type": "integer"}, "limit": {"type": "integer"}, "offset": _OFFSET}, "required": ["sport"]}}},
    {"type": "function", "function": {"name": "get_event", "description": "GraphTraverser: one event's attributes, medalists, previous edition.",
        "parameters": {"type": "object", "properties": {"doc_id": _STR}, "required": ["doc_id"]}}},
    {"type": "function", "function": {"name": "previous_games", "description": "GraphTraverser: the Games edition immediately before the given one (same season).",
        "parameters": {"type": "object", "properties": {"games": _STR}, "required": ["games"]}}},
    {"type": "function", "function": {"name": "doc_facts", "description": "FactFinder: all infobox facts of one document (director, budget, gross, predecessor...).",
        "parameters": {"type": "object", "properties": {"doc_id": _STR, "key_contains": _STR}, "required": ["doc_id"]}}},
    {"type": "function", "function": {"name": "find_docs_by_fact", "description": "FactFinder: documents whose infobox key (director, budget, gross, predecessor...) contains a value; min_num filters amounts.",
        "parameters": {"type": "object", "properties": {"key": _STR, "value_contains": _STR, "infobox": {"type": "string", "description": "e.g. 'Infobox film', 'Infobox officeholder'"}, "min_num": {"type": "number"}, "limit": {"type": "integer"}, "offset": _OFFSET}, "required": ["key"]}}},
    {"type": "function", "function": {"name": "source_records", "description": "SourceInspector: dated, attributed source records about an event or athlete (all linked in TigerGraph plus keyword and similarity matches), most authoritative first.",
        "parameters": {"type": "object", "properties": {"about": {"type": "string", "description": "the event, athlete or fact you need records about"}, "k": {"type": "integer"}}, "required": ["about"]}}},
    {"type": "function", "function": {"name": "claims_about", "description": "SourceInspector: typed claims (medal, venue, time, count, decision, nationality) about an event or athlete with tier and status current / superseded / disputed. Shows which value survives; the records give the reasons.",
        "parameters": {"type": "object", "properties": {"about": {"type": "string", "description": "the event or athlete, e.g. a full event name or an athlete's full name"}}, "required": ["about"]}}},
    {"type": "function", "function": {"name": "vector_search", "description": "Retriever: hybrid (TigerGraph vector + keyword) search over document chunks.",
        "parameters": {"type": "object", "properties": {"query": _STR, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_chunks", "description": "Retriever: text of a document by doc_id (from TigerGraph).",
        "parameters": {"type": "object", "properties": {"doc_id": _STR, "offset": {"type": "integer", "description": "character offset, for long documents"}}, "required": ["doc_id"]}}},
    {"type": "function", "function": {"name": "check_evidence", "description": "EvidenceEvaluator: rarely needed; says if a summary of the evidence suffices.",
        "parameters": {"type": "object", "properties": {"evidence_summary": _STR}, "required": ["evidence_summary"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Submit the final answer.",
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["answered", "partial", "not_in_corpus"]},
            "answer": {"type": "string", "description": "the answer: a value, a complete list, or compact JSON; empty if not_in_corpus"},
            "explanation": {"type": "string", "description": "the decisive evidence, and any superseded or disputed values"},
            "doc_ids": {"type": "array", "items": _STR, "description": "supporting documents, from tool results"},
            "found_facts": {"type": "array", "items": {"type": "object", "properties": {"fact": _STR, "doc_ids": {"type": "array", "items": _STR}}}},
            "missing_facts": {"type": "array", "items": _STR, "description": "what the corpus does not give (required for partial)"},
            "conflicts": {"type": "array", "items": _STR, "description": "unresolved disagreements between equally authoritative sources"}},
            "required": ["status", "answer", "explanation", "doc_ids"]}}},
]
AGENT_OF = {"link_entity": "EntityLinker", "find_events": "Aggregator", "medals_by_nation": "Aggregator", "event_series": "Aggregator",
            "repeat_champions": "Aggregator", "athlete_medals": "GraphTraverser", "get_event": "GraphTraverser",
            "previous_games": "GraphTraverser", "doc_facts": "FactFinder", "find_docs_by_fact": "FactFinder",
            "source_records": "SourceInspector", "claims_about": "SourceInspector", "vector_search": "Retriever", "get_chunks": "Retriever",
            "check_evidence": "EvidenceEvaluator", "finish": "Orchestrator"}
STATUSES = ("answered", "partial", "not_in_corpus")
TEXT_SEARCH_TOOLS = ("vector_search", "source_records", "get_chunks")
FORCED_PROMPT = ("Step budget exhausted. Reply with JSON only, using what you have found so far: "
                 '{"status": "answered|partial|not_in_corpus", "answer": "...", "explanation": "...", "doc_ids": [...], '
                 '"found_facts": [{"fact": "...", "doc_ids": [...]}], "missing_facts": [...], "conflicts": [...]}. '
                 "If the evidence is incomplete the status must be partial and missing_facts must say what is missing.")


def _execute(tb, name, args, question):
    a = dict(args)
    if name == "link_entity":
        return tb.link_entity(a["text"], types=tuple(a.get("types") or ("Sport", "Games", "Venue", "Event", "Athlete", "Nation")))
    if name in ("find_events", "medals_by_nation", "event_series", "athlete_medals", "repeat_champions", "get_event",
                "previous_games", "doc_facts", "find_docs_by_fact"):
        return getattr(tb, name)(**a)
    if name == "source_records":
        return tb.source_records(a["about"], k=int(a.get("k") or 6))
    if name == "claims_about":
        return tb.claims_about(a["about"])
    if name == "vector_search":
        hits = tb.vector_search(a["query"], k=int(a.get("k") or 4))
        return [{"doc_id": h["doc_id"], "title": h["title"], "text": h["text"][:1200]} for h in hits]
    if name == "get_chunks":
        out = tb.get_chunks(a["doc_id"], max_chars=2500 + int(a.get("offset") or 0))
        if a.get("offset") and "text" in out:
            out["text"] = out["text"][int(a["offset"]):]
        return out
    if name == "check_evidence":
        r = chat([{"role": "system", "content": "You judge whether evidence suffices to answer a question. Reply JSON: {\"sufficient\": bool, \"missing\": str}."},
                  {"role": "user", "content": f"Question: {question}\nEvidence so far:\n{a['evidence_summary'][:3000]}"}],
                 response_format={"type": "json_object"}, max_tokens=300)
        return json.loads(r.text)
    raise ValueError(f"unknown tool {name}")


def tabulate(o):
    """Lists of four or more flat dicts with identical keys become {"columns": [...], "rows": [[...]]}: the key names are
    sent once instead of once per row. Nothing is dropped or reordered."""
    if isinstance(o, dict):
        return {k: tabulate(v) for k, v in o.items()}
    if isinstance(o, list):
        if len(o) >= 4 and all(isinstance(x, dict) for x in o):
            keys = list(o[0])
            if all(list(x) == keys for x in o) and not any(isinstance(v, (dict, list)) for x in o for v in x.values()):
                return {"columns": keys, "rows": [[x[k] for k in keys] for x in o]}
        return [tabulate(x) for x in o]
    return o


def slim_source_records(out):
    """Model-facing source_records result: the retrieval diagnostics (scores, candidate counts, the standing guidance already in
    the system prompt) are kept in the trace step instead of being re-sent on every turn. Returns (slim result, diagnostics)."""
    if not isinstance(out, dict) or "records" not in out:
        return out, None
    diag = {"retrieval": out.get("retrieval"), "scores": {r["doc_id"]: r.get("scores") for r in out["records"]}}
    slim = {k: v for k, v in out.items() if k not in ("retrieval", "how_to_weigh")}
    slim["records"] = [{k: v for k, v in r.items() if k != "scores"} for r in out["records"]]
    return slim, diag


def render(out, args=None, cap=RESULT_CHAR_CAP):
    """Tool result -> JSON text for the model. Never cuts mid-JSON: when over the cap, whole items are dropped from the
    longest list and the result says so (truncated, omitted, next_offset) so the agent can page instead of guessing."""
    def dumps(o):
        return json.dumps(tabulate(o), ensure_ascii=False, separators=(",", ":"))
    text = dumps(out)
    if len(text) <= cap:
        return text
    if isinstance(out, list):
        out = {"items": out}
    out = dict(out)
    lists = [k for k, v in out.items() if isinstance(v, list) and v]
    if not lists:
        out = {k: (v[:cap // 2] if isinstance(v, str) else v) for k, v in out.items()}
        out["truncated"] = True
        return dumps(out)
    key = max(lists, key=lambda k: len(dumps(out[k])))
    items, start = out[key], int((args or {}).get("offset") or 0)
    n = len(items)
    while n > 1 and len(dumps({**out, key: items[:n], "truncated": True, "omitted": len(items) - n, "next_offset": start + n})) > cap:
        n = max(1, int(n * 0.8)) if n > 5 else n - 1
    out.update({key: items[:n], "truncated": True, "omitted": len(items) - n + int(out.get("omitted", 0)), "next_offset": start + n})
    return dumps(out)


def _doc_ids_in(o, acc):
    """Every document id mentioned in a tool result: values of doc_id and of keys ending in doc_id(s)."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "doc_id" or k.endswith("doc_ids") or k.endswith("_doc_id"):
                acc.update([v] if isinstance(v, str) else [x for x in (v or []) if isinstance(x, str)])
            else:
                _doc_ids_in(v, acc)
    elif isinstance(o, list):
        for x in o:
            _doc_ids_in(x, acc)
    return acc


def _is_empty(result):
    return (isinstance(result, dict) and (result.get("count") == 0 or "error" in result)) or result in ([], "", None) \
        or (isinstance(result, dict) and result.get("sufficient") is False)


def _lines(x):
    return [s.strip() for s in (x or []) if isinstance(s, str) and s.strip()] if isinstance(x, list) else []


def normalise_final(final):
    """Coerce whatever the model sent into the canonical shape (types only; no judgement here)."""
    final = final if isinstance(final, dict) else {}
    ans = final.get("answer")
    if isinstance(ans, (list, dict)):
        ans = json.dumps(ans, ensure_ascii=False)
    facts = []
    for f in final.get("found_facts") or []:
        if isinstance(f, dict) and f.get("fact"):
            facts.append({"fact": str(f["fact"]), "doc_ids": [d for d in (f.get("doc_ids") or []) if isinstance(d, str)]})
    return {"status": final.get("status") if final.get("status") in STATUSES else None,
            "answer": (str(ans).strip() if ans is not None else ""), "explanation": str(final.get("explanation") or "").strip(),
            "doc_ids": [d for d in (final.get("doc_ids") or []) if isinstance(d, str)], "found_facts": facts,
            "missing_facts": _lines(final.get("missing_facts")), "conflicts": _lines(final.get("conflicts"))}


def gate_problems(f, steps, read, forced=False):
    """What is wrong with the claimed status, judged from the run itself. [] means the status stands."""
    problems = []
    tg_lookup = any(s["tigergraph"] and s["tool"] != "verify_citations" for s in steps)
    text_search = any(s["tool"] in TEXT_SEARCH_TOOLS for s in steps)
    cited = [d for d in dict.fromkeys(f["doc_ids"] + [d for ff in f["found_facts"] for d in ff["doc_ids"]]) if d in read]
    if f["status"] is None:
        problems.append("status must be answered, partial or not_in_corpus")
    elif f["status"] == "not_in_corpus":
        if not tg_lookup:
            problems.append("not_in_corpus needs at least one TigerGraph lookup (a structured tool) in this run")
        if not text_search:
            problems.append("not_in_corpus needs at least one text search (vector_search, source_records or get_chunks) in this run")
    elif f["status"] == "partial":
        if not (f["missing_facts"] or f["conflicts"]):
            problems.append("partial needs missing_facts or conflicts saying exactly what is missing or unresolved; "
                            "if nothing is missing, the status is answered")
    else:  # answered
        if not f["answer"]:
            problems.append("answered needs a non-empty answer")
        if not cited:
            problems.append("answered needs doc_ids (or found_facts) naming documents that appeared in your tool results")
        if f["missing_facts"] or f["conflicts"]:
            problems.append("answered cannot list missing_facts or conflicts: use partial")
    return problems, cited


def finalize(f, steps, read, forced=False):
    """Deterministic last word on status, answer and citations. Returns (status, answer, explanation, citations_candidates, notes)."""
    problems, cited = gate_problems(f, steps, read, forced)
    status, answer, expl, notes = f["status"], f["answer"], f["explanation"], []
    if problems:
        # The agent had its chances to fix this (see run): never let an unsupported status through.
        if status == "not_in_corpus":
            status, answer = "partial", None
            f["missing_facts"] = f["missing_facts"] or ["the requested fact (the search was not completed: " + "; ".join(problems) + ")"]
        elif status in ("answered", None) or (status == "partial" and not (f["missing_facts"] or f["conflicts"])):
            if cited and answer and not (f["missing_facts"] or f["conflicts"]) and status == "partial":
                status = "answered"  # complete, cited, nothing missing: the gap claim was empty
            elif answer or cited:
                status = "partial"
                f["missing_facts"] = f["missing_facts"] or ["support for the answer could not be confirmed from documents read in this run"]
            else:
                status, answer = "partial", None
                f["missing_facts"] = f["missing_facts"] or ["no supported answer was produced"]
        notes.append("status adjusted by the evidence gate: " + "; ".join(problems))
    if status == "answered" and forced and not cited:
        status = "partial"
    if status == "not_in_corpus":
        answer = None
    if notes:
        expl = (expl + " " if expl else "") + f"[{notes[0]}]"
    if status == "partial" and (f["missing_facts"] or f["conflicts"]):
        gap = "; ".join(f["missing_facts"] + [f"unresolved: {c}" for c in f["conflicts"]])
        if gap and gap.lower() not in expl.lower():
            expl = (expl + " " if expl else "") + f"Missing or unresolved: {gap}."
    return status, answer, expl, cited, notes


def run(question: str, tb, qid: str = "q", prior_steps=None) -> dict:
    """Answer one question. Returns the round two answer line (without qid ordering concerns).
    prior_steps: trace steps of an earlier failed attempt, kept in this trace so its tokens and time are not lost."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    seen_calls, read, ledger = set(), set(), evidence.Ledger()
    final, stop_reason, rejections, forced = None, "step_budget", 0, False
    error = None
    with trace_ctx.tracing(qid, prior_steps) as tr:
        for _ in range(MAX_STEPS):
            with tr.step("orchestrator"):
                r = chat(messages, tools=TOOLS, max_tokens=ORCH_MAX_TOKENS)
            messages.append(r.message)
            if not r.tool_calls:  # plain text: not a final answer; ask for a proper finish
                messages.append({"role": "user", "content": "Call a tool, or call finish with your structured answer."})
                stop_reason = "no_tool_call"
                continue
            for call in r.tool_calls:
                name, args = call.name, call.args or {}
                if name == "finish":
                    cand = normalise_final(args)
                    problems, _ = gate_problems(cand, tr.steps, read)
                    if problems and rejections < MAX_GATE_REJECTIONS:
                        rejections += 1
                        out = {"error": "finish rejected: " + "; ".join(problems) + ". Fix it (search more, or change the status) and call finish again."}
                        with tr.step("finish_rejected", params={"problems": problems}) as st:
                            st["agent"], st["rows"] = "Orchestrator", 0
                    else:
                        final, out = cand, {"ok": True}
                else:
                    with tr.step(name, params=dict(args)) as st:
                        sig = (name, json.dumps(args, sort_keys=True))
                        try:
                            if sig in seen_calls:  # loop guard: push the orchestrator to change strategy
                                out = {"error": "duplicate call: you already ran this exact call. Use a different tool or parameters, or finish."}
                            else:
                                seen_calls.add(sig)
                                out = _execute(tb, name, args, question)
                                if name == "source_records":
                                    out, diag = slim_source_records(out)
                                    if diag:
                                        st["params"]["diagnostics"] = diag
                        except Exception as e:  # tool errors are fed back so the agent can recover
                            out = {"error": str(e)[:300]}
                        st["agent"] = AGENT_OF.get(name, "?")
                        st["empty"] = _is_empty(out)
                        if name in ("vector_search", "source_records") and getattr(tb, "last_retriever", None):
                            st["params"]["retriever"] = tb.last_retriever
                            if getattr(tb, "fallback_reason", None):
                                st["params"]["fallback_reason"] = tb.fallback_reason
                        if st["rows"] is None:
                            st["rows"] = out.get("count", len(out.get("records", []))) if isinstance(out, dict) else (len(out) if isinstance(out, list) else 1)
                    _doc_ids_in(out, read)
                    ledger.record(name, out)
                messages.append({"role": "tool", "name": name, "tool_call_id": call.id, "content": render(out, args)})
            if final is not None:
                stop_reason = "finish_called"
                break
        if final is None:  # budget exhausted: force a final answer, with one repair attempt if the JSON is unusable
            forced = True
            messages.append({"role": "user", "content": FORCED_PROMPT})
            for attempt in range(2):
                with tr.step("orchestrator_forced_answer" if attempt == 0 else "orchestrator_forced_answer_repair"):
                    r = chat(messages, max_tokens=FORCED_MAX_TOKENS, response_format={"type": "json_object"})
                try:
                    final = normalise_final(json.loads(r.text or "{}"))
                    if final["status"]:
                        break
                except json.JSONDecodeError:
                    pass
                messages.append({"role": "user", "content": "That was not valid JSON for the schema. Reply again with JSON only, shorter."})
            if not final or not final["status"]:
                error = "unparseable_final_answer"
                final = normalise_final({"status": "partial", "answer": "", "explanation": "The system could not produce a parseable final answer.",
                                         "missing_facts": ["a final answer (system failure, not a statement about the corpus)"]})
            stop_reason = "step_budget_forced_answer"

        status, answer, explanation, cited, _ = finalize(final, tr.steps, read, forced)
        # Citations come only from the ledger: read in this run, supporting a claim, not contradicting it.
        if status != "not_in_corpus":
            with tr.step("check_citations", params={"candidates": list(cited)}) as st:
                st["agent"] = "EvidenceEvaluator"
                final["doc_ids"] = list(cited)
                kept, rejected = evidence.check_citations(final, ledger, evidence.llm_adjudicator(chat))
                if not kept and status == "answered":
                    kept = evidence.aggregate_citations(final, ledger)
                    st["params"]["aggregate_fallback"] = bool(kept)
                st["params"]["rejected"], st["rows"] = rejected, len(kept)
            cited = kept
            if rejected:
                explanation = (explanation + " " if explanation else "") + f"[{len(rejected)} citation(s) removed by the evidence checker.]"
        # Existence in TigerGraph.
        with tr.step("verify_citations", params={"doc_ids": cited}) as st:
            citations = tb.verify_docs(cited) if cited else []
            st["agent"] = "EvidenceEvaluator"
            st["rows"] = len(citations)
        if status == "answered" and not citations:
            status = "partial"
            explanation = (explanation + " " if explanation else "") + "[No cited document could be verified in TigerGraph.]"
        if status == "not_in_corpus":
            citations = []
        res = {"status": status, "answer": answer or None, "explanation": explanation, "citations": citations,
               "input_tokens": tr.input_tokens, "output_tokens": tr.output_tokens,
               "latency_ms": tr.latency_ms(), "trace": tr.steps, "stop_reason": stop_reason,
               "gate_rejections": rejections}
        if error:
            res["error"] = error
        return res
