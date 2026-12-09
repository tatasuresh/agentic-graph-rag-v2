# Public-set regression table, section 2 (accuracy and honesty)

Scores are from a quick development judge (an LLM grading each answer against the public reference, strict on names, numbers
and completeness), not the rewritten `eval/judge_round2.py` (task 5.3). Treat them as indicative.
No hidden question was used, and no rule looks at question text.

| Run | Change | Correct /50 | Mean tokens/question | Mean latency |
|---|---|---|---|---|
| 1 | Section 2 as first implemented (installed queries, Fact vertices, hybrid retrieval, evidence gate) | 47 | 26.1k | 20.5 s |
| 2 | Event names matched on a normalised key (repeat champions, series); prompt: absence of an edition is not a gap, official value missing means not_in_corpus | 48 | 24.0k | 19.4 s |
| 3 (7 questions) | Prompt: only unverified or rival claims means partial | 7/7 statuses match the references (001, 011, 029, 046, 048, 049, 050); answer content not re-judged | n/a | n/a |

Remaining differences against the references: r2-pub-013 adds Simone Biles's team all-around golds (the reference lists only
individual events, which are the medals stored per athlete in the graph; team members are stored under a combined name).

## Section 3 (source authority, links, claims)

| Run | Change | Correct /50 | Mean tokens/question | Mean latency |
|---|---|---|---|---|
| 4 | Authority tiers from the classification manifest, UTC times, ABOUT links, `source_records` recall with diagnostics, `claims_about` | 49 | 28.1k | 21.7 s |

Dev judge, indicative only. The one miss is r2-pub-013 (team medals added), unchanged from section 2.

## Batch B (after sections 4 and 5; first run with the rewritten trace code and judge)

Run through `./run.sh` (preflight, run manifest, query log), 4 workers, 297 s wall clock. Scored by `eval/judge_round2.py` with
`claude-opus-5-5` (Anthropic, independent of the Gemini system), strict per-fact scoring over all 50 questions.

| Measure | Value |
|---|---|
| Fully correct | 47 / 50 (94.0%); status correct 50/50; mean fact F1 0.991 |
| By style | list 11/13, object 13/14, single value 17/17, partial 2/2, not_in_corpus 4/4 |
| Misses | r2-pub-013 and 015 add team medals the reference does not list (extra items); r2-pub-045 omits the nations count (31) that the reference includes |
| Citations vs reference documents | mean recall 0.90, mean precision 0.90 |
| Trace checks | tokens, step times and query log reconcile for all 50; no system errors |
| Mean tokens / question | 31.2k (5.3 LLM calls, 9.7 TigerGraph steps, 20.7 trace steps); mean latency 23.6 s, p95 42.2 s |
| Cost (prices in `.env`) | USD 1.38 for the 50 questions |
| Answers with a substantive TigerGraph step | 50 / 50 |

The first scoring pass gave 43/50: the judge prompt counted correct explanatory detail in free-text answers as "unsupported
extras" (041, 047, 024). The prompt now penalises extras only for items added to a requested list; the same answers were
re-scored, not re-run. Earlier dev-judge scores (49/50) came from a different, more lenient judge and are not comparable.
Tokens per question are about 9% above run 5 (28.7k); run-to-run variation in how many tool calls the agent makes is likely
responsible, but this was not isolated. Section 6 targets token use.

## Batch C (section 6: efficiency), compared with Batch B on the same 50 questions

Changes: system prompt no longer repeats the tool list (tool schemas carry it) and tool descriptions are shorter (prompt plus schemas
about 25% smaller); lists of flat rows are sent as `columns` + `rows`; `source_records` diagnostics (scores, candidate counts,
standing guidance) go to the trace step, not to the model on every turn; citations are verified with one installed query
(`docs_exist`) instead of one REST call per document; cached prompt tokens are now recorded (`cached_input_tokens_total`).
Same settings as B (4 workers, `claude-opus-5-5` judge). Not done: the optional two-tier model setup (risk to answers that are
already right), parallel TigerGraph calls inside a tool (the trace is per thread; the gain is small), `check_evidence` removal
(it is already almost never called: 0 of 50 runs).

| | Batch B | Batch C |
|---|---|---|
| Fully correct | 47/50 (94.0%) | 47/50 (94.0%), mean fact F1 0.995 |
| Misses | 013, 015, 045 | 013, 048, 050 |
| Mean tokens / question | 31.2k | 27.6k (-11%) |
| Cost, 50 questions (prices in `.env`) | USD 1.38 | USD 1.24 (-10%) |
| TigerGraph calls / question | 9.7 | 7.0 (-28%) |
| Citation verification time / question | 3.4 s | 1.5 s |
| Mean latency (p95) | 23.6 s (42.2 s) | 25.6 s (53.2 s) |
| Prompt tokens served from the implicit cache | not recorded | 294k of 1.38M (21%) |

Accuracy is unchanged in count; the misses differ because of run-to-run variation (015 and 045 are now right, 048 and 050
are now wrong). r2-pub-048 is on the boundary between `answered` and `partial` for the same evidence: three earlier runs gave
`partial`, and three repeats after the change gave `partial`, `partial`, `answered`. r2-pub-050 is judged missing one of the two
unverified estimates. Latency did not improve although the call count fell: the mean TigerGraph call was slower in this run
(1.6 s against 1.0 s in B) and the model turns are unchanged at 4.9 per question, so the extra time is Savanna response time, not
the code. The remaining time is model turns (12.7 s of 25.6 s) and TigerGraph calls (11.3 s).

## Batch D (final submission runs)

`./run.sh` with `WORKERS=1` on the public and hidden sets; public 45/50 (90.0%) under the `claude-opus-5-5` judge, status accuracy 98%,
mean fact F1 0.987. The first public attempt had one system failure (a local DNS outage while calling the model API, question
r2-pub-015); it was recorded as an `error` line with its trace, `--rerun-failed` was fixed to carry the failed attempt's trace, and
the whole public set was re-run for clean files. The hidden run used the code before that fix, which only affects the re-run
path. Price date 2026-12-10 was added to `metrics.json` and the run manifests after the runs.
