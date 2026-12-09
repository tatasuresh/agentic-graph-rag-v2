#!/usr/bin/env bash
# Answer a question file:  ./run.sh questions_public.jsonl answers_public.jsonl [--rerun-failed] [--workers N]
# Checks the configuration and TigerGraph first (waking a suspended Savanna workspace), then writes the answers, the run
# manifest answers_*.jsonl.manifest.json (wall-clock time, models, prices, corpus hash) and the TigerGraph query log of this
# run, logs/<answers>.tg_query_log.jsonl (one line per TigerGraph call; same qid, step number and timestamp as the traces).
# When answers_public.jsonl and answers_hidden.jsonl both exist, metrics.json is refreshed. Its public accuracy comes
# from answers_public.accuracy.json, which `python -m eval.judge_round2` writes. Exit status 1 = some question failed
# with a system error (listed on stderr); fix the cause and run again with --rerun-failed.
# Use WORKERS=1 for the submission runs (latency is then not distorted by parallel questions).
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:?usage: ./run.sh questions.jsonl answers.jsonl}"; A="${2:?usage: ./run.sh questions.jsonl answers.jsonl}"; shift 2
PY="${PYTHON:-python}"
"$PY" preflight.py
mkdir -p logs
export TG_QUERY_LOG="logs/$(basename "${A%.jsonl}").tg_query_log.jsonl"
case " $* " in *" --rerun-failed "*) ;; *) : > "$TG_QUERY_LOG";; esac
status=0
"$PY" run_questions.py "$Q" "$A" --workers "${WORKERS:-4}" "$@" || status=$?
if [ -f answers_public.jsonl ] && [ -f answers_hidden.jsonl ]; then
  "$PY" metrics.py answers_public.jsonl answers_hidden.jsonl
fi
exit $status
