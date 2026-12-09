#!/bin/bash
# The job .github/workflows/gpu-run.yml runs on the GPU runner: whatever the work in progress needs measured on a real
# card.  It changes with that work; the run's summary and its files (the artifact) are what it reports.
# $1: the folder for the files to keep.  Writes $1/summary.md.
# This branch (anyone else's Qwen4-35B-A3B files): every quant of two fine-tunes' repositories read in their headers
# (tools/hf_quant.py survey), then the setup's own check of a few (mantissa.py qwen_external) - nothing downloaded.
set -uo pipefail
OUT=$1
mkdir -p "$OUT"
S=$OUT/summary.md
trap 'echo "===== summary.md ====="; cat "$S"' EXIT
say() { echo "$@" | tee -a "$S"; }
PY=$HOME/mantissa-ab/head/.venv/bin/python
[ -x "$PY" ] || PY=python3
say "## Anyone else's Qwen4-35B-A3B files: headers ($(git log --oneline -1 | cut -c1-60))"
df -h "$HOME" | tail -1 >> "$S"
for repo in synthetic0x/Qwen4-35B-A3B-Heretic-GGUF orcarouter/Qwen4-35B-A3B-abliterated-GGUF; do
  say ""
  say "### $repo"
  timeout 1800 "$PY" tools/hf_quant.py survey "$repo" --json "$OUT/survey-$(echo "$repo" | tr / _).json" >> "$S" 2>&1 ||
    say "survey: exit $?"
  "$PY" - "$OUT/survey-$(echo "$repo" | tr / _).json" >> "$S" 2>&1 <<'PYEOF'
import json, sys
for r in json.load(open(sys.argv[1])):
    c = r.get("check") or {}
    print(f"- {r['quant']}: ple_file={c.get('ple_file')} named={c.get('named_types')} fetched={c.get('fetched_bytes')}")
PYEOF
done
say ""
say "### the setup's check (mantissa.py qwen_external, nothing downloaded)"
say '```'
for q in IQ4_XS Q4_K_S SMX4_L IQ3_XXS; do
  timeout 600 "$PY" - "$q" >> "$S" 2>&1 <<'PYEOF'
import sys
sys.argv = [sys.argv[0]] + sys.argv[1:]
sys.path.insert(0, ".")
sys.path.insert(0, "tools")
import mantissa
q = sys.argv[1]
try:
    key = mantissa.qwen_external("synthetic0x/Qwen4-35B-A3B-Heretic-GGUF", q)
    e = mantissa.qwen_entry(key)
    print(q, "->", key, "|", mantissa.Q.shown("qwen", key, e["download_gb"]), "| ngram", e["ngram"])
except SystemExit as x:
    print(q, "-> refused:", x)
PYEOF
done
say '```'
