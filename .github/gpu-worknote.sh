#!/bin/bash
# RESUME_REF's tools/worknote_check.py (PR 282) on a rented Linux machine, with the models gpu-older-cards.sh left there:
# does a model at 2-3 bits keep the work note of a long job?  Quality, not speed.  The commands the model runs go through
# .github/linux_sandbox.py: as nobody, without network.  gpu-job.sh runs it for the part worknote.
# $1: the folder for the files to keep.  Writes $1/summary.md.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=$1
S=$OUT/summary.md
: > "$S"
say() { echo "$@" | tee -a "$S"; }
export PATH=/usr/local/cuda/bin:$PATH
{ git fetch -q --unshallow origin; git fetch -q origin "$RESUME_REF" &&
  git -c user.name=gpu-run -c user.email=gpu-run@localhost merge -q --no-edit FETCH_HEAD; } > "$OUT/merge.log" 2>&1 ||
  { say "$RESUME_REF does not merge: $(tail -1 "$OUT/merge.log")"; exit 1; }
say "- with $RESUME_REF ($(git rev-parse --short FETCH_HEAD))"
HERE=/srv/worknote                      # (the chats' folders are beside the config: nobody can't enter /root)
mkdir -p "$HERE" && chmod 755 "$HERE"
GSQ=$(python3 -c 'import sys; sys.path.insert(0, "tools"); import mantissa_quants as Q; print(Q.QWEN4_GSQ)')
cat > "$HERE/serve.py" <<EOP
import runpy, sys
sys.path[:0] = ["$PWD", "$PWD/tools"]
from serve import sandbox
sandbox._check = lambda: (True, "")
sys.argv = ["server.py", "--engine", "mantissa", "--config", sys.argv[1], "--port", "18080"]
runpy.run_path("$PWD/serve/server.py", run_name="__main__")
EOP
bad=0
for m in ${LIST:-qwen mistral}; do
  case $m in
    qwen)    flag=(--qwen-quant "$GSQ") ;;
    mistral) flag=(--model mistral-5-nano-iq2_xxs) ;;
    *) say "$m: not one of qwen mistral"; continue ;;
  esac
  say ""
  say "## $m"
  say ""
  touch "$OUT/.start"
  ./mantissa.sh --setup --yes --plain --no-start --no-vision --no-tune-pc --drafting on --models-dir "$HOME/mantissa-models" \
    "${flag[@]}" > "$OUT/$m-setup.log" 2>&1 || { say "the setup failed: $(tail -2 "$OUT/$m-setup.log")"; bad=1; continue; }
  cf=$(find . -maxdepth 1 -name 'mantissa-*.json' -newer "$OUT/.start" -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2)
  cp "$cf" "$HERE/$m.json"
  MANTISSA_SANDBOX=$PWD/.github/linux_sandbox.py MANTISSA_AUTO_TUNE=0 .venv/bin/python "$HERE/serve.py" "$HERE/$m.json" \
    > "$OUT/$m-server.log" 2>&1 &
  pid=$!
  for _ in $(seq 150); do
    curl -sf -m 3 http://127.0.0.1:18080/health > "$OUT/$m-health.json" && break
    kill -0 "$pid" 2> /dev/null || break
    sleep 2
  done
  timeout 4500 .venv/bin/python tools/worknote_check.py --url http://127.0.0.1:18080 --runs "${ROUNDS:-2}" --out "$OUT/$m-worknote.json" \
    2>&1 | tee "$OUT/$m-check.log"
  [ "${PIPESTATUS[0]}" = 0 ] || bad=1
  { echo '```'; cat "$OUT/$m-check.log"; echo '```'; } >> "$S"
  kill "$pid" 2> /dev/null; wait "$pid" 2> /dev/null
done
exit "$bad"
