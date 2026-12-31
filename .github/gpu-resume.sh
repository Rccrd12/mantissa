#!/bin/bash
# Mistral 5 Nano's engine from this commit and with RESUME_REF merged in, on one long chat that parts far back
# (.github/resume_ab.py).  gpu-job.sh runs it for the part resume, on the machine gpu-older-cards.sh set up.
# $1: the folder for the files to keep.  Writes $1/summary.md.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=$1
S=$OUT/summary.md
: > "$S"
say() { echo "$@" | tee -a "$S"; }
export PATH=/usr/local/cuda/bin:$PATH
E=build/mantissa-nemochonk
touch "$OUT/.start"
./mantissa.sh --setup --yes --plain --no-start --no-vision --no-tune-pc --drafting on --models-dir "$HOME/mantissa-models" \
  --model mistral-5-nano > "$OUT/setup.log" 2>&1 || { say "the setup failed: $(tail -3 "$OUT/setup.log")"; exit 1; }
cf=$(find . -maxdepth 1 -name 'mantissa-*.json' -newer "$OUT/.start" -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2)
mkdir -p "$HOME/engines"
cp "$E" "$HOME/engines/base"
say "- base: $(git rev-parse --short HEAD)"
{ git fetch -q --unshallow origin; git fetch -q origin "$RESUME_REF" &&
  git -c user.name=gpu-run -c user.email=gpu-run@localhost merge -q --no-edit FETCH_HEAD; } > "$OUT/merge.log" 2>&1 ||
  { say "$RESUME_REF does not merge: $(tail -1 "$OUT/merge.log")"; exit 1; }
say "- new: with $RESUME_REF ($(git rev-parse --short FETCH_HEAD))"
.venv/bin/cmake --build build --target mantissa-nemochonk -j 7 > "$OUT/build.log" 2>&1 || { say "the build failed"; tail -5 "$OUT/build.log" | tee -a "$S"; exit 1; }
cp "$E" "$HOME/engines/new"
cmp -s "$HOME/engines/base" "$HOME/engines/new" && { say "the two engines are the same file"; exit 1; }
.venv/bin/python .github/resume_ab.py "$cf" "$HOME/engines/base" "$HOME/engines/new" "$OUT" 2>&1 | tee "$OUT/resume.log"
rc=${PIPESTATUS[0]}
[ -f "$OUT/resume.md" ] && cat "$OUT/resume.md" >> "$S"
exit "$rc"
