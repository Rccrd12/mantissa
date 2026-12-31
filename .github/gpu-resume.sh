#!/bin/bash
# PR 280 (Mistral 5 Nano goes on from the right place) on a rented machine gpu-older-cards.sh set up: its own check,
# .github/pr280/pr280_check.py, on main's engine against the PR's, then on this commit's against this commit's with the
# PR merged in.  gpu-job.sh runs it for the part resume.  RESUME_REF: the PR's branch or commit.
# $1: the folder for the files to keep.  Writes $1/summary.md.
set -uo pipefail
main() {
  cd "$(dirname "$0")/.." || exit 1
  local OUT=$1 S=$1/summary.md BASE=28d56da0 E=build/mantissa-nemochonk W=$HOME/pr280 cf rc=0 r here
  : > "$S"
  say() { echo "$@" | tee -a "$S"; }
  export PATH=/usr/local/cuda/bin:$PATH
  here=$(git rev-parse HEAD)
  touch "$OUT/.start"
  ./mantissa.sh --setup --yes --plain --no-start --no-vision --no-tune-pc --drafting on --models-dir "$HOME/mantissa-models" \
    --model mistral-5-nano > "$OUT/setup.log" 2>&1 || { say "the setup failed: $(tail -3 "$OUT/setup.log")"; exit 1; }
  cf=$(find . -maxdepth 1 -name 'mantissa-*.json' -newer "$OUT/.start" -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2)
  # (outside the checkout, which changes commit below)
  mkdir -p "$W" && cp .github/pr280/pr280_check.py "$W/" && 
    python3 -c "import lzma, sys; sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" .github/pr280/pr280_chat.json.xz > "$W/pr280_chat.json" &&
    cp "$cf" "$W/config.json" && cp "$E" "$W/mine" || { say "the files could not be copied"; exit 1; }
  git fetch -q --unshallow origin 2> /dev/null
  git fetch -q origin "$RESUME_REF" || { say "$RESUME_REF can't be fetched"; exit 1; }
  local pr; pr=$(git rev-parse FETCH_HEAD)
  build() {   # $1: the name to keep the engine under
    .venv/bin/cmake --build build --target mantissa-nemochonk -j 7 > "$OUT/build-$1.log" 2>&1 && cp "$E" "$W/$1" ||
      { say "the engine of $1 does not build: $(tail -2 "$OUT/build-$1.log")"; return 1; }
  }
  { git checkout -q --detach "$BASE" && build main && git checkout -q --detach "$pr" && build pr &&
    git checkout -q --detach "$here" &&
    git -c user.name=gpu-run -c user.email=gpu-run@localhost merge -q --no-edit "$pr" && build both; } 2>&1 | tee -a "$OUT/git.log"
  git merge --abort 2> /dev/null; git checkout -q --detach "$here"
  say "- main $BASE, the PR $(git rev-parse --short "$pr"), this commit $(git rev-parse --short "$here")"
  for r in "main pr" "mine both"; do
    set -- $r
    [ -x "$W/$1" ] && [ -x "$W/$2" ] || { say "- $1 against $2: no engine"; rc=1; continue; }
    cmp -s "$W/$1" "$W/$2" && { say "- $1 against $2: the same file"; rc=1; continue; }
    say ""
    say "## $1 against $2"
    say ""
    .venv/bin/python "$W/pr280_check.py" --config "$W/config.json" --main "$W/$1" --pr "$W/$2" --out "$OUT/$2" > "$OUT/$2.txt" 2>&1
    say "Exit $? (0 good, 1 wrong, 2 to look at)."
    say ""
    cat "$OUT/$2/pr280.md" >> "$S" 2> /dev/null || { tail -15 "$OUT/$2.txt" | tee -a "$S"; rc=1; }
  done
  exit "$rc"
}
main "$@"
