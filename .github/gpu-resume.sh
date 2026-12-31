#!/bin/bash
# PR 280 (Mistral 5 Nano goes on from the right place) on a rented machine gpu-older-cards.sh set up: its own check,
# .github/pr280/pr280_check.py, on main's engine against RESUME_REF's (a branch or a commit: the release's), and where
# that isn't good on main's against the PR's alone.  gpu-job.sh runs it for the part resume.
# $1: the folder for the files to keep.  Writes $1/summary.md.
set -uo pipefail
main() {
  cd "$(dirname "$0")/.." || exit 1
  local OUT=$1 S=$1/summary.md BASE=28d56da0 PR=9f62176aa114a69c017f9510c86784794c32e22a E=build/mantissa-nemochonk W=$HOME/pr280 cf here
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
    cp "$cf" "$W/config.json" || { say "the files could not be copied"; exit 1; }
  git fetch -q --unshallow origin 2> /dev/null
  git fetch -q origin "$RESUME_REF" || { say "$RESUME_REF can't be fetched"; exit 1; }
  local pr; pr=$(git rev-parse FETCH_HEAD)
  build() {   # $1: the name to keep the engine under
    .venv/bin/cmake --build build --target mantissa-nemochonk -j 7 > "$OUT/build-$1.log" 2>&1 && cp "$E" "$W/$1" ||
      { say "the engine of $1 does not build: $(tail -2 "$OUT/build-$1.log")"; return 1; }
  }
  engine() {   # $1: its name, $2: its commit
    git checkout -q --detach "$2" 2>> "$OUT/git.log" && build "$1"
    local ok=$?
    git checkout -q --detach "$here"
    return $ok
  }
  check() {   # main's engine against $1's
    say ""
    say "## main against $1"
    say ""
    .venv/bin/python "$W/pr280_check.py" --config "$W/config.json" --main "$W/main" --pr "$W/$1" --out "$OUT/$1" > "$OUT/$1.txt" 2>&1
    local rc=$?
    say "Exit $rc (0 good, 1 wrong, 2 to look at)."
    say ""
    cat "$OUT/$1/pr280.md" >> "$S" 2> /dev/null || tail -15 "$OUT/$1.txt" | tee -a "$S"
    return $rc
  }
  say "- main $BASE, the engine to check $(git rev-parse --short "$pr"), the PR alone ${PR:0:8}"
  engine main "$BASE" && engine new "$pr" || exit 1
  check new && exit 0
  engine alone "$PR" && check alone
  exit 1
}
main "$@"
