#!/bin/bash
# The job .github/workflows/gpu-run.yml runs on the GPU runner: whatever the work in progress needs measured on a real
# card.  It changes with that work; the run's summary and its files (the artifact) are what it reports.
# $1: the folder for the files to keep.  Writes $1/summary.md.
# This branch, a few minutes, nothing downloaded: why Heretic IQ4_XS did not run - the logs the two runs before kept on
# the runner (the engine's runs of 48310971440, the setup of 48314871829), then Qwen's MTP layer read as a drafter again.
set -uo pipefail
OUT=$1
mkdir -p "$OUT"
S=$OUT/summary.md
trap 'echo "===== summary.md ====="; cat "$S"' EXIT
say() { echo "$@" | tee -a "$S"; }
HA=$HOME/mantissa-heretic
QM=$HOME/mantissa-models
R1=$HOME/gpu-out/48310971440
R2=$HOME/gpu-out/48314871829
say "## Why Heretic did not run ($(git log --oneline -1 | cut -c1-60))"
say '```'
say "--- run 1, heretic config args:"
python3 -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['args']))" "$R1/cfg-heretic.json" 2>&1 | cut -c1-1600 >> "$S"
for f in $(ls "$R1"/b-heretic/*.log 2>/dev/null | head -2); do
  say "--- run 1 $(basename "$f")"
  head -1 "$f" | cut -c1-1600 >> "$S"
  sed -n '/^STDERR/,$p' "$f" | tail -30 | cut -c1-260 >> "$S"
  sed -n '/^STDOUT/,/^STDERR/p' "$f" | tail -6 | cut -c1-260 >> "$S"
done
say "--- run 2 setup-heretic.txt, around the MTP drafter:"
grep -n -B3 -A40 "The MTP drafter from" "$R2/setup-heretic.txt" | cut -c1-260 | head -90 >> "$S"
say "--- run 1 setup-heretic.txt, around the MTP drafter:"
grep -n -A12 "The MTP drafter from" "$R1/setup-heretic.txt" | cut -c1-260 | head -30 >> "$S"
say "--- run 1 heretic-mtp.txt (the segfault):"
tail -20 "$R1/heretic-mtp.txt" | cut -c1-260 >> "$S"
say "--- the Heretic file's MTP layer (blk.40)?"
G=$QM/Qwen4-35B-A3B-synthetic0x-Heretic-IQ4_XS/Qwen4-35B-A3B-Heretic-IQ4_XS.gguf
ls -la "$(dirname "$G")" >> "$S" 2>&1
( cd "$HA" && .venv/bin/python - "$G" <<'PYEOF' ) >> "$S" 2>&1
import sys
sys.path.insert(0, "tools")
from gguf_reader import GGUFFile
g = GGUFFile(sys.argv[1])
names = [t.name for t in g.tensors]
print(len(names), "tensors;", "blk.40:", sum(n.startswith("blk.40.") for n in names), "; nextn keys:",
      [k for k in g.metadata if "nextn" in k], "; block_count", g.metadata.get("qwen4exp.block_count"))
PYEOF
say "--- Qwen's MTP layer read as a drafter again (into a scratch folder):"
free -g | head -2 >> "$S"
( cd "$HA" && timeout 900 .venv/bin/python tools/mtp_from_gguf.py --gguf "$QM/Qwen4-35B-A3B-MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
    --out "$HOME/mtp-scratch" ) > "$OUT/mtp-again.txt" 2>&1
say "exit $?"
tail -12 "$OUT/mtp-again.txt" | cut -c1-260 >> "$S"
rm -rf "$HOME/mtp-scratch"
say '```'
