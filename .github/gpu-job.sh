#!/bin/bash
# The job .github/workflows/gpu-run.yml runs on the GPU runner: whatever the work in progress needs measured on a real
# card.  It changes with that work; the run's summary and its files (the artifact) are what it reports.
# $1: the folder for the files to keep.  Writes $1/summary.md.
# This branch: how many tokens the drafters guess on a fine-tune.  synthetic0x's Heretic IQ4_XS (--qwen-repo) and
# unsloth's UD-IQ4_XS, each set up as a user's is, then tools/dflash2_bench.py on both, the same prompts greedy: the
# MTP drafter from Qwen's updated layer (mtp3p: 2.0.1's setup), DFlash 2 (df), and on Heretic also the MTP layer
# synthetic0x publishes for it (mtp-...-Q8_0.gguf).  Tokens per round and acceptance are the point: this runner's
# 24 GB of RAM do not hold all the experts, so its tok/s are not the laptop's.  The model folders are deleted after.
set -uo pipefail
OUT=$1
REPO_DIR=$(pwd)
mkdir -p "$OUT"
S=$OUT/summary.md
trap 'echo "===== summary.md ====="; cat "$S"' EXIT
say() { echo "$@" | tee -a "$S"; }
HA=$HOME/mantissa-heretic
QM=$HOME/mantissa-models
mkdir -p "$QM"
say "## Drafters on a fine-tune: Heretic IQ4_XS again, with the engine's errors (unsloth's measured in run 48310971440) ($(git log --oneline -1 | cut -c1-60))"
df -h "$HOME" | tail -1 >> "$S"; free -g | head -2 >> "$S"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$S"
[ -d "$HA/.git" ] || git clone -q "$(git -C "$REPO_DIR" remote get-url origin)" "$HA"
git -C "$HA" fetch -q origin "${GITHUB_REF_NAME:-claude/project-thread-ql3mrs}" && git -C "$HA" checkout -q --force FETCH_HEAD
say "checkout: $(git -C "$HA" log --oneline -1 | cut -c1-70)"
before=$(ls "$QM")

setup() {   # name, then the setup's flags for the model
  local name=$1; shift
  local t0=$(date +%s)
  ( cd "$HA" && timeout 9000 ./mantissa.sh --setup --yes --plain --download-model --no-start --no-vision --drafting on \
      --models-dir "$QM" "$@" ) > "$OUT/setup-$name.txt" 2>&1
  say "setup $name: exit $? in $(( $(date +%s) - t0 )) s"
  grep -E '\[ok\]|\[!\]|\[X\]|FAIL|rror' "$OUT/setup-$name.txt" | tail -14 | cut -c1-200 >> "$S"
  [ -f "$HA/mantissa-qwen4-35b.json" ] && cp "$HA/mantissa-qwen4-35b.json" "$OUT/cfg-$name.json"
}
say ""
say '```'
setup heretic --qwen-repo synthetic0x/Qwen4-35B-A3B-Heretic-GGUF --qwen-quant IQ4_XS
say '```'

# synthetic0x's own MTP layer for Heretic, built into a drafter the way the setup builds Qwen's
HM=$QM/heretic-mtp
mkdir -p "$HM"
MTPF=mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf
[ -s "$HM/$MTPF" ] || curl -sSfL -o "$HM/$MTPF" \
  "https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF/resolve/main/$MTPF" 2>> "$OUT/heretic-mtp.txt"
HPY=$HA/.venv/bin/python; [ -x "$HPY" ] || HPY=python3
GPY=$(ls -d "$HA"/third_party/llama.cpp/gguf-py 2>/dev/null | head -1)
( cd "$HA" && MANTISSA_GGUF_PY=$GPY timeout 1800 "$HPY" tools/mtp_from_gguf.py --gguf "$HM/$MTPF" --out "$HM/mtp" ) \
  >> "$OUT/heretic-mtp.txt" 2>&1
say "Heretic's own MTP drafter: exit $? ($(ls "$HM/mtp" 2>/dev/null | tr '\n' ' '))"
tail -15 "$OUT/heretic-mtp.txt" | cut -c1-240 >> "$S"

bench() {   # name, config, out, arms, [mtp dir]
  local name=$1 cfg=$2 out=$3 arms=$4 mtp=${5:-}
  [ -f "$cfg" ] || { say "$name: no config"; return; }
  "$HPY" - "$cfg" "$OUT/cmd-$name.txt" > "$OUT/args-$name.txt" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
args, keep, drop = cfg["args"], [], {"--spec": 1, "--mtp": 1, "--dflash2": 1, "--spec-min-p": 1, "--draft-switch": 0}
i, got = 0, {}
while i < len(args):
    a = args[i]
    if a in drop:
        got[a] = args[i + 1] if drop[a] else True
        i += 1 + drop[a]
        continue
    keep.append(a)
    i += 1
open(sys.argv[2], "w").write("\n".join(keep) + "\n")
print(cfg["exe"])
print(got.get("--mtp", ""))
print(got.get("--dflash2", ""))
print(":".join(cfg.get("lib_dirs") or []))
PYEOF
  local exe=$(sed -n 1p "$OUT/args-$name.txt") cmtp=$(sed -n 2p "$OUT/args-$name.txt") df=$(sed -n 3p "$OUT/args-$name.txt")
  local libs=$(sed -n 4p "$OUT/args-$name.txt")
  [ -n "$mtp" ] || mtp=$cmtp
  [ -f "$mtp/draft_vocab.bin" ] || cp "$cmtp/draft_vocab.bin" "$mtp/" 2>/dev/null   # (the drafter's head subset: the same ids)
  [ -n "$df" ] || df=$QM/Qwen4-35B-A3B-Dflash2
  say ""
  say "### $name ($arms; mtp $(basename "$(dirname "$mtp")")/$(basename "$mtp"))"
  say '```'
  ( cd "$HA" && timeout 5400 "$HPY" tools/dflash2_bench.py --exe "$exe" --cmd-file "$OUT/cmd-$name.txt" --mtp "$mtp" \
      --dflash2 "$df" --config "$cfg" --arms "$arms" --prompts code,math,chat,async --max-new 256 --out "$out" \
      --env "LD_LIBRARY_PATH=$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ) > "$OUT/bench-$name.txt" 2>&1
  say "exit $?"
  sed -n '/^arm   prompt/,$p' "$OUT/bench-$name.txt" | cut -c1-220 >> "$S"
  grep -E "accepted|FAIL" "$OUT/bench-$name.txt" | head -20 | cut -c1-220 >> "$S"
  local bad=$(grep -l "^STDERR" "$out"/*.log 2>/dev/null | head -1)
  if grep -q "FAIL" "$OUT/bench-$name.txt" && [ -n "$bad" ]; then
    say "--- $(basename "$bad"): the command and the end of its stderr"
    head -c 1500 "$bad" | head -3 | cut -c1-1500 >> "$S"
    sed -n '/^STDERR/,$p' "$bad" | tail -25 | cut -c1-240 >> "$S"
    sed -n '/^STDOUT/,/^STDERR/p' "$bad" | tail -8 | cut -c1-240 >> "$S"
  fi
  tail -5 "$OUT/bench-$name.txt" | cut -c1-240 >> "$S"
  say '```'
}
bench heretic "$OUT/cfg-heretic.json" "$OUT/b-heretic" base,mtp3p,df
[ -s "$HM/mtp/dense.txt" ] && bench heretic-own-mtp "$OUT/cfg-heretic.json" "$OUT/b-heretic-own" base,mtp3p "$HM/mtp"

say "kept for the next run (deleted with the instance): $(ls "$QM" | tr '\n' ' ')"
cp "$OUT/cfg-heretic.json" "$OUT/cfg-heretic-args.txt" 2>/dev/null && "$HPY" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['args']))" "$OUT/cfg-heretic.json" | cut -c1-1500 >> "$S"
df -h "$HOME" | tail -1 >> "$S"
