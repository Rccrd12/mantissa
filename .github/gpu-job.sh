#!/bin/bash
# The job .github/workflows/gpu-run.yml runs on the GPU runner: whatever the work in progress needs measured on a real
# card.  It changes with that work; the run's summary and its files (the artifact) are what it reports.
# $1: the folder for the files to keep.  Writes $1/summary.md.
#
# This branch: Mantissa against Strata's GGUF engine (MIT, github.com/Niko1221/Strata, the q4_lite build) on the same
# GSQ-RCO IQ3_XXS file - prompt reading phase by phase and a plain decode - to see where Strata's speed comes from.
# Parts (PARTS): parity (the fused prompt experts against MMQ and FP16: teacher-forced KL), strata (the speed against
# Strata: this branch, without the fused kernels, as before, and Strata), all = both.
set -uo pipefail
OUT=$1
REPO_DIR=$(pwd)
mkdir -p "$OUT"
S=$OUT/summary.md
trap 'echo "===== summary.md ====="; cat "$S"' EXIT
say() { echo "$@" | tee -a "$S"; }
PARTS=${PARTS:-parity}   # (this commit: the bigger parity run only)
want() { [[ ",$PARTS," == *",all,"* || ",$PARTS," == *",$1,"* ]]; }
export PATH=/usr/local/cuda/bin:$PATH
say "parts: $PARTS"
say "- GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader)"
say "- CPU: $(nproc) threads, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
free -g | head -2 | sed 's/^/    /' | tee -a "$S"
df -h "$HOME" | tail -1 | sed 's/^/    /' | tee -a "$S"

MODELS=$HOME/mantissa-models
QUANT=${QWEN_QUANT:-qwen4-35b-gsq-iq3_xxs}
STRATA_REV=3c18849d1ec6a9d737c05a691b0f339f502da6e5   # engine 0.1.78, 2026-12-08
SD=$HOME/strata-src
SB=$HOME/strata-build-q4lite
SM=$HOME/strata-models/gsq-iq3_xxs

export REPO_DIR
if want strata || want parity; then
  # 1. Mantissa: this branch, set up as a user's would be (the model is already in ~/mantissa-models)
  MB=$HOME/mantissa-vs
  [ -d "$MB/.git" ] || git clone -q "$(git -C "$REPO_DIR" remote get-url origin)" "$MB"
  git -C "$MB" fetch -q origin "$(git -C "$REPO_DIR" rev-parse HEAD)" && git -C "$MB" checkout -q --force FETCH_HEAD
  t0=$(date +%s)
  ( cd "$MB" && ./mantissa.sh --setup --yes --plain --download-model --no-start --no-vision --drafting on \
      --qwen-quant "$QUANT" --models-dir "$MODELS" ) > "$OUT/mantissa-setup.txt" 2>&1
  say "- Mantissa $(git -C "$MB" log --oneline -1 | cut -c1-80): setup exit $? in $(( $(date +%s) - t0 )) s"
  MCFG=$MB/mantissa-qwen4-35b.json
  [ -f "$MCFG" ] || { say "no Mantissa config"; tail -20 "$OUT/mantissa-setup.txt" >> "$S"; exit 1; }
  cp "$MCFG" "$OUT/"
  MPY=$MB/.venv/bin/python; [ -x "$MPY" ] || MPY=python3
  SHARD1=$("$MPY" -c 'import json,sys; a=json.load(open(sys.argv[1]))["args"]; print(a[a.index("--native")+1])' "$MCFG")
  SHARD2=$("$MPY" -c 'import json,sys; a=json.load(open(sys.argv[1]))["args"]; print(a[a.index("--ple-gguf")+1])' "$MCFG")
  say "- shards: $SHARD1 / $SHARD2"

  # 2. (-j 6: at -j 24 nvcc 13.2 died with a segmentation fault on the 24 GB runner)
  # Strata at a pinned commit, the q4_lite engine (as tools/packaging/build_cuda_linux.sh with SHAPE=q4_lite), sm_120 only
  [ -d "$SD/.git" ] || git clone -q https://github.com/Niko1221/Strata "$SD"
  git -C "$SD" fetch -q origin "$STRATA_REV" 2>/dev/null; git -C "$SD" checkout -q --force "$STRATA_REV"
  if [ ! -x "$SB/strata" ] || [ "$(cat "$SB/.rev" 2>/dev/null)" != "$STRATA_REV" ]; then
    t0=$(date +%s)
    G=(-G Ninja); command -v ninja > /dev/null || G=()
    cmake "${G[@]}" -S "$SD/engine" -B "$SB" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
        -DSTRATA_EXPERIMENTAL_SM60=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
        -DSTRATA_GEOMETRY=q4_lite "-DCMAKE_CUDA_ARCHITECTURES=120-real" > "$OUT/strata-cmake.log" 2>&1 &&
      cmake --build "$SB" --target strata -j 6 > "$OUT/strata-build.log" 2>&1 && echo "$STRATA_REV" > "$SB/.rev"
    say "- Strata ${STRATA_REV:0:10} q4_lite build: exit $? in $(( $(date +%s) - t0 )) s"
    if [ "$(cat "$SB/.rev" 2>/dev/null)" != "$STRATA_REV" ]; then
      # (the job goes on without Strata: parity and Mantissa's own arms)
      { echo "cmake:"; tail -40 "$OUT/strata-cmake.log"; echo "build:"; grep -iE "error|fatal" "$OUT/strata-build.log" | head -30;
        tail -30 "$OUT/strata-build.log"; } 2>&1 | cut -c1-300 | sed 's/^/    /' | tee -a "$S"
      rm -f "$SB/strata"
    fi
  fi
  STRATA_OK=0; [ -x "$SB/strata" ] && STRATA_OK=1
  [ $STRATA_OK = 1 ] && say "- $("$SB/strata" --version 2>&1 | head -1) / geometry: $("$SB/strata" --geometry 2>&1 | head -1)"

  # 3. Strata's view of the file, as its setup makes it: the 40-block trunk, the iq_pack, a uniform 40 x 256 profile
  mkdir -p "$SM"
  if [ $STRATA_OK = 1 ] && [ ! -f "$SM/.ok" ]; then
    t0=$(date +%s)
    "$MPY" "$SD/terminal/tools/qwen4_split_gguf.py" --gguf "$SHARD1" --out "$SM/trunk40.gguf" > "$OUT/strata-split.txt" 2>&1 &&
    "$MPY" "$SD/terminal/tools/iq_pack.py" --gguf "$SM/trunk40.gguf" --out "$SM/pack" --compat-bf16 > "$OUT/strata-pack.txt" 2>&1 &&
    "$MPY" - "$SM/profile.bin" <<'EOF' && touch "$SM/.ok"
import struct, sys
n_layer, n_expert = 40, 256
ranked = [(l, e) for e in range(n_expert) for l in range(n_layer)]
table = [[-1] * n_expert for _ in range(n_layer)]
for slot, (l, e) in enumerate(ranked):
    table[l][e] = slot
with open(sys.argv[1], "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
    for l, e in ranked:
        f.write(struct.pack("<HH", l, e))
    for l in range(n_layer):
        f.write(struct.pack("<%di" % n_expert, *table[l]))
EOF
    say "- Strata's trunk view and pack: $([ -f "$SM/.ok" ] && echo ok || echo FAILED) in $(( $(date +%s) - t0 )) s ($(du -sh "$SM" | cut -f1))"
    [ -f "$SM/.ok" ] || { tail -15 "$OUT/strata-split.txt" "$OUT/strata-pack.txt" | sed 's/^/    /' | tee -a "$S"; STRATA_OK=0; }
  fi
  head -45 "$SM/pack/native_experts.txt" > "$OUT/native_experts.txt" 2>/dev/null
  say '- the experts per layer (layer gu_type d_type ...):'
  awk '{print $2"/"$3}' "$SM/pack/native_experts.txt" 2>/dev/null | sort | uniq -c | tr '\n' ' ' | sed 's/^/    /' >> "$S"; say ""

  SARGS="--pack $SM/pack --native $SM/trunk40.gguf --native-dense-gguf $SM/trunk40.gguf --ple-gguf $SHARD2 \
--expert-profile $SM/profile.bin --expert-cache auto --vram-reserve-mib 512 --kv int8 --max-context 65536"
  if want parity; then
    say ""; say "## Parity: fused / MMQ / FP16 prompt experts (teacher-forced, every 8th position of 4,500 tokens)"; say ""
    "$MPY" "$REPO_DIR/.github/fused_parity.py" "$MB" "$MCFG" "$OUT/parity" > "$OUT/parity.txt" 2>&1
    say "exit $?"; cat "$OUT/parity.txt" >> "$S"
    grep -h "experts by layer\|equal cut\|direct groups" "$OUT"/parity/*.log 2>/dev/null | sort -u | head -5 | cut -c1-400 | sed 's/^/    /' >> "$S"
  fi
  if want strata; then
  say ""
  say "## Mantissa against Strata (same file, CLI, A B A B; chunk 4096, KV int8 for both)"
  say "(arms: this branch; [MANTISSA_PF_FUSED=0] without the fused kernels; [..., MANTISSA_PREFILL_EQUAL=0] = as before)"
  say ""
  SEXE=""; [ $STRATA_OK = 1 ] && SEXE="$SB/strata"
  "$MPY" "$REPO_DIR/.github/vs_strata.py" --mantissa-config "mantissa=$MCFG" --strata-exe "$SEXE" \
      --strata-args "$SARGS --spec 2" --strata-variants "${VARIANTS:-}" --repo "$MB" --out "$OUT/vs" \
      --mantissa-variants "MANTISSA_PF_FUSED=0|MANTISSA_PF_FUSED=0,MANTISSA_PREFILL_EQUAL=0" --mantissa-extra "--kv int8" \
      --chunk 4096 --lengths "${LENGTHS:-2200,5500,16384}" --cycles 2 > "$OUT/vs.txt" 2>&1
  say "exit $?"
  sed -n '/^| arm/,$p' "$OUT/vs.txt" >> "$S"
  grep -E "^  |^cycle" "$OUT/vs.txt" | head -40 | sed 's/^/    /' >> "$S"
  # the lines each engine says about itself at start (defaults, cache, PCIe, prompt path)
  for f in "$OUT"/vs/strata_prefill_16384-1.log "$OUT"/vs/mantissa_prefill_16384-1.log "$OUT"/vs/strata_decode-1.log "$OUT"/vs/mantissa_decode-1.log; do
    [ -f "$f" ] || continue
    say ""; say "### $(basename "$f")"; say '```'
    grep -iE "default|pcie|cache|prompt|prefill|fused|mmq|share|worker|hit|chunk|timeline|host:" "$f" | grep -v "^CMD" | cut -c1-260 | head -60 >> "$S"
    say '```'
  done
  fi
fi
