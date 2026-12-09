#!/bin/bash
# The prompt attention runs on the GPU runner (copy it over .github/gpu-job.sh on a branch to run it again).
# $1: the folder for the files to keep.  Writes $1/summary.md.
#
# Parts (PARTS): unit (qsa_prompt_attn_parity: synthetic pools against the decode kernel and FP64), parity (the
# model's teacher-forced logits, new against old, NVFP4 and Q4_0 KV), speed (prompt tok/s and the phases), all.
set -uo pipefail
OUT=$1
REPO_DIR=$(pwd)
mkdir -p "$OUT"
S=$OUT/summary.md
trap 'echo "===== summary.md ====="; cat "$S"' EXIT
say() { echo "$@" | tee -a "$S"; }
PARTS=${PARTS:-all}
want() { [[ ",$PARTS," == *",all,"* || ",$PARTS," == *",$1,"* ]]; }
export PATH=/usr/local/cuda/bin:$PATH
say "parts: $PARTS"
say "- GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader)"
df -h "$HOME" | tail -1 | sed 's/^/    /' | tee -a "$S"
MODELS=$HOME/mantissa-models
QUANT=${QWEN_QUANT:-qwen4-35b-gsq-iq3_xxs}
export REPO_DIR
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
say "- config KV: $("$MPY" -c 'import json,sys; a=json.load(open(sys.argv[1]))["args"]; print(a[a.index("--kv")+1] if "--kv" in a else "(none)")' "$MCFG")"

# 2. the kernel against the decode kernel and FP64, synthetic pools (int8, fp16, q4_0, nvfp4)
if want unit; then
  C=$MB/build/CMakeCache.txt
  get() { grep -m1 "^$1:" "$C" | cut -d= -f2-; }
  TB=$HOME/mantissa-tests
  t0=$(date +%s)
  cmake -G Ninja -S "$MB" -B "$TB" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_BUILD_TESTS=ON "-DCMAKE_CUDA_ARCHITECTURES=$(get CMAKE_CUDA_ARCHITECTURES)" \
      "-DCMAKE_CUDA_COMPILER=$(get CMAKE_CUDA_COMPILER)" "-DSTRATA_GGML_DIR=$(get STRATA_GGML_DIR)" \
      "-DCMAKE_MAKE_PROGRAM=$(get CMAKE_MAKE_PROGRAM)" > "$OUT/tests-cmake.log" 2>&1 &&
    cmake --build "$TB" --target qsa_prompt_attn_parity -j 8 > "$OUT/tests-build.log" 2>&1
  rc=$?
  say "- qsa_prompt_attn_parity build: exit $rc in $(( $(date +%s) - t0 )) s"
  if [ $rc = 0 ]; then
    "$TB/qsa_prompt_attn_parity" 32768 2048 5 > "$OUT/attn-unit.txt" 2>&1
    say "- qsa_prompt_attn_parity: exit $?"; sed 's/^/    /' "$OUT/attn-unit.txt" | tee -a "$S"
  else
    { tail -20 "$OUT/tests-cmake.log"; grep -iE "error" "$OUT/tests-build.log" | head -20; } | cut -c1-300 | sed 's/^/    /' | tee -a "$S"
  fi
fi
# 3. teacher-forced: the new kernel against the decode kernel, the model's logits
if want parity; then
  say ""; say "## Parity: 4-bit KV prompt attention, tensor cores vs the decode kernel (every 8th position of 4,500 tokens)"; say ""
  PARITY_KV=${PARITY_KV:-nvfp4} "$MPY" "$REPO_DIR/.github/attn_parity.py" "$MB" "$MCFG" "$OUT/parity" > "$OUT/parity.txt" 2>&1
  say "exit $?"; cat "$OUT/parity.txt" >> "$S"
fi
# 4. prompt speed, A B A B: this branch against MANTISSA_PROMPT_ATTN_Q4=0 (the decode kernel, as before)
if want speed; then
  for KVF in nvfp4 int8; do
    L=${LENGTHS:-2200,5500,16384}; V="MANTISSA_PROMPT_ATTN_FP4=0|MANTISSA_PROMPT_ATTN_Q4=0"
    [ $KVF = int8 ] && { L=16384; V=""; }
    say ""; say "## Prompt speed, --kv $KVF (chunk 4096; [MANTISSA_PROMPT_ATTN_FP4=0] = gather to FP16, [..._Q4=0] = as before)"; say ""
    "$MPY" "$REPO_DIR/.github/vs_strata.py" --mantissa-config "mantissa=$MCFG" --repo "$MB" --out "$OUT/vs-$KVF" \
        --mantissa-variants "$V" --mantissa-extra "--kv $KVF" --chunk 4096 --lengths "$L" --cycles 2 > "$OUT/vs-$KVF.txt" 2>&1
    say "exit $?"
    sed -n '/^| arm/,$p' "$OUT/vs-$KVF.txt" | grep -E "^\| (arm|---|mantissa|qsa attn|\(GPU total\)|phase)" >> "$S"
  done
fi
