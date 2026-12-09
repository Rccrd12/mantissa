#!/bin/bash
# gpu-job.sh's pctune part (run from it, in the repository's checkout, with OUT, S, PY, PARTS, LIST, VRAM_CAP_GB): no
# Gemma 4 reference before it, so a fresh card starts at once.
set -uo pipefail
say() { echo "$@" | tee -a "$S"; }
export PATH=/usr/local/cuda/bin:$PATH
LPID=
# pctune (only when named): would another PC get what its hardware allows, and does the tuning for this PC
# (tools/calibrate.py) help?  LIST = family:quant entries as e2e's (qwen:GSQ-RCO-IQ3_XXS gemma4:UD-Q4_K_XL
# inkling:UD-Q4_K_XL); VRAM_CAP_GB (default 8): the card set up and run as one of that much VRAM - the setup told so
# (MANTISSA_TEST_VRAM_GB), the rest held by a ballast - so a 16 GB RTX 4060 Ti stands in for an 8 GB RTX 4060.
# Each: the setup (no tuning), the bench with the defaults, calibrate.py, the bench with what it kept; first, what
# the hardware allows (tools/hw_bandwidth.cu: the GPU's memory, PCIe, the RAM).
say ""
say "## the tuning for this PC, on this card as a ${VRAM_CAP_GB:-8} GB one"
say ""
say '```'
CAP=${VRAM_CAP_GB:-8}
case $CAP in *[!0-9]*) say "VRAM_CAP_GB: a whole number of GB"; CAP=8 ;; esac
EA=$HOME/mantissa-pctune
EM=$HOME/mantissa-models
mkdir -p "$EM"
[ -d "$EA/.git" ] || git clone -q "$(git -C "$REPO_DIR" remote get-url origin)" "$EA"
git -C "$EA" fetch -q origin "${GITHUB_REF_NAME:-main}" && git -C "$EA" checkout -q --force FETCH_HEAD
say "checkout: $(git -C "$EA" rev-parse --short HEAD); $(nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader)"
lscpu | grep -E 'Model name|^CPU\(s\)' | sed 's/  */ /g' >> "$S"
free -g | head -2 >> "$S"
if nvcc -O2 -std=c++17 -arch=native tools/hw_bandwidth.cu -o "$HOME/hw_bandwidth" -lpthread > "$OUT/hwbw-build.log" 2>&1; then
  "$HOME/hw_bandwidth" 2>&1 | tee "$OUT/hwbw.txt" >> "$S"
else
  say "hw_bandwidth: build FAILED"; tail -5 "$OUT/hwbw-build.log" >> "$S"
fi
# llama.cpp at setup's pinned commit (the one mantissa-vision is built from: it knows Qwen4 and Gemma 4), llama-bench
# for this card, built in the background during the first setup (never during a bench: it would take the CPU)
LCP=$(grep -m1 '^LLAMA_CPP_COMMIT' setup.py | cut -d'"' -f2)
LD=$HOME/llama-pctune
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
( { [ -d "$LD/.git" ] || git clone -q https://github.com/ggml-org/llama.cpp "$LD"; } &&
  git -C "$LD" fetch -q origin "$LCP" && git -C "$LD" checkout -q --force FETCH_HEAD &&
  { [ -x "$LD/build/bin/llama-bench" ] && [ "$(cat "$LD/build/.built" 2>/dev/null)" = "$LCP-$CC" ] ||
    { cmake -S "$LD" -B "$LD/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CC" \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF && cmake --build "$LD/build" --target llama-bench -j "$(nproc)" &&
      echo "$LCP-$CC" > "$LD/build/.built"; }; } ) > "$OUT/pt-llama-build.log" 2>&1 &
LPID=$!
# the ballast: all but CAP GB of the card held for the whole part
cat > "$HOME/ballast.cu" <<'CU'
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(int argc, char** argv) {
  size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
  const double keep = atof(argv[1]) * 1073741824.0;
  if (t <= keep) { printf("ballast: the card has %.1f GiB, nothing held\n", t / 1073741824.0); fflush(stdout); pause(); }
  size_t want = (size_t) (t - keep); void* p = nullptr;
  while (want > ((size_t) 64 << 20) && cudaMalloc(&p, want) != cudaSuccess) want -= (size_t) 64 << 20;
  printf("ballast: %.2f GiB held of %.1f GiB\n", want / 1073741824.0, t / 1073741824.0); fflush(stdout);
  pause();
}
CU
BPID=
if nvcc -O2 -arch=native "$HOME/ballast.cu" -o "$HOME/ballast" > "$OUT/ballast-build.log" 2>&1; then
  "$HOME/ballast" "$CAP" > "$OUT/ballast.txt" 2>&1 &
  BPID=$!
  sleep 5; cat "$OUT/ballast.txt" >> "$S"
else
  say "ballast: build FAILED - the whole card is used"
fi
export MANTISSA_TEST_VRAM_GB=$CAP
for e in ${LIST:-}; do
  fam=${e%%:*}; q=${e#*:}
  case $q in *[!A-Za-z0-9_.-]*) say "$e: not a quant name"; continue ;; esac
  case $fam in
    qwen) flag=(--qwen-quant "$q") ;;
    gemma4|gemma) flag=(--gemma4-quant "$q") ;;
    inkling|ik2) flag=(--inkling-quant "$q") ;;
    *) say "$e: family qwen, gemma4 or inkling"; continue ;;
  esac
  say ""
  say "=== $e   ($(df -h "$HOME" | tail -1 | awk '{print $4}') free)"
  before=$(ls "$EM")
  t0=$(date +%s)
  ( cd "$EA" && timeout 7200 ./mantissa.sh --setup --yes --plain --download-model --no-start --no-vision --no-tune-pc \
      "${flag[@]}" --models-dir "$EM" ) > "$OUT/pt-setup-$fam-$q.txt" 2>&1
  say "setup: exit $? in $(( $(date +%s) - t0 )) s"
  CF=$(find "$EA" -maxdepth 1 -name 'mantissa-*.json' -newermt "@$t0" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2)
  if [ -z "$CF" ]; then
    grep -v '^\s*$' "$OUT/pt-setup-$fam-$q.txt" | tail -8 | cut -c1-220 >> "$S"
  else
    EPY=$EA/.venv/bin/python; [ -x "$EPY" ] || EPY=$PY
  if [ -n "$LPID" ]; then
    wait "$LPID"; say "llama.cpp $LCP for sm_$CC: exit $?"; LPID=
  fi
    for k in 1 2; do
      ( cd "$EA" && timeout 1800 ./mantissa.sh --bench --config "$CF" ) > "$OUT/pt-bench-default-$k-$fam-$q.txt" 2>&1
      say "bench, defaults ($k): exit $?"
      grep -E 'decode|prefill' "$OUT/pt-bench-default-$k-$fam-$q.txt" | cut -c1-160 >> "$S"
    done
    t1=$(date +%s)
    ( cd "$EA" && timeout 1200 "$EPY" tools/calibrate.py "$CF" ) > "$OUT/pt-calibrate-$fam-$q.txt" 2>&1
    say "calibrate.py: exit $? in $(( $(date +%s) - t1 )) s"
    grep -E '^    |Measuring|out of time' "$OUT/pt-calibrate-$fam-$q.txt" | cut -c1-160 >> "$S"
    TF=${CF%.json}.tuned.json
    if CF="$CF" TF="$TF" OUTF="$OUT/pt-calibrate-$fam-$q.txt" "$EPY" - > "$OUT/pt-apply-$fam-$q.txt" 2>&1 <<'PYA'
import json, os, sys
sys.path.insert(0, "tools")
import calibrate as CAL
text = open(os.environ["OUTF"], encoding="utf-8").read()
res = json.loads(text[text.index("{\n"):])
cfg = json.load(open(os.environ["CF"], encoding="utf-8-sig"))
cfg["args"] = CAL.apply(cfg["args"], res["settings"], res.get("family", "qwen"))
json.dump(cfg, open(os.environ["TF"], "w", encoding="utf-8"), indent=1)
print("kept:", res["settings"] or "nothing (the defaults)", "| report:", json.dumps(res["report"]))
PYA
    then
      cut -c1-600 "$OUT/pt-apply-$fam-$q.txt" >> "$S"
      if grep -q 'kept: nothing' "$OUT/pt-apply-$fam-$q.txt"; then
        say "tuned = the defaults: no bench again"
      else
        for k in 1 2; do
          ( cd "$EA" && timeout 1800 ./mantissa.sh --bench --config "$TF" ) > "$OUT/pt-bench-tuned-$k-$fam-$q.txt" 2>&1
          say "bench, tuned ($k): exit $?"
          grep -E 'decode|prefill' "$OUT/pt-bench-tuned-$k-$fam-$q.txt" | cut -c1-160 >> "$S"
        done
      fi
    else
      say "calibrate.py's result could not be read"; tail -5 "$OUT/pt-apply-$fam-$q.txt" >> "$S"
      tail -12 "$OUT/pt-calibrate-$fam-$q.txt" | cut -c1-220 >> "$S"
    fi
    rm -f "$TF"
  fi
  # llama.cpp on the same file and the same 8 GB: its experts of N layers on the CPU (all, then fewer while they fit)
  GG=$(for d in $(ls "$EM"); do grep -qxF "$d" <<< "$before" || find "$EM/$d" -name '*.gguf' ! -iname '*mmproj*' \
         ! -iname '*mtp*' ! -iname '*ngram*' ! -name '*-0000[2-9]-of-*' -size +2G -printf '%s %p\n'; done |
       sort -nr | head -1 | cut -d' ' -f2-)
  if [ -n "$CF" ] && [ -n "$GG" ] && [ -x "$LD/build/bin/llama-bench" ]; then
    say "llama.cpp, $(basename "$GG"): pp512 = prompt reading, tg128 = decode, tok/s"
    for n in 99 32 26 20 14; do
      timeout 600 "$LD/build/bin/llama-bench" -m "$GG" -ngl 99 -ncmoe $n -fa 1 -p 512 -n 128 -r 2 -t "$(nproc)" -o md \
        > "$OUT/pt-llama-$fam-$q-$n.md" 2> "$OUT/pt-llama-$fam-$q-$n.err"
      rc=$?
      grep -E 'pp512|tg128' "$OUT/pt-llama-$fam-$q-$n.md" | sed "s/^/ncmoe $n /" | cut -c1-200 >> "$S"
      [ $rc -eq 0 ] || { say "ncmoe $n: exit $rc ($(tail -1 "$OUT/pt-llama-$fam-$q-$n.err" | cut -c1-120))"; break; }
    done
  elif [ -n "$CF" ]; then
    say "llama.cpp: not run (llama-bench $([ -x "$LD/build/bin/llama-bench" ] && echo built || echo 'not built'), file '${GG:-}')"
    tail -5 "$OUT/pt-llama-build.log" >> "$S"
  fi
  for d in $(ls "$EM"); do
    grep -qxF "$d" <<< "$before" || { rm -rf "${EM:?}/$d"; say "deleted $d"; }
  done
done
unset MANTISSA_TEST_VRAM_GB
[ -n "$BPID" ] && kill "$BPID" 2>/dev/null
df -h "$HOME" | tail -1 >> "$S"
say '```'
