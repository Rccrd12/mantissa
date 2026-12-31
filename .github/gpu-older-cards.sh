#!/bin/bash
# What a rented RTX 30 or RTX 40 decides, in one command: the choices Mantissa was only ever measured for on an RTX 50.
#
#     git clone --branch BRANCH https://github.com/Rccrd12/mantissa && cd mantissa && bash .github/gpu-older-cards.sh
#
# The machine: Linux with an NVIDIA GPU of 8 GB or more, 32 GB of RAM (48 is better), 150 GB free on an SSD, a desktop
# CPU if there is a choice.  As root in a container it installs what is missing, CUDA's compiler included.
#   LIST         the models, in this order: mistral qwen moe inkling (all by default; the most is decided by the first two),
#                and mistral-iq2, unsloth's UD-IQ2_XXS where mistral is another file
#   VRAM_CAP_GB  the card used as one of that much VRAM, its long prompt 16K.  By default a card over 10 GB is measured whole,
#                then as 8 GB
#   CORES        only that many of the CPU's cores, both threads of each: a rented server as a desktop
#   OFFLINE      1: only the models already here, nothing downloaded; or the names of the ones not to download
#   VARIANTS     other arms for LIST's one model, |-separated (tools/card_arms.py): "today|eight --cpu-threads 8"
#   WITH_REF     a branch or commit to merge first, here only: its defaults against the older way, then Tune for this PC twice
#   TUNE_REF     the same, Tune for this PC alone
#   ROUNDS       how many times the arms take turns (3, Qwen4's and Gemma 4's 5)
# About two hours, half of them downloads and builds; what is done is not done again when it is started a second time.
# $1: the folder for the results (default ~/mantissa-older).  summary.md there is what to send back: each table ends in
# what its row says.  What it decides:
#   mistral: NEMO_STEP=1 (a token as one CUDA graph, twice as fast on an RTX 5070 Laptop and a 3070) on by default here too?
#   qwen:    MANTISSA_LINK=1 (missed experts shared with the PCIe link) on by default there, as on a 3070, whatever the CPU?
#   all:     are the CPU threads the engines pick right for this CPU (Tune for this PC finds nothing better)?
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-$HOME/mantissa-older}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
S=$OUT/summary.md
: > "$S"
say() { echo "$@" | tee -a "$S"; }
MODELS=${MODELS_DIR:-$HOME/mantissa-models}
mkdir -p "$MODELS"

# 1. what the builds need
if [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  { apt-get update -qq && apt-get install -y -qq build-essential cmake git curl python3-venv python3-pip util-linux; } > "$OUT/apt.log" 2>&1 ||
    say "apt-get failed ($OUT/apt.log): the builds may miss something"
fi
export PATH=/usr/local/cuda/bin:$PATH
if ! command -v nvcc > /dev/null; then              # (NVIDIA's wheels, as .github/workflows/engine-build.yml)
  CV=$HOME/mantissa-cuda
  [ -x "$CV/bin/pip" ] || python3 -m venv "$CV"
  "$CV/bin/pip" install --quiet nvidia-cuda-nvcc==13.5.79 nvidia-cuda-crt==13.5.79 nvidia-nvvm==13.5.79 \
    nvidia-cuda-runtime==13.5.76 nvidia-cuda-cccl nvidia-cublas > "$OUT/cuda.log" 2>&1
  CU=$(ls -d "$CV"/lib/python3*/site-packages/nvidia/cu13 2> /dev/null | head -1)
  [ -n "$CU" ] || { say "CUDA's compiler could not be installed: $(tail -1 "$OUT/cuda.log")"; exit 1; }
  for l in cudart cublas cublasLt; do ln -sf "lib$l.so.13" "$CU/lib/lib$l.so"; done
  ln -sfn lib "$CU/lib64"
  export PATH=$CU/bin:$PATH LD_LIBRARY_PATH=$CU/lib:${LD_LIBRARY_PATH:-}
fi

# 2. this machine
q() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | head -1; }
GPU=$(q name) CC=$(q compute_cap | tr -d ' .') MIB=$(q memory.total)
[ -n "$GPU" ] || { say "no NVIDIA GPU here"; exit 1; }
say "# Mantissa on $GPU"
say ""
say "- commit $(git rev-parse --short HEAD), $(date -u +%Y-%m-%d), driver $(q driver_version), $(nvcc --version | grep -o 'release [0-9.]*')"
say "- $MIB MiB of VRAM, compute capability $CC, PCIe $(q pcie.link.gen.max) x$(q pcie.link.width.max)"
# (a rented machine is a container: nproc and free count the whole computer, its cgroup says what it may use)
CPUS=$(python3 -c 'import sys; sys.path.insert(0, "tools"); import cpu_limit; print(cpu_limit.cpus())')
RAM=$(awk '/^MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
CAP=$(cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2> /dev/null | head -1)
if [[ $CAP =~ ^[0-9]{1,15}$ ]] && [ $((CAP >> 30)) -lt "$RAM" ]; then RAM=$((CAP >> 30)); fi
JOBS=$((RAM / 3 < CPUS ? RAM / 3 : CPUS)); [ "$JOBS" -ge 2 ] || JOBS=2
say "- $(lscpu | sed -n 's/^Model name: *//p' | head -1), $CPUS CPUs of $(nproc --all) for this container, $RAM GiB of RAM, $(df -h --output=avail "$MODELS" | tail -1 | tr -d ' ') free"
[ "$CC" -lt 120 ] || say "- an RTX 50 or newer: these choices are on by default here, so this run decides nothing"
if nvcc -O2 -std=c++17 -arch=native tools/hw_bandwidth.cu -o "$OUT/hw_bandwidth" -lpthread > "$OUT/hw_bandwidth.log" 2>&1; then
  { echo '```'; "$OUT/hw_bandwidth" 2>&1; echo '```'; } | tee -a "$S"
fi

# 3. llama.cpp, the reference: the release the guides compare with, for this card, built while the first model downloads
LL=$HOME/llama-b13654
( [ -x "$LL/build/bin/llama-server" ] || { rm -rf "$LL"; git clone -q --depth 1 --branch b13654 https://github.com/ggml-org/llama.cpp "$LL" &&
  cmake -S "$LL" -B "$LL/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CC" -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF && cmake --build "$LL/build" --target llama-server -j "$JOBS"; } ) > "$OUT/llama-build.log" 2>&1 &
LPID=$!

# (both threads of the first CORES cores this container may use)
ON=()
if [ -n "${CORES:-}" ]; then
  SET=$(python3 - "$CORES" <<'EOF'
import os, sys
from pathlib import Path
of = {}
for c in sorted(os.sched_getaffinity(0)):
    d = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
    of.setdefault((int((d / "physical_package_id").read_text()), int((d / "core_id").read_text())), []).append(c)
print(",".join(str(c) for k in sorted(of)[:int(sys.argv[1])] for c in of[k]))
EOF
)
  ON=(taskset -c "$SET")
  say "- as a CPU of $CORES cores: processors $SET"
fi
REF=${WITH_REF:-${TUNE_REF:-}}
if [ -n "$REF" ]; then
  { git fetch -q --unshallow origin; git fetch -q origin "$REF" &&
    git -c user.name=gpu-run -c user.email=gpu-run@localhost merge -q --no-edit FETCH_HEAD; } > "$OUT/merge.log" 2>&1 ||
    { say "$REF does not merge: $(tail -1 "$OUT/merge.log")"; exit 1; }
  say "- with $REF ($(git rev-parse --short FETCH_HEAD))"
fi

BPID=
trap '[ -z "$BPID" ] || kill "$BPID" 2> /dev/null; kill "$LPID" 2> /dev/null; echo; echo "The results: $S"' EXIT
GSQ=$(python3 -c 'import sys; sys.path.insert(0, "tools"); import mantissa_quants as Q; print(Q.QWEN4_GSQ)')

tune() {   # the config, its log
  local t0=$(date +%s)
  "${ON[@]}" timeout 1500 .venv/bin/python tools/calibrate.py "$1" > "$2" 2>&1
  say "Tune for this PC (exit $?, $(( $(date +%s) - t0 )) s):"
  { echo '```'; grep -E '^    |"settings"|"--' "$2" | cut -c1-160 | tail -24; echo '```'; } | tee -a "$S"
}

tune_twice() {   # the config, the folder of config.json, which both start from
  local t
  for t in 1 2; do cp "$2/config.json" "$1"; tune "$1" "$2/tune-$t.log"; done
}

one() {   # the model, the pass's name, its long prompt's tokens
  local m=$1 pass=$2 long=$3 flag arms cf t0 dir=$OUT/$2/$1 rounds=${ROUNDS:-3} fetch=--download-model
  if [ "${OFFLINE:-}" = 1 ] || [[ " ${OFFLINE:-} " == *" $m "* ]]; then fetch=; fi
  mkdir -p "$dir"
  case $m in
    mistral|mistral-iq2)
             flag=(--model mistral-5-nano)
             [ "$m" = mistral ] || flag=(--model mistral-5-nano-iq2_xxs)
             arms=(--arm "launches NEMO_STEP=0" --arm "graphs NEMO_STEP=1") ;;
    qwen)    flag=(--qwen-quant "$GSQ")
             arms=(--arm "cpu-alone draft=mtp MANTISSA_LINK=0" --arm "link draft=mtp MANTISSA_LINK=1"
                   --arm "dflash2 draft=dflash2 MANTISSA_LINK=0" --arm "dflash2-link draft=dflash2 MANTISSA_LINK=1")
             # (and with the threads of a CPU of six cores: a rented machine's is rarely a desktop's)
             [ -n "${CORES:-}" ] || arms+=(--arm "six-cores draft=mtp MANTISSA_LINK=0 --pool-workers 5"
                                           --arm "six-cores-link draft=mtp MANTISSA_LINK=1 --pool-workers 5")
             rounds=${ROUNDS:-5} ;;           # (the drafts make a round 10% faster or slower than the next)
    moe)     flag=(--gemma4-quant UD-Q4_K_XL)
             arms=(--arm "today" --arm "gpu-only --cpu-threads 0")
             rounds=${ROUNDS:-5} ;;
    inkling) flag=(--inkling-quant UD-Q4_K_XL)
             arms=(--arm "today") ;;
    *) say "$m: not one of mistral qwen moe inkling"; return ;;
  esac
  if [ -n "${WITH_REF:-}" ]; then
    rounds=${ROUNDS:-3}
    case $m in
      mistral*) arms=(--arm "launches NEMO_STEP=0" --arm "default") ;;
      qwen)     arms=(--arm "cpu-alone draft=mtp MANTISSA_LINK=0" --arm "default draft=mtp") ;;
    esac
  fi
  if [ -n "${VARIANTS:-}" ]; then
    local v; arms=(); while read -r v; do arms+=(--arm "$v"); done < <(tr '|' '\n' <<< "$VARIANTS")
  fi
  say ""
  say "## $m, $pass"
  say ""
  t0=$(date +%s)
  touch "$dir/.start"
  ./mantissa.sh --setup --yes --plain $fetch --no-start --no-vision --no-tune-pc --drafting on --models-dir "$MODELS" \
    "${flag[@]}" > "$dir/setup.log" 2>&1
  local rc=$?
  cf=$(find . -maxdepth 1 -name 'mantissa-*.json' -newer "$dir/.start" -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2)
  if [ $rc -ne 0 ] || [ -z "$cf" ]; then
    say "The setup failed (exit $rc):"
    { echo '```'; grep -v '^\s*$' "$dir/setup.log" | tail -8; echo '```'; } | tee -a "$S"
    return
  fi
  say "Set up in $(( $(date +%s) - t0 )) s."
  if [ -n "$LPID" ]; then wait "$LPID"; LPID=; fi      # (never a build beside a measure)
  cp "$cf" "$dir/config.json"
  if [ -n "${TUNE_REF:-}" ]; then tune_twice "$cf" "$dir"; return; fi
  local ref=()
  [ -x "$LL/build/bin/llama-server" ] && ref=(--llama "$LL/build/bin/llama-server")
  "${ON[@]}" .venv/bin/python tools/card_arms.py "$cf" --out "$dir" --rounds "$rounds" --long "$long" "${ref[@]}" "${arms[@]}" 2>&1 | tee "$dir/arms.log"
  if [ -f "$dir/summary.md" ]; then cat "$dir/summary.md" >> "$S"; else say "The arms did not run:"; tail -5 "$dir/arms.log" >> "$S"; fi
  if [ -n "${VARIANTS:-}" ] && [ -n "${WITH_REF:-}" ]; then return; fi      # (WITH_REF's Tune is its own run)
  if [ -n "${WITH_REF:-}" ]; then tune_twice "$cf" "$dir"; else tune "$cf" "$dir/tune.log"; fi
}

run_pass() {   # the pass's name, its VRAM in GB ("": the whole card)
  local long=4000
  if [ -n "$2" ]; then
    nvcc -O2 -arch=native .github/vram-ballast.cu -o "$OUT/ballast" > "$OUT/ballast.log" 2>&1 || { say "the ballast did not build"; return; }
    "$OUT/ballast" "$2" > "$OUT/ballast.txt" 2>&1 &
    BPID=$!
    sleep 5
    say ""
    say "As a card of $2 GB: $(cat "$OUT/ballast.txt")"
    export MANTISSA_TEST_VRAM_GB=$2
    long=16000
  fi
  for m in ${LIST:-mistral qwen moe inkling}; do one "$m" "$1" "$long"; done
  if [ -n "$BPID" ]; then kill "$BPID"; wait "$BPID" 2> /dev/null; BPID=; unset MANTISSA_TEST_VRAM_GB; fi
}

if [ -n "${VRAM_CAP_GB:-}" ]; then
  run_pass "${VRAM_CAP_GB}gb" "$VRAM_CAP_GB"
else
  run_pass whole ""
  [ "$MIB" -le 10500 ] || run_pass 8gb 8
fi
