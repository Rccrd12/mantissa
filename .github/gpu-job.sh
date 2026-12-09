#!/bin/bash
# The job .github/workflows/gpu-run.yml runs on the GPU runner: whatever the work in progress needs measured on a real
# card.  It changes with that work; the run's summary and its files (the artifact) are what it reports.
# $1: the folder for the files to keep.  Writes $1/summary.md.
set -uo pipefail
OUT=$1
REPO_DIR=$(pwd)
G=$HOME/gemma4
mkdir -p "$G" "$OUT"
S=$OUT/summary.md
# the whole summary into the log too, at the end (the log is what can be read back without the artifact)
trap 'echo "===== summary.md ====="; cat "$S"' EXIT
say() { echo "$@" | tee -a "$S"; }
PY=$HOME/mantissa-ab/head/.venv/bin/python
[ -x "$PY" ] || PY=python3
# PARTS (workflow_dispatch's input): the comma-separated parts to run - all (the default), or some of
# kernels tok tiny real gen profile lane serve long ref3 speed
PARTS=${PARTS:-all}
want() { [[ ",$PARTS," == *",all,"* || ",$PARTS," == *",$1,"* ]]; }
say "parts: $PARTS"

say "## Kernels"
say ""
export PATH=/usr/local/cuda/bin:$PATH
# Q4_1 / Q5_1 matvec (Gemma 4's experts' down projections), against a CPU sum over the GPU's own Q8_1 activations
if want kernels && nvcc -O3 -std=c++17 --use_fast_math -arch=sm_120 -Iinclude -Ithird_party/ggml tests/q41_q51_mmvq_test.cu \
     src/kernels/cuda/native_mmvq.cu src/kernels/cuda/iq_kernels.cu src/kernels/cuda/pdl.cu \
     -o "$OUT/q41_q51_mmvq_test" > "$OUT/q41_q51-build.log" 2>&1; then
  "$OUT/q41_q51_mmvq_test" > "$OUT/q41_q51.txt" 2>&1
  say "- Q4_1/Q5_1 matvec: exit $? ($(tail -1 "$OUT/q41_q51.txt"))"
  grep -E '^FAIL' "$OUT/q41_q51.txt" | head -5 | sed 's/^/    /' | tee -a "$S"
elif want kernels; then
  say "- Q4_1/Q5_1 matvec: build FAILED"; tail -20 "$OUT/q41_q51-build.log" | sed 's/^/    /' | tee -a "$S"
fi
rm -f "$OUT/q41_q51_mmvq_test"
# Q2_K / IQ1_S / MXFP4 matvec (unsloth's UD-Q2_K_XL, UD-IQ1_S and MXFP4_MOE experts), against a CPU dequant and sum
if want kernels && nvcc -O3 -std=c++17 --use_fast_math -arch=sm_120 -Iinclude -Ithird_party/ggml tests/q2k_iq1s_mxfp4_mmvq_test.cu \
     src/kernels/cuda/native_mmvq.cu src/kernels/cuda/iq_kernels.cu src/kernels/cuda/pdl.cu \
     -o "$OUT/q2k_mmvq_test" > "$OUT/q2k-build.log" 2>&1; then
  "$OUT/q2k_mmvq_test" > "$OUT/q2k.txt" 2>&1
  say "- Q2_K/IQ1_S/MXFP4 matvec: exit $? ($(tail -1 "$OUT/q2k.txt"))"
  grep -E '^FAIL' "$OUT/q2k.txt" | head -8 | sed 's/^/    /' | tee -a "$S"
  grep -E 'ncols 8|dequant' "$OUT/q2k.txt" | head -20 | sed 's/^/    /' >> "$S"
elif want kernels; then
  say "- Q2_K/IQ1_S/MXFP4 matvec: build FAILED"; tail -20 "$OUT/q2k-build.log" | sed 's/^/    /' | tee -a "$S"
fi
rm -f "$OUT/q2k_mmvq_test"
# the grouped experts' dots and the dequantizers for the plain formats (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0), against native_mmvq's
if want kernels && nvcc -O3 -std=c++17 --use_fast_math -arch=sm_120 -Iinclude -Ithird_party/ggml tests/plain_fmt_dot_test.cu \
     src/kernels/cuda/native_mmvq.cu src/kernels/cuda/iq_kernels.cu src/kernels/cuda/pdl.cu \
     -o "$HOME/plain_fmt_test" > "$OUT/plain-build.log" 2>&1; then
  "$HOME/plain_fmt_test" > "$OUT/plain.txt" 2>&1
  say "- plain formats (grouped dots, dequant): exit $? ($(tail -1 "$OUT/plain.txt"))"
  grep -E '^FAIL' "$OUT/plain.txt" | head -8 | sed 's/^/    /' | tee -a "$S"
  grep -E "largest|dequant|BF16" "$OUT/plain.txt" | sed 's/^/    /' >> "$S"
elif want kernels; then
  say "- plain formats: build FAILED"; tail -20 "$OUT/plain-build.log" | sed 's/^/    /' | tee -a "$S"
fi
rm -f "$HOME/plain_fmt_test"
# the attention building blocks (GQA, MLA; src/blocks) against their CPU reference on small synthetic layers
if { want kernels || want blocks; } && nvcc -O3 -std=c++17 --use_fast_math -arch=sm_120 -Iinclude -Ithird_party/ggml \
     tests/blocks/attn_blocks_test.cu src/blocks/attn_blocks.cu src/kernels/cuda/native_mmvq.cu \
     src/kernels/cuda/iq_kernels.cu src/kernels/cuda/pdl.cu -o "$HOME/attn_blocks_test" > "$OUT/blocks-build.log" 2>&1; then
  "$HOME/attn_blocks_test" > "$OUT/blocks.txt" 2>&1
  say "- attention blocks GQA/MLA vs CPU: exit $? ($(tail -1 "$OUT/blocks.txt"))"
  grep -E 'FAILED' "$OUT/blocks.txt" | head -12 | sed 's/^/    /' | tee -a "$S"
  grep -E "pass 9|pass 5|^GQA|^MLA" "$OUT/blocks.txt" | sed 's/^/    /' >> "$S"
elif want kernels || want blocks; then
  say "- attention blocks: build FAILED"; tail -20 "$OUT/blocks-build.log" | sed 's/^/    /' | tee -a "$S"
fi
rm -f "$HOME/attn_blocks_test"
# ModelSpec (host only): the synthetic headers' test, then each real model on the runner described
if want kernels || want spec; then
  if g++ -O2 -std=c++17 -Iinclude tests/core/model_spec_test.cpp src/core/model_spec.cpp -o "$HOME/model_spec_test" > "$OUT/spec-build.log" 2>&1 &&
     g++ -O2 -std=c++17 -Iinclude src/core/model_spec_main.cpp src/core/model_spec.cpp -o "$HOME/mantissa-spec" >> "$OUT/spec-build.log" 2>&1; then
    say "- ModelSpec: $("$HOME/model_spec_test" | tail -1)"
    "$HOME/model_spec_test" | grep FAIL | sed 's/^/    /' | tee -a "$S"
    if want spec; then
      say '```'
      for f in $(find "$HOME/gemma4" "$HOME/mantissa-models" -maxdepth 3 -name '*.gguf' ! -name '*-0000[2-9]-of-*' -size +100M 2>/dev/null | sort); do
        say "== $f"
        timeout 60 "$HOME/mantissa-spec" "$f" 2>&1 | head -14 | tee -a "$S" > /dev/null
      done
      say '```'
    fi
  else
    say "- ModelSpec: build FAILED"; tail -10 "$OUT/spec-build.log" | sed 's/^/    /' | tee -a "$S"
  fi
fi
# ik2 (Inkling): every type unsloth's quants hold, decoded on the host and the GPU, against ggml's dequantizers
if want kernels && nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude -Ithird_party/ggml -Isrc/ik2 -Isrc tests/ik2_decode_types_test.cu \
     src/ik2/ik2_kernels.cu src/kernels/cuda/iq_kernels.cu src/kernels/cuda/pdl.cu \
     -o "$HOME/ik2_decode_test" > "$OUT/ik2dt-build.log" 2>&1; then
  "$HOME/ik2_decode_test" > "$OUT/ik2dt.txt" 2>&1
  say "- ik2 decoders: exit $? ($(tail -1 "$OUT/ik2dt.txt"))"
  grep -E '^FAIL' "$OUT/ik2dt.txt" | head -8 | sed 's/^/    /' | tee -a "$S"
elif want kernels; then
  say "- ik2 decoders: build FAILED"; tail -20 "$OUT/ik2dt-build.log" | sed 's/^/    /' | tee -a "$S"
fi
rm -f "$HOME/ik2_decode_test"
# mantissa-gemma4: its own sources at -O3, the kernels' with --use_fast_math as the CMake build has them
B=$HOME/gemma4-build; mkdir -p "$B"
NF="-O3 -std=c++17 -arch=sm_120 -Iinclude -Ithird_party/ggml"
ENG=$B/mantissa-gemma4
if nvcc $NF --use_fast_math -c src/kernels/cuda/native_mmvq.cu -o "$B/mmvq.o" > "$OUT/engine-build.log" 2>&1 &&
   nvcc $NF -c src/kernels/cuda/iq_kernels.cu -o "$B/iq.o" >> "$OUT/engine-build.log" 2>&1 &&
   nvcc $NF -c src/kernels/cuda/pdl.cu -o "$B/pdl.o" >> "$OUT/engine-build.log" 2>&1 &&
   g++ -O3 -std=c++17 -mavx2 -mfma -mf16c -ffp-contract=off -DSTRATA_LANE_ROW4_KERNELS=1 -Iinclude -Ithird_party/ggml -c src/kernels/cpu/lane_row4_avx2.cpp -o "$B/row4.o" >> "$OUT/engine-build.log" 2>&1 &&
   g++ -O3 -std=c++17 -mavx2 -mfma -mf16c -DG4_ROW4=1 -Iinclude -c src/gemma4/gemma4_cpu.cpp -o "$B/g4cpu.o" >> "$OUT/engine-build.log" 2>&1 &&
   g++ -O3 -std=c++17 -Iinclude -c src/core/model_spec.cpp -o "$B/spec.o" >> "$OUT/engine-build.log" 2>&1 &&
   nvcc $NF --use_fast_math -c src/blocks/attn_blocks.cu -o "$B/blocks.o" >> "$OUT/engine-build.log" 2>&1 &&
   nvcc $NF src/gemma4/gemma4_main.cu "$B/g4cpu.o" "$B/row4.o" "$B/spec.o" "$B/blocks.o" "$B/mmvq.o" "$B/iq.o" "$B/pdl.o" -o "$ENG" -lpthread >> "$OUT/engine-build.log" 2>&1; then
  say "- mantissa-gemma4 built"
  want kernels && g++ -O3 -std=c++17 -mavx2 -mfma -mf16c -ffp-contract=off -DG4_ROW4=1 -DSTRATA_LANE_ROW4_KERNELS=1 -Iinclude -Ithird_party/ggml tests/gemma4_cpu_test.cpp src/gemma4/gemma4_cpu.cpp src/kernels/cpu/lane_row4_avx2.cpp -o "$B/g4cputest" -lpthread &&
    { "$B/g4cputest" > "$OUT/g4cpu.txt" 2>&1; say "- the CPU lane's kernels: $(tail -1 "$OUT/g4cpu.txt")"; grep -v '^ok' "$OUT/g4cpu.txt" | head -6 | sed 's/^/    /' | tee -a "$S"; }
  say "- CPU: $(nproc) threads, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
else
  say "- mantissa-gemma4 build FAILED"; tail -20 "$OUT/engine-build.log" | sed 's/^/    /' | tee -a "$S"; ENG=
fi
free -g | head -2 | sed 's/^/    /' | tee -a "$S"
say ""

say "## Gemma 4 26B-A4B: the reference"
say ""
# 1. the model, from Hugging Face (downloaded once)
HF=unsloth/gemma-4-26B-A4B-it-GGUF
F=gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
curl -s "https://huggingface.co/api/models/$HF" | "$PY" -c 'import json,sys; print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"]))' > "$OUT/hf-files.txt"
if [ ! -f "$G/$F.ok" ]; then
  t0=$(date +%s)
  curl -sS -L --fail -C - -o "$G/$F" "https://huggingface.co/$HF/resolve/main/$F" && touch "$G/$F.ok"
  say "- downloaded $F ($(du -h "$G/$F" | cut -f1)) in $(( $(date +%s) - t0 )) s"
fi
MTP=$(grep -i '^mtp.*\.gguf$' "$OUT/hf-files.txt" | grep -i q8_0 | head -1)
if [ -n "$MTP" ] && [ ! -f "$G/$(basename "$MTP").ok" ]; then
  curl -sS -L --fail -C - -o "$G/$(basename "$MTP")" "https://huggingface.co/$HF/resolve/main/$MTP" && touch "$G/$(basename "$MTP").ok"
  say "- downloaded the MTP drafter $MTP"
fi
"$PY" tools/gguf_inspect.py "$G/$F" > "$OUT/inspect.txt" 2>&1
say "- $F: $(stat -c %s "$G/$F") bytes"

# 2. llama.cpp at a pinned commit, with CUDA for the card
LC=0a59041a37667478c8dd35f5b37ed264455372ef
if [ ! -x "$G/llama.cpp/build/bin/llama-bench" ] || [ "$(git -C "$G/llama.cpp" rev-parse HEAD 2>/dev/null)" != "$LC" ]; then
  [ -d "$G/llama.cpp/.git" ] || git clone -q https://github.com/ggml-org/llama.cpp "$G/llama.cpp"
  git -C "$G/llama.cpp" fetch -q origin "$LC" && git -C "$G/llama.cpp" checkout -q "$LC"
  export PATH=/usr/local/cuda/bin:$PATH
  t0=$(date +%s)
  cmake -S "$G/llama.cpp" -B "$G/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > "$OUT/llama-cmake.log" 2>&1
  cmake --build "$G/llama.cpp/build" --target llama llama-bench -j "$(nproc)" > "$OUT/llama-build.log" 2>&1 || { say "- llama.cpp build FAILED (llama-build.log)"; exit 1; }
  say "- built llama.cpp $LC with CUDA in $(( $(date +%s) - t0 )) s"
fi
LB=$G/llama.cpp/build/bin
for t in llama_logits llama_tokenize; do
  g++ -O2 -std=c++17 tools/gemma4/$t.cpp -I"$G/llama.cpp/include" -I"$G/llama.cpp/ggml/include" -L"$LB" -lllama \
      -Wl,-rpath,"$LB" -o "$G/$t" || { say "- $t build FAILED"; exit 1; }
done

# 3. the prompt, in the model's own chat format (its template, rendered by jinja2)
"$PY" - "$G/$F" "$OUT/prompt.txt" <<'PYEOF'
import sys
sys.path.insert(0, "tools")
from gguf_reader import GGUFFile
import jinja2
g = GGUFFile(sys.argv[1])
tmpl = g.metadata["tokenizer.chat_template"]
msgs = [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, and explain it briefly."}]
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
env.globals["strftime_now"] = lambda f: "2026-12-08"
text = env.from_string(tmpl).render(messages=msgs, add_generation_prompt=True, bos_token="<bos>", enable_thinking=False)
open(sys.argv[2], "w").write(text)
open(sys.argv[2] + ".template", "w").write(tmpl)
PYEOF
[ -s "$OUT/prompt.txt" ] || { say "- the chat template did not render"; exit 1; }
say "- prompt: \`$(head -c 300 "$OUT/prompt.txt" | tr '\n' '|')\`"
# the tokenizer, as the GGUF describes it (what the server needs to encode a prompt)
"$PY" - "$G/$F" >> "$S" 2>&1 <<'PYEOF'
import sys
sys.path.insert(0, "tools")
from gguf_reader import GGUFFile
m = GGUFFile(sys.argv[1]).metadata
keys = sorted(k for k in m if k.startswith("tokenizer.") and k not in ("tokenizer.chat_template",))
for k in keys:
    v = m[k]
    if isinstance(v, (list, tuple)):
        print(f"- {k}: {len(v)} items, first {[x for x in v[:8]]}")
    else:
        print(f"- {k}: {v!r}"[:200])
PYEOF

# the server's tokenizer (tools/strata_tokenizer.py, scheme gemma4) against llama.cpp's over a corpus and the prompt
if want tok; then
  "$PY" -m pip -q install regex > /dev/null 2>&1
  "$PY" tools/gemma4/tok_check.py corpus "$OUT/tok-corpus.bin" "$OUT/prompt.txt" > /dev/null
  "$G/llama_tokenize" "$G/$F" "$OUT/tok-corpus.bin" "$OUT/tok-llama.txt" > "$OUT/tok-llama.log" 2>&1 || say "- llama_tokenize FAILED"
  "$PY" tools/gemma4/tok_check.py check "$G/$F" "$OUT/tok-corpus.bin" "$OUT/tok-llama.txt" > "$OUT/tok-check.txt" 2>&1
  say "- tokenizer check: exit $?"
  tail -25 "$OUT/tok-check.txt" | sed 's/^/    /' | tee -a "$S"
fi

# 4. llama.cpp's CPU logits: the reference (once)
t0=$(date +%s)
# (written under another name and moved when whole: a run cancelled halfway leaves no partial reference behind)
[ -s "$G/ref-cpu.logits" ] || { "$G/llama_logits" -m "$G/$F" -f "$OUT/prompt.txt" -n 32 -o "$G/ref-tmp" -ngl 0 -t "$(nproc)" > "$OUT/ref-cpu.log" 2>&1 &&
  for x in tokens txt logits; do mv "$G/ref-tmp.$x" "$G/ref-cpu.$x"; done; } || say "- CPU reference FAILED"
cp "$G/ref-cpu.tokens" "$G/ref-cpu.txt" "$OUT/" 2>/dev/null
say "- CPU reference in $(( $(date +%s) - t0 )) s: $(tail -1 "$G/ref-cpu.txt" 2>/dev/null)"

# 5. llama.cpp's speed on this card: the experts on the CPU (all, then the first 20 layers'), the rest on the GPU (once)
grep -q 't/s' "$G/llama-bench.md" 2>/dev/null || rm -f "$G/llama-bench.md"
[ -s "$G/llama-bench.md" ] && cp "$G/llama-bench.md" "$OUT/llama-bench.md"
[ -s "$G/llama-bench.md" ] || for n in 30 20 16; do
  "$LB/llama-bench" -m "$G/$F" -ngl 99 -ncmoe $n -p 512 -n 128 -r 2 -t "$(nproc)" -o md >> "$OUT/llama-bench.md" 2>> "$OUT/llama-bench.err" || echo "ncmoe $n failed" >> "$OUT/llama-bench.md"
done
grep -q 't/s' "$OUT/llama-bench.md" 2>/dev/null && cp "$OUT/llama-bench.md" "$G/llama-bench.md"   # (kept only when it ran)
[ -s "$OUT/llama-bench.err" ] && tail -5 "$OUT/llama-bench.err" | sed 's/^/    /' >> "$S"
say ""
say "### llama.cpp on this card (experts of the first N layers on the CPU)"
say ""
cat "$OUT/llama-bench.md" >> "$S"
say ""
say "### What the model is made of"
say ""
say '```'
head -80 "$OUT/inspect.txt" >> "$S"
say '```'
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv >> "$S"

export PYTHONPATH=$G/llama.cpp/gguf-py
export LLAMA_LOGITS=$G/llama_logits

# 6. mantissa-gemma4: the tiny model against ref/gemma4.py (every layer), the real one against llama.cpp's logits
if [ -n "$ENG" ]; then
  say ""
  say "### mantissa-gemma4"
  say ""
  say '```'
  T=$OUT/tiny; mkdir -p "$T/dump"
  want tiny && "$PY" tests/gemma4_tiny.py "$T/tiny.gguf"
  # passes of 64, 4 (the sliding layers' ring wraps: window 5 + 4) and 1 token
  want tiny && for ch in 64 4 1; do
    mkdir -p "$T/dump$ch"
    "$ENG" --model "$T/tiny.gguf" --tokens "1 5 9 14 20 33 40 41 7 3 60 12" --gen 6 --chunk $ch --dump "$T/dump$ch" > "$T/run$ch.txt" 2>&1
    tail -2 "$T/run$ch.txt" >> "$S"
    "$PY" tools/gemma4_compare.py ref "$T/tiny.gguf" "$T/dump$ch" 2>&1 | tail -9 >> "$S"
    say "tiny, passes of $ch: exit $?"
  done
  R=$OUT/real; mkdir -p "$R/dump"
  head -1 "$G/ref-cpu.tokens" > "$R/prompt.ids"
  if want real; then
  timeout 1800 "$ENG" --model "$G/$F" --tokens "@$G/ref-cpu.tokens" --dump "$R/dump" --chunk 16 --max-context 1024 > "$R/teacher.txt" 2>&1
  say "real, teacher-forced over llama.cpp's tokens: exit $?"
  grep -E '^gemma4:|^prompt' "$R/teacher.txt" | tail -6 >> "$S"
  "$PY" tools/gemma4_compare.py llama "$G/ref-cpu" "$R/dump" 2>&1 | tail -4 >> "$S"
  say "compare: exit $?"
  fi
  if want gen; then
  timeout 1800 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 128 --max-context 1024 > "$R/gen.txt" 2>&1
  say "generation: exit $?"
  grep -E '^prompt|^generated' "$R/gen.txt" | cut -c1-400 >> "$S"
  fi
  # the attention through the shared GQA block (src/blocks, --attn-blocks 1) against the engine's own: the tiny model
  # against ref/gemma4.py (passes of 64, 4 - the ring wraps - and 1), the real one teacher-forced against llama.cpp's
  # logits, and 128 generated tokens beside the engine's own
  if want blocksab; then
  say "attention blocks (--attn-blocks 1):"
  for ch in 64 4 1; do
    mkdir -p "$T/bdump$ch"
    [ -f "$T/tiny.gguf" ] || "$PY" tests/gemma4_tiny.py "$T/tiny.gguf"
    "$ENG" --model "$T/tiny.gguf" --tokens "1 5 9 14 20 33 40 41 7 3 60 12" --gen 6 --chunk $ch --dump "$T/bdump$ch" --attn-blocks 1 > "$T/brun$ch.txt" 2>&1
    tail -2 "$T/brun$ch.txt" >> "$S"
    "$PY" tools/gemma4_compare.py ref "$T/tiny.gguf" "$T/bdump$ch" 2>&1 | tail -9 >> "$S"
    say "tiny with the blocks, passes of $ch: exit $?"
  done
  mkdir -p "$R/bdump"
  timeout 1800 "$ENG" --model "$G/$F" --tokens "@$G/ref-cpu.tokens" --dump "$R/bdump" --chunk 16 --max-context 1024 --attn-blocks 1 > "$R/bteacher.txt" 2>&1
  say "real with the blocks, teacher-forced over llama.cpp's tokens: exit $?"
  grep -E '^gemma4:|^prompt' "$R/bteacher.txt" | tail -6 >> "$S"
  "$PY" tools/gemma4_compare.py llama "$G/ref-cpu" "$R/bdump" 2>&1 | tail -4 >> "$S"
  rm -rf "$R/bdump"
  for v in 0 1; do
    timeout 1800 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 128 --max-context 1024 --attn-blocks $v > "$R/bgen$v.txt" 2>&1
    say "generation, --attn-blocks $v: exit $? $(grep -o '[0-9.]* tok/s); expert' "$R/bgen$v.txt" | head -1)"
  done
  g0=$(grep -E '^generated' "$R/bgen0.txt"); g1=$(grep -E '^generated' "$R/bgen1.txt")
  if [ -n "$g0" ] && [ "$g0" = "$g1" ]; then say "the same 128 tokens"; else
    say "tokens differ:"; echo "$g0" | cut -c1-400 >> "$S"; echo "$g1" | cut -c1-400 >> "$S"
  fi
  fi
  # where the blocks' time goes: --profile (the GPU synchronized after each part of a layer) with --attn-blocks 0 and 1,
  # twice each, alternated (a difference that flips between rounds is noise, not the block)
  want blocksprof && for v in 0 1 0 1; do
    timeout 900 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 128 --max-context 1024 --attn-blocks $v > "$R/bp$v.txt" 2>&1
    say "--attn-blocks $v: exit $? $(grep -E '^prompt' "$R/bp$v.txt" | cut -c1-200)"
    timeout 900 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 128 --max-context 1024 --attn-blocks $v --profile > "$R/bpp$v.txt" 2>&1
    say "  profiled: $(grep -E '^profile' "$R/bpp$v.txt")"
  done
  want profile && timeout 900 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 48 --max-context 1024 --profile > "$R/profile.txt" 2>&1
  want profile && grep -E '^prompt|^profile|host to GPU|CPU lane' "$R/profile.txt" >> "$S"
  # the CPU lane: off, then with 8, 16 and 32 threads (128 tokens each)
  want lane && for th in 0 8 16 32; do
    timeout 900 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 128 --max-context 1024 --cpu-threads $th > "$R/lane$th.txt" 2>&1
    say "CPU lane, $th threads: exit $? $(grep -E '^prompt' "$R/lane$th.txt")"
    grep '^generated' "$R/lane$th.txt" | cut -c1-120 >> "$S"
  done
  # --serve, as the server speaks to it
  if want serve; then
  timeout 900 "$PY" tools/gemma4/serve_smoke.py "$ENG" "$G/$F" "$R/prompt.ids" > "$R/serve.txt" 2>&1
  say "serve: exit $?"
  grep -v '^INFO' "$R/serve.txt" | cut -c1-220 >> "$S"
  fi
  # a long prompt (the question 27 times, ~1000 tokens): prefill in passes of 64 and 256
  "$PY" -c "import sys; t=open(sys.argv[1]).read().split(); print(' '.join(t[:1] + t[1:] * 27))" "$R/prompt.ids" > "$R/long.ids"
  want long && for ch in 64 256; do
    timeout 900 "$ENG" --model "$G/$F" --tokens "@$R/long.ids" --gen 16 --chunk $ch --max-context 2048 > "$R/long$ch.txt" 2>&1
    say "long prompt, passes of $ch: exit $? $(grep -E '^prompt' "$R/long$ch.txt")"
  done
  [ -s "$R/gen.txt" ] && "$PY" - "$G/$F" "$R/gen.txt" >> "$S" 2>&1 <<'PYEOF'
import sys
import gguf
r = gguf.GGUFReader(sys.argv[1])
f = r.fields["tokenizer.ggml.tokens"]
vocab = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
line = [l for l in open(sys.argv[2]) if l.startswith("generated:")]
ids = [int(t) for t in line[0].split()[1:]] if line else []
out = []
for t in ids:
    s = vocab[t]
    if s.startswith("<0x") and s.endswith(">"):
        out.append(chr(int(s[3:-1], 16)))
    else:
        out.append(s.replace("\u2581", " "))
print("text: " + "".join(out))
PYEOF
  say '```'
fi

# the experts each token picks, over longer generations of different kinds (code, Italian prose, an explanation, a
# thinking answer), and how other cache policies would do on them (tools/gemma4/cache_sim.py)
if want trace && [ -n "$ENG" ]; then
  say ""
  say "### routing traces and the cache policies"
  say ""
  say '```'
  TR=$OUT/trace; mkdir -p "$TR" "$G/traces"
  "$PY" -m pip -q install regex > /dev/null 2>&1
  n=0
  while IFS= read -r msg; do
    n=$((n + 1)); th=; [ $n -eq 4 ] && th=--think
    "$PY" tools/gemma4/prompt_ids.py "$G/$F" "$TR/p$n.ids" "$msg" $th > /dev/null || { say "prompt $n FAILED"; continue; }
    timeout 900 "$ENG" --model "$G/$F" --tokens "@$TR/p$n.ids" --gen 512 --max-context 4096 --cpu-threads 0 \
      --trace "$TR/p$n.trace" > "$TR/p$n.txt" 2>&1
    say "prompt $n: exit $? $(grep -E '^prompt' "$TR/p$n.txt")"
    cp "$TR/p$n.trace" "$G/traces/"
  done <<'MSGS'
Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, and explain it briefly.
Scrivi un racconto breve, di circa quattrocento parole, su un guardiano del faro in Liguria che trova una lettera in una bottiglia.
Explain step by step how a transformer language model turns a prompt into the next token, for an experienced programmer who has never studied machine learning.
A farmer has 17 sheep, all but 9 run away, then he buys twice as many as he has left and sells a third of them. How many sheep does he have? Check your reasoning.
MSGS
  timeout 1200 "$PY" tools/gemma4/cache_sim.py "$TR"/p*.trace --slots "$(grep -o 'cache of [0-9]* slots' "$TR/p1.txt" | grep -o '[0-9]*')" \
    --gbps "$(grep -o 'host to GPU [0-9.]*' "$TR/p1.txt" | grep -o '[0-9.]*$')" >> "$S" 2>&1
  say '```'
fi

# decode speed, A/B: the same four prompts (256 tokens each, greedy, the CPU lane off) under each variant in VARIANTS
# (the engine's own flags; "base" is none), and a long prompt's prefill
if want speed && [ -n "$ENG" ]; then
  say ""
  say "### decode speed"
  say ""
  say '```'
  SP=$OUT/speed; mkdir -p "$SP"
  "$PY" -m pip -q install regex > /dev/null 2>&1
  n=0
  while IFS= read -r msg; do
    n=$((n + 1)); th=; [ $n -eq 4 ] && th=--think
    "$PY" tools/gemma4/prompt_ids.py "$G/$F" "$SP/p$n.ids" "$msg" $th > /dev/null || say "prompt $n FAILED"
  done <<'MSGS'
Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, and explain it briefly.
Scrivi un racconto breve, di circa quattrocento parole, su un guardiano del faro in Liguria che trova una lettera in una bottiglia.
Explain step by step how a transformer language model turns a prompt into the next token, for an experienced programmer who has never studied machine learning.
A farmer has 17 sheep, all but 9 run away, then he buys twice as many as he has left and sells a third of them. How many sheep does he have? Check your reasoning.
MSGS
  # (what else the machine is doing: a slower run than the last one is often the host, not the change)
  uptime >> "$S"
  ps -eo pcpu,pmem,etime,comm --sort=-pcpu | head -6 >> "$S"
  nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv >> "$S"
  VARIANTS=${VARIANTS:-"--overlap=0|--overlap=1"}
  IFS='|' read -ra VS <<< "$VARIANTS"
  # (interleaved - each prompt under every variant in turn, ROUNDS times - so the host's own drift, a shared machine's
  #  load, falls on all of them alike)
  for round in $(seq 1 "${ROUNDS:-2}"); do
  for n in 1 2 3 4; do
    for v in "${VS[@]}"; do
      flags=${v//=/ }; [ "$v" = base ] && flags=
      timeout 600 "$ENG" --model "$G/$F" --tokens "@$SP/p$n.ids" --gen 256 --max-context 4096 --cpu-threads 0 $flags > "$SP/v-$n.txt" 2>&1
      r=$(grep -o '[0-9.]* tok/s); expert' "$SP/v-$n.txt" | grep -o '^[0-9.]*')
      say "$v p$n: ${r:-FAILED} tok/s  $(grep -o 'expert cache .*copied' "$SP/v-$n.txt")"
      echo "$v|${r:-0}" >> "$SP/rates"
    done
  done
  done
  # each variant's mean over its runs, and its ratio to the first variant's
  awk -F'|' '{ s[$1] += $2; c[$1]++; if (!($1 in o)) { o[$1] = ++k; name[k] = $1 } }
    END { for (i = 1; i <= k; i++) { m = s[name[i]] / c[name[i]]; if (i == 1) b = m;
          printf "mean %-40s %6.2f tok/s  %+5.1f%%\n", name[i], m, (m / b - 1) * 100 } }' "$SP/rates" >> "$S"
  "$PY" -c "import sys; t=open(sys.argv[1]).read().split(); print(' '.join(t[:1] + t[1:] * 25))" "$SP/p1.ids" > "$SP/long.ids"
  for v in "${VS[@]}"; do
    timeout 600 "$ENG" --model "$G/$F" --tokens "@$SP/long.ids" --gen 16 --chunk 256 --max-context 2048 $([ "$v" = base ] || echo "${v//=/ }") > "$SP/long.txt" 2>&1
    say "$v long prompt: $(grep -E '^prompt' "$SP/long.txt" | cut -c1-120)"
  done
  say '```'
fi

# the app end to end (APP_REF, default the Gemma 4 integration's branch): its setup on this GGUF (linked into place,
# no download), then its server with mantissa-gemma4, and chat requests - thinking off, thinking on, a tool call
if want app && [ -n "$ENG" ]; then
  say ""
  say "### the app: setup, server, chat"
  say ""
  say '```'
  APP_REF=${APP_REF:-claude/project-thread-qh2o2e}
  A=$G/app
  [ -d "$A/.git" ] || git clone -q https://github.com/Rccrd12/mantissa "$A"
  git -C "$A" fetch -q origin "$APP_REF" && git -C "$A" checkout -q -f --detach FETCH_HEAD &&
    say "app at $APP_REF $(git -C "$A" rev-parse --short HEAD)"
  mkdir -p "$A/build" "$G/app-models/gemma-4-26B-A4B-it"
  cp "$ENG" "$A/build/mantissa-gemma4"
  ln -f "$G/$F" "$G/app-models/gemma-4-26B-A4B-it/$F" 2>/dev/null || ln -sf "$G/$F" "$G/app-models/gemma-4-26B-A4B-it/$F"
  "$PY" -m pip -q install regex jinja2 > /dev/null 2>&1
  ( cd "$A" && timeout 900 "$PY" mantissa.py --setup --no-start --yes --plain --no-search --model gemma-4-26b-a4b \
      --models-dir "$G/app-models" --context 8192 --port 8099 ) > "$OUT/app-setup.txt" 2>&1
  say "setup: exit $?"
  tail -15 "$OUT/app-setup.txt" | cut -c1-200 >> "$S"
  CFG=$A/mantissa-gemma-4-26b-a4b.json
  if [ -s "$CFG" ]; then
    "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print('config:', c.get('exe'), c.get('args'), c.get('tokenizer'))" "$CFG" >> "$S"
    ( cd "$A" && exec "$PY" serve/server.py --engine mantissa --config "$CFG" --port 8099 ) > "$OUT/app-server.txt" 2>&1 &
    SRV=$!
    for i in $(seq 1 120); do curl -sf http://127.0.0.1:8099/v1/models > /dev/null 2>&1 && break; sleep 2; done
    curl -sf http://127.0.0.1:8099/v1/models | cut -c1-200 >> "$S" || say "the server did not answer"
    "$PY" - >> "$S" 2>&1 <<'PYEOF'
import json, time, urllib.request
def chat(body):
    t0 = time.time()
    r = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    try:
        out = json.load(urllib.request.urlopen(r, timeout=600))
    except Exception as e:
        print("  FAILED:", e, getattr(e, "read", lambda: b"")()[:300])
        return
    m = out["choices"][0]["message"]
    print(f"  {time.time() - t0:.1f} s, finish {out['choices'][0].get('finish_reason')}, usage {out.get('usage')}")
    print("  reasoning:", repr((m.get("reasoning_content") or "")[:300]))
    print("  content:", repr((m.get("content") or "")[:400]))
    if m.get("tool_calls"):
        print("  tool_calls:", json.dumps(m["tool_calls"])[:400])
    return m
model = "gemma-4-26b-a4b"
print("thinking off:")
chat({"model": model, "messages": [{"role": "user", "content": "In one sentence: why is the sky blue?"}],
      "max_tokens": 200, "reasoning_effort": "none"})
print("thinking on:")
chat({"model": model, "messages": [{"role": "user", "content": "Which is larger, 9.11 or 9.9? Answer briefly."}],
      "max_tokens": 1500, "reasoning_effort": "high"})
tools = [{"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "the city"}},
                         "required": ["city"]}}}]
print("a tool call:")
msgs = [{"role": "user", "content": "What's the weather like in Paris right now?"}]
m = chat({"model": model, "messages": msgs, "tools": tools, "max_tokens": 300, "reasoning_effort": "none"})
if m and m.get("tool_calls"):
    tc = m["tool_calls"][0]
    msgs += [{"role": "assistant", "content": m.get("content") or "", "tool_calls": m["tool_calls"]},
             {"role": "tool", "tool_call_id": tc.get("id"), "content": json.dumps({"temp_c": 14, "sky": "light rain"})}]
    print("the tool's answer back:")
    chat({"model": model, "messages": msgs, "tools": tools, "max_tokens": 200, "reasoning_effort": "none"})
print("Italian, streamed:")
r = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(
    {"model": model, "messages": [{"role": "user", "content": "Ciao! Presentati in due frasi."}], "max_tokens": 120,
     "stream": True, "reasoning_effort": "none"}).encode(), {"Content-Type": "application/json"})
t0, text, n = time.time(), "", 0
for line in urllib.request.urlopen(r, timeout=300):
    line = line.decode().strip()
    if line.startswith("data: ") and line != "data: [DONE]":
        d = json.loads(line[6:])
        for ch in d.get("choices") or []:
            text += (ch.get("delta") or {}).get("content") or ""
            n += 1
print(f"  {n} chunks in {time.time() - t0:.1f} s: {text[:300]!r}")
PYEOF
    kill $SRV 2>/dev/null; sleep 3; pkill -f mantissa-gemma4 2>/dev/null
    grep -iE "error|traceback" "$OUT/app-server.txt" | head -10 | cut -c1-200 >> "$S"
  fi
  say '```'
fi

# the repository's files (name, bytes), and other quantizations of the model (FILES: their file names, space-separated):
# each downloaded, loaded, 32 greedy tokens through --serve, its speed, the tensors the engine has no kernel for (kept
# as F16), and its -log p over llama.cpp's reference text (the UD-Q4_K_XL's CPU run: how far it is from that one)
if want quants && [ -n "$ENG" ]; then
  say ""
  say "### the repository's files and other quantizations"
  say ""
  say '```'
  curl -s "https://huggingface.co/api/models/$HF/tree/main?recursive=true" > "$OUT/hf-tree.json"
  "$PY" - "$OUT/hf-tree.json" >> "$S" 2>&1 <<'PYEOF'
import json, sys
for f in json.load(open(sys.argv[1])):
    if f.get("type") == "file":
        size = (f.get("lfs") or {}).get("size", f.get("size", 0))
        print("%-72s %16s" % (f["path"], format(size, ",")))
PYEOF
  df -h "$G" | tail -1 >> "$S"
  QD=$OUT/quants; mkdir -p "$QD"
  for q in ${FILES:-}; do
    [ -f "$G/$q.ok" ] || { curl -sS -L --fail -C - -o "$G/$q" "https://huggingface.co/$HF/resolve/main/$q" && touch "$G/$q.ok"; } || { say "$q: download FAILED"; rm -f "$G/$q"; continue; }
    say "== $q ($(stat -c %s "$G/$q") bytes)"
    mkdir -p "$QD/d"
    timeout 600 "$ENG" --model "$G/$q" --tokens "@$G/ref-cpu.tokens" --dump "$QD/d" --chunk 16 --max-context 1024 > "$QD/t.txt" 2>&1
    say "teacher-forced: exit $?"
    grep -E 'as F16|^gemma4: 30 layers|CUDA|error' "$QD/t.txt" | cut -c1-200 >> "$S"
    "$PY" tools/gemma4_compare.py llama "$G/ref-cpu" "$QD/d" 2>&1 | grep -E 'log p|^logits' >> "$S"
    head -1 "$G/ref-cpu.tokens" > "$QD/p.ids"
    timeout 600 "$ENG" --model "$G/$q" --tokens "@$QD/p.ids" --gen 128 --max-context 1024 --cpu-threads 0 > "$QD/g.txt" 2>&1
    say "generation: exit $? $(grep -E '^prompt' "$QD/g.txt")"
    timeout 600 "$PY" tools/gemma4/serve_smoke.py "$ENG" "$G/$q" "$QD/p.ids" > "$QD/s.txt" 2>&1
    say "serve: exit $?"
    grep -A1 '^greedy' "$QD/s.txt" | tail -1 | cut -c1-200 >> "$S"
    rm -rf "$QD/d"
    [ "$q" != "$F" ] && rm -f "$G/$q" "$G/$q.ok"      # (the disk holds one more at a time)
  done
  say '```'
fi

# the MTP drafter (Gemma 4's "assistant"): its metadata and tensors, to see what drafting with it would take
if want mtp; then
  say ""
  say "### the MTP drafter"
  say ""
  say '```'
  M=mtp-gemma-4-26B-A4B-it.gguf
  [ -f "$G/$M.ok" ] || { curl -sS -L --fail -C - -o "$G/$M" "https://huggingface.co/$HF/resolve/main/$M" && touch "$G/$M.ok"; }
  "$PY" - "$G/$M" >> "$S" 2>&1 <<'PYEOF'
import sys
sys.path.insert(0, "tools")
from gguf_reader import GGUFFile
g = GGUFFile(sys.argv[1])
for k, v in g.metadata.items():
    if k.startswith("tokenizer."):
        continue
    print(f"{k}: {v if not isinstance(v, (list, tuple)) or len(v) < 40 else f'[{len(v)} items] {list(v[:8])}'}"[:220])
for t in g.tensors:
    print(f"  {t.name:40s} {t.type_name:8s} {t.shape}")
PYEOF
  say '```'
fi

# a Hugging Face repository's files with their bytes and sha256 (LIST: "owner/repo" or "owner/repo/folder", space-separated;
# huggingface.co is reachable from here, not from where the work is written), and the revision they are at
if want hflist; then
  say ""
  say "### Hugging Face files"
  say ""
  say '```'
  for spec in ${LIST:-}; do
    repo=$(echo "$spec" | cut -d/ -f1-2); sub=$(echo "$spec" | cut -s -d/ -f3-)
    rev=$(curl -s "https://huggingface.co/api/models/$repo" | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("sha"))')
    say "$repo @ $rev ${sub:+($sub)}"
    curl -s "https://huggingface.co/api/models/$repo/tree/$rev/$sub" > "$OUT/tree.json"
    "$PY" - "$OUT/tree.json" >> "$S" 2>&1 <<'PYEOF'
import json, sys
for f in json.load(open(sys.argv[1])):
    lfs = f.get("lfs") or {}
    print("%-64s %-6s %16s %s" % (f["path"], f.get("type"), format(lfs.get("size", f.get("size", 0)), ","), lfs.get("oid", "")))
PYEOF
  done
  ls -la "$HOME/mantissa-models" 2>/dev/null | head -20 >> "$S"
  df -h "$HOME" | tail -1 >> "$S"
  say '```'
fi

# the MTP drafter (--mtp): the same greedy tokens as without it (the drafts only decide how many the target checks
# at once), how many of its guesses are kept, and the decode speed without it and with 1 to 3 guesses, interleaved
if want mtpgen && [ -n "$ENG" ]; then
  say ""
  say "### MTP drafter"
  say ""
  say '```'
  M=mtp-gemma-4-26B-A4B-it.gguf
  [ -f "$G/$M.ok" ] || { curl -sS -L --fail -C - -o "$G/$M" "https://huggingface.co/$HF/resolve/main/$M" && touch "$G/$M.ok"; }
  MP=$OUT/mtp; mkdir -p "$MP"
  "$PY" -m pip -q install regex > /dev/null 2>&1
  n=0
  while IFS= read -r msg; do
    n=$((n + 1)); th=; [ $n -eq 4 ] && th=--think
    "$PY" tools/gemma4/prompt_ids.py "$G/$F" "$MP/p$n.ids" "$msg" $th > /dev/null || say "prompt $n FAILED"
  done <<'MSGS'
Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, and explain it briefly.
Scrivi un racconto breve, di circa quattrocento parole, su un guardiano del faro in Liguria che trova una lettera in una bottiglia.
Explain step by step how a transformer language model turns a prompt into the next token, for an experienced programmer who has never studied machine learning.
A farmer has 17 sheep, all but 9 run away, then he buys twice as many as he has left and sells a third of them. How many sheep does he have? Check your reasoning.
MSGS
  uptime >> "$S"
  MV=${VARIANTS:-"base|--mtp-k=1|--mtp-k=2|--mtp-k=3"}
  IFS='|' read -ra VS <<< "$MV"
  for round in $(seq 1 "${ROUNDS:-2}"); do
  for n in 1 2 3 4; do
    for v in "${VS[@]}"; do
      flags=${v//=/ }; [ "$v" = base ] && flags= || flags="--mtp $G/$M $flags"
      tag=$(echo "$v" | tr -c 'a-z0-9\n' _)
      timeout 600 "$ENG" --model "$G/$F" --tokens "@$MP/p$n.ids" --gen 192 --max-context 4096 --cpu-threads 0 $flags > "$MP/$tag-$n.txt" 2>&1
      r=$(grep -o '[0-9.]* tok/s); expert' "$MP/$tag-$n.txt" | grep -o '^[0-9.]*')
      same=; [ "$v" != base ] && { cmp -s <(grep '^generated:' "$MP/base-$n.txt") <(grep '^generated:' "$MP/$tag-$n.txt") && same=" same tokens" || same=" DIFFERENT tokens"; }
      say "$v p$n: ${r:-FAILED} tok/s$same  $(grep -o 'mtp: .*kept ([0-9.]*%), [0-9.]* tokens a pass' "$MP/$tag-$n.txt")"
      [ -z "$r" ] && tail -5 "$MP/$tag-$n.txt" >> "$S"
      echo "$v|${r:-0}" >> "$MP/rates"
    done
  done
  done
  awk -F'|' '{ s[$1] += $2; c[$1]++; if (!($1 in o)) { o[$1] = ++k; name[k] = $1 } }
    END { for (i = 1; i <= k; i++) { m = s[name[i]] / c[name[i]]; if (i == 1) b = m;
          printf "mean %-40s %6.2f tok/s  %+5.1f%%\n", name[i], m, (m / b - 1) * 100 } }' "$MP/rates" >> "$S"
  grep -h "MTP drafter\|^gemma4: on the GPU\|cache of" "$MP"/*mtp_k_1*-1.txt 2>/dev/null | head -3 >> "$S"
  for n in 1 4; do
    say "p$n base:  $(grep '^generated:' "$MP/base-$n.txt" | cut -c1-200)"
    say "p$n k=3:   $(grep '^generated:' "$MP/__mtp_k_3-$n.txt" 2>/dev/null | cut -c1-200)"
  done
  say '```'
fi

# room on the runner's disk: LIST folders under ~/mantissa-models to delete (a name each, no path)
# Gemma 4's pictures end to end (tools/gemma4/vision_e2e.py): unsloth's mmproj-F16.gguf (downloaded once),
# mantissa-vision built from llama.cpp at setup's pinned commit (a worktree of the runner's llama.cpp, built once and
# kept), then the engine with --serve --vision: VLEND, the encoder on the GPU, VRECLAIM, GENI, a follow-up question
if want vision && [ -n "$ENG" ]; then
  say ""
  say "### Gemma 4 vision"
  say ""
  say '```'
  MMP="$G/mmproj-F16.gguf"
  if [ ! -f "$MMP.ok" ]; then
    curl -sS -L --fail -C - -o "$MMP" "https://huggingface.co/$HF/resolve/main/mmproj-F16.gguf" && touch "$MMP.ok"
    say "- downloaded mmproj-F16.gguf ($(du -h "$MMP" | cut -f1))"
  fi
  PIN=$(grep -m1 '^LLAMA_CPP_COMMIT' setup.py | cut -d'"' -f2)
  LP=$HOME/llama-pin
  if [ ! -d "$LP" ]; then
    git -C "$G/llama.cpp" fetch -q origin "$PIN" 2>&1 | tail -2 >> "$S"
    git -C "$G/llama.cpp" worktree add -f --detach "$LP" "$PIN" > /dev/null 2>&1 || say "- llama.cpp $PIN: no worktree"
  fi
  VB=$HOME/vision-build
  VEXE=$VB/bin/mantissa-vision
  t0=$(date +%s)
  if "$PY" tools/vision/mtmd_patch.py "$LP" > "$OUT/vision-build.log" 2>&1 &&
     cmake -S tools/vision -B "$VB" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$LP" -DSTRATA_VISION_CUDA=ON \
       -DCMAKE_CUDA_ARCHITECTURES=120 >> "$OUT/vision-build.log" 2>&1 &&
     cmake --build "$VB" --target mantissa-vision -j 36 >> "$OUT/vision-build.log" 2>&1 && [ -x "$VEXE" ]; then
    say "- mantissa-vision built ($(( $(date +%s) - t0 )) s, llama.cpp ${PIN:0:9})"
    timeout 1800 "$PY" tools/gemma4/vision_e2e.py "$ENG" "$G/$F" "$MMP" "$VEXE" > "$OUT/vision.txt" 2>&1
    say "- vision e2e: exit $?"
    grep -vE '^T |^\s*$' "$OUT/vision.txt" | grep -vE '^gemma4: (layer|expert)' | tail -40 | cut -c1-400 >> "$S"
    if want blocksab; then
      timeout 1800 "$PY" tools/gemma4/vision_e2e.py "$ENG" "$G/$F" "$MMP" "$VEXE" --attn-blocks > "$OUT/vision-b.txt" 2>&1
      say "- vision e2e with --attn-blocks 1: exit $?"
      grep -E '^answer|went on|e2e' "$OUT/vision-b.txt" | cut -c1-300 >> "$S"
    fi
  else
    say "- mantissa-vision build FAILED"; tail -25 "$OUT/vision-build.log" | sed 's/^/    /' | tee -a "$S"
  fi
  say '```'
fi

# Plain mixture-of-experts models in the MoE engine (mantissa-gemma4's non-Gemma path): each LIST entry REPO:QUANT
# (part moe; part qwen3moe: unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:UD-Q4_K_XL) - llama.cpp's CPU logits over a
# chat prompt (the reference), the engine teacher-forced over the same tokens, 128 tokens generated, the decode
# speed beside llama.cpp's with the experts of N layers on the CPU.  A file is deleted after when the disk has less
# than 25 GB free.
MOE_LIST=""
[[ ",$PARTS," == *",qwen3moe,"* ]] && MOE_LIST="unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:${QWEN_QUANT:-UD-Q4_K_XL}"
[[ ",$PARTS," == *",moe,"* ]] && MOE_LIST="$MOE_LIST ${LIST:-}"
if [ -n "$MOE_LIST" ] && [ -n "$ENG" ]; then
  for entry in $MOE_LIST; do
  QH=${entry%%:*}; Q3Q=${entry##*:}
  say ""
  say "### $QH $Q3Q in the MoE engine"
  say ""
  say '```'
  QD=$HOME/moe-models/$(basename "$QH"); mkdir -p "$QD"
  curl -s "https://huggingface.co/api/models/$QH" | "$PY" -c 'import json,sys; print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"]))' > "$OUT/moe-files.txt"
  QF=$(grep -E "$Q3Q\.gguf$" "$OUT/moe-files.txt" | grep -v / | head -1)
  if [ -z "$QF" ]; then say "- no $Q3Q file in $QH"; say '```'; continue; fi
  if [ ! -f "$QD/$QF.ok" ]; then
    t0=$(date +%s)
    curl -sS -L --fail -C - -o "$QD/$QF" "https://huggingface.co/$QH/resolve/main/$QF" && touch "$QD/$QF.ok"
    say "- downloaded $QF ($(du -h "$QD/$QF" | cut -f1)) in $(( $(date +%s) - t0 )) s"
  fi
  [ -x "$HOME/mantissa-spec" ] || g++ -O2 -std=c++17 -Iinclude src/core/model_spec_main.cpp src/core/model_spec.cpp -o "$HOME/mantissa-spec"
  timeout 60 "$HOME/mantissa-spec" "$QD/$QF" 2>&1 | head -14 >> "$S"
  "$PY" - "$QD/$QF" "$QD/prompt.txt" <<'PYEOF'
import sys
sys.path.insert(0, "tools")
from gguf_reader import GGUFFile
import jinja2
g = GGUFFile(sys.argv[1])
msgs = [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, and explain it briefly."}]
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
env.globals["strftime_now"] = lambda f: "2026-12-09"
md = g.metadata
bos = ""
try:
    bos = md["tokenizer.ggml.tokens"][int(md["tokenizer.ggml.bos_token_id"])] if md.get("tokenizer.ggml.add_bos_token") else ""
except Exception:
    pass
open(sys.argv[2], "w").write(env.from_string(md["tokenizer.chat_template"]).render(messages=msgs, add_generation_prompt=True, bos_token=bos, enable_thinking=False))
PYEOF
  say "- prompt: \`$(head -c 200 "$QD/prompt.txt" | tr '\n' '|')\`"
  t0=$(date +%s)
  if [ ! -s "$QD/ref-$QF.logits" ]; then
    "$G/llama_logits" -m "$QD/$QF" -f "$QD/prompt.txt" -n 32 -o "$QD/ref-tmp" -ngl 0 -t "$(nproc)" > "$OUT/moe-ref.log" 2>&1 &&
      for x in tokens txt logits; do mv "$QD/ref-tmp.$x" "$QD/ref-$QF.$x"; done || { say "- llama.cpp CPU reference FAILED"; tail -5 "$OUT/moe-ref.log" >> "$S"; }
  fi
  say "- llama.cpp CPU reference ($(( $(date +%s) - t0 )) s): $(tail -1 "$QD/ref-$QF.txt" 2>/dev/null | cut -c1-200)"
  head -1 "$QD/ref-$QF.tokens" > "$QD/prompt.ids"
  mkdir -p "$QD/dump"
  timeout 1800 "$ENG" --model "$QD/$QF" --tokens "@$QD/ref-$QF.tokens" --dump "$QD/dump" --chunk 16 --max-context 1024 > "$QD/teacher.txt" 2>&1
  say "teacher-forced over llama.cpp's tokens: exit $?"
  grep -E '^gemma4|^prompt|rror|die' "$QD/teacher.txt" | tail -8 | cut -c1-300 >> "$S"
  "$PY" tools/gemma4_compare.py llama "$QD/ref-$QF" "$QD/dump" 2>&1 | tail -4 >> "$S"
  say "compare: exit $?"
  rm -rf "$QD/dump"
  timeout 1800 "$ENG" --model "$QD/$QF" --tokens "@$QD/prompt.ids" --gen 128 --max-context 2048 > "$QD/gen.txt" 2>&1
  say "generation: exit $?"
  grep -E '^prompt|^generated' "$QD/gen.txt" | cut -c1-400 >> "$S"
  "$PY" - "$QD/$QF" "$QD/gen.txt" >> "$S" 2>&1 <<'PYEOF'
import sys
sys.path.insert(0, "tools")
import strata_tokenizer as ST
ids = [int(t) for l in open(sys.argv[2]) if l.startswith("generated:") for t in l.split()[1:]]
try:
    text = ST.Tokenizer.from_gguf(sys.argv[1]).decode(ids)
except ValueError:   # (a pre-tokenizer the encoder does not transcribe: decoding needs only the byte alphabet)
    from gguf_reader import GGUFFile
    toks = GGUFFile(sys.argv[1]).metadata["tokenizer.ggml.tokens"]
    text = b"".join(bytes(ST.UNICODE_TO_BYTE.get(c, 63) for c in toks[i]) for i in ids).decode("utf-8", "replace")
print("text: " + text.replace("\n", " / ")[:600])
PYEOF
  head -2 "$QD/ref-$QF.tokens" | tail -1 | cut -c1-300 | sed 's/^/llama.cpp generated: /' >> "$S"
  NL=$("$PY" -c "import sys; sys.path.insert(0,'tools'); from gguf_reader import GGUFFile; m=GGUFFile(sys.argv[1]).metadata; print(next(v for k,v in m.items() if k.endswith('.block_count')))" "$QD/$QF" 2>/dev/null)
  for nc in "${NL:-48}" $(( ${NL:-48} * 4 / 5 )); do
    "$LB/llama-bench" -m "$QD/$QF" -ngl 99 -ncmoe $nc -t "$(nproc)" -p 512 -n 128 2>/dev/null | grep -E 'pp512|tg128' >> "$S" || say "llama-bench ncmoe $nc failed"
  done
  [ "$(df --output=avail -BG "$QD" | tail -1 | tr -dc 0-9)" -lt 25 ] && { rm -f "$QD/$QF" "$QD/$QF.ok"; say "- deleted $QF (disk)"; }
  say '```'
  done
fi

if want rmmodels; then
  for d in ${LIST:-}; do
    case "$d" in */*|.*|"") say "- rmmodels: $d skipped (a folder's name only)"; continue ;; esac
    [ -d "$HOME/mantissa-models/$d" ] && rm -rf "$HOME/mantissa-models/$d" && say "- deleted ~/mantissa-models/$d"
  done
  df -h "$HOME" | tail -1 >> "$S"
fi

# llama.cpp's sources at origin/master (LIST: paths in its tree; a path ending in / lists that folder, grep:PATTERN:PATH
# greps it) - the reference for a part we write ourselves
if want llsrc; then
  git -C "$G/llama.cpp" fetch -q origin master 2>&1 | tail -2 >> "$S"
  say ""
  say "### llama.cpp at $(git -C "$G/llama.cpp" rev-parse --short origin/master)"
  for p in ${LIST:-}; do
    say ""
    say "#### $p"
    say '```'
    case "$p" in
      grep:*) pat=$(echo "$p" | cut -d: -f2); path=$(echo "$p" | cut -d: -f3-)
              git -C "$G/llama.cpp" grep -n -E "$pat" origin/master -- "$path" | head -200 >> "$S" 2>&1 ;;
      */) git -C "$G/llama.cpp" ls-tree --name-only origin/master "$p" >> "$S" 2>&1 ;;
      *) git -C "$G/llama.cpp" show "origin/master:$p" >> "$S" 2>&1 ;;
    esac
    say '```'
  done
fi

# tools/hf_quant.py on the real Hugging Face (LIST: owner/repo, owner/repo:QUANT for its manifest and header check,
# owner/repo:all for every quant's header checked, a table)
if want hfquant; then
  say ""
  say "### tools/hf_quant.py"
  say ""
  say '```'
  for spec in ${LIST:-}; do
    repo=${spec%%:*}; q=$(echo "$spec" | cut -s -d: -f2)
    if [ -z "$q" ]; then
      timeout 300 "$PY" tools/hf_quant.py list "$repo" >> "$S" 2>&1 || say "list $repo: exit $?"
    elif [ "$q" = all ]; then
      timeout 1800 "$PY" tools/hf_quant.py survey "$repo" --json "$OUT/survey-$(echo "$repo" | tr / _).json" >> "$S" 2>&1 ||
        say "survey $repo: exit $?"
    else
      timeout 300 "$PY" tools/hf_quant.py manifest "$repo" "$q" --out "$OUT/manifest-${q}.json" >> "$S" 2>&1
      say "manifest $repo $q: exit $?"
      "$PY" -c 'import json,sys; m=json.load(open(sys.argv[1])); c=m.get("check",{}); print(m["revision"], m["folder"], m["memory_gb"], "GB;", {k: c.get(k) for k in ("architecture","engine","experts_gib","types","problems","fetched_bytes")}); [print(" ", n, v) for n, v in m["files"].items()]' "$OUT/manifest-${q}.json" >> "$S" 2>&1
    fi
  done
  say '```'
fi

# another Qwen4-35B-A3B quant (QWEN_QUANT, a --qwen-quant key) set up the way a user's is, in the A/B workflow's head
# checkout moved to this commit, then the standard bench (./mantissa.sh --bench): does the engine take its tensor types
if want qwen; then
  say ""
  say "### Qwen4-35B-A3B $QWEN_QUANT"
  say ""
  say '```'
  QA=$HOME/mantissa-ab/head
  QM=$HOME/mantissa-models
  find "$HOME/gpu-out" -mindepth 1 -maxdepth 1 -type d ! -name "$(basename "$OUT")" -exec sh -c 'rm -rf "$1"/real/dump "$1"/tiny "$1"/quants "$1"/trace' _ {} \; 2>/dev/null
  df -h "$HOME" | tail -1 >> "$S"
  git -C "$QA" fetch -q origin claude/project-thread-hp0fp7 && git -C "$QA" checkout -q --force FETCH_HEAD && say "checkout $(git -C "$QA" log --oneline -1 | cut -c1-80)"
  t0=$(date +%s)
  ( cd "$QA" && timeout 7200 ./mantissa.sh --setup --yes --plain --download-model --no-start --no-vision --drafting on \
      --qwen-quant "$QWEN_QUANT" --models-dir "$QM" ) > "$OUT/qwen-setup.txt" 2>&1
  say "setup: exit $? in $(( $(date +%s) - t0 )) s"
  grep -E '\[ok\]|\[!!\]|FAIL|rror|GiB|GB' "$OUT/qwen-setup.txt" | tail -25 | cut -c1-200 >> "$S"
  CF=$(ls -t "$QA"/mantissa-qwen4-35b*.json 2>/dev/null | head -1)
  if [ -n "$CF" ]; then
    say "config: $CF"
    ( cd "$QA" && timeout 1800 ./mantissa.sh --bench --config "$CF" ) > "$OUT/qwen-bench.txt" 2>&1
    say "bench: exit $?"
    tail -30 "$OUT/qwen-bench.txt" | cut -c1-200 >> "$S"
  fi
  df -h "$HOME" | tail -1 >> "$S"
  say '```'
fi

# gemmaab (only when named): this branch's mantissa-gemma4 against another ref's (LIST: the ref, default
# claude/gemma4-vision) on Gemma 4 UD-Q4_K_XL, alternated A B A B: greedy without the drafter (the tokens must be the
# same) and with it, the decode speed of each
if [[ ",$PARTS," == *",gemmaab,"* ]] && [ -n "$ENG" ]; then
  say ""
  say "### mantissa-gemma4 A/B"
  say ""
  say '```'
  BREF=$(echo "${LIST:-claude/gemma4-vision}" | awk '{print $1}')
  case $BREF in *[!A-Za-z0-9/._-]*) say "base ref $BREF: not a ref name"; BREF= ;; esac
  BD=$HOME/g4-ab-base; BB=$HOME/g4-ab-build; mkdir -p "$BB"
  [ -d "$BD/.git" ] || git clone -q "$(git -C "$REPO_DIR" remote get-url origin)" "$BD"
  if [ -n "$BREF" ] && git -C "$BD" fetch -q origin "$BREF" && git -C "$BD" checkout -q --force FETCH_HEAD &&
     ( cd "$BD" &&
       nvcc $NF --use_fast_math -c src/kernels/cuda/native_mmvq.cu -o "$BB/mmvq.o" &&
       nvcc $NF -c src/kernels/cuda/iq_kernels.cu -o "$BB/iq.o" &&
       nvcc $NF -c src/kernels/cuda/pdl.cu -o "$BB/pdl.o" &&
       g++ -O3 -std=c++17 -mavx2 -mfma -mf16c -Iinclude -c src/gemma4/gemma4_cpu.cpp -o "$BB/g4cpu.o" &&
       g++ -O3 -std=c++17 -Iinclude -c src/core/model_spec.cpp -o "$BB/spec.o" &&
       nvcc $NF --use_fast_math -c src/blocks/attn_blocks.cu -o "$BB/blocks.o" &&
       nvcc $NF src/gemma4/gemma4_main.cu "$BB/g4cpu.o" "$BB/spec.o" "$BB/blocks.o" "$BB/mmvq.o" "$BB/iq.o" "$BB/pdl.o" \
            -o "$BB/mantissa-gemma4" -lpthread ) > "$OUT/gemmaab-build.log" 2>&1; then
    say "A: $BREF $(git -C "$BD" rev-parse --short HEAD)   B: this branch $(git -C "$REPO_DIR" rev-parse --short HEAD)"
    M=mtp-gemma-4-26B-A4B-it.gguf
    [ -f "$G/$M.ok" ] || { curl -sS -L --fail -C - -o "$G/$M" "https://huggingface.co/$HF/resolve/main/$M" && touch "$G/$M.ok"; }
    P=$OUT/ab-prompt.ids; head -1 "$G/ref-cpu.tokens" > "$P"
    for mode in greedy mtp; do
      extra=(); [ "$mode" = mtp ] && extra=(--mtp "$G/$M")
      for side in A B A B; do
        E=$ENG; [ "$side" = A ] && E=$BB/mantissa-gemma4
        timeout 900 "$E" --model "$G/$F" --tokens "@$P" --gen 128 --max-context 1024 "${extra[@]}" > "$OUT/ab-$mode-$side.txt" 2>&1
        say "$mode $side: exit $? $(grep -E '^prompt' "$OUT/ab-$mode-$side.txt" | sed 's/.*generated in/generated in/' | cut -c1-60)"
        grep -E '^generated' "$OUT/ab-$mode-$side.txt" > "$OUT/ab-$mode-$side.tok"
      done
      if cmp -s "$OUT/ab-$mode-A.tok" "$OUT/ab-$mode-B.tok"; then say "$mode: A and B the same tokens"; else
        say "$mode: A and B DIFFER"; cut -c1-300 "$OUT/ab-$mode-A.tok" "$OUT/ab-$mode-B.tok" >> "$S"; fi
    done
  else
    say "the base engine ($BREF) did not build"; tail -15 "$OUT/gemmaab-build.log" >> "$S"
  fi
  say '```'
fi

# lanequants (only when named): LIST = Gemma quants (UD-Q2_K_XL ...), each downloaded alone and run with the CPU lane
# off (--cpu-threads 0) and on (the default), alternated twice, with the MTP drafter as the app runs it: is the lane a
# gain for that file on this machine
if [[ ",$PARTS," == *",lanequants,"* ]] && [ -n "$ENG" ]; then
  say ""
  say "### the CPU lane, off and on, per quant"
  say ""
  say '```'
  M=mtp-gemma-4-26B-A4B-it.gguf
  [ -f "$G/$M.ok" ] || { curl -sS -L --fail -C - -o "$G/$M" "https://huggingface.co/$HF/resolve/main/$M" && touch "$G/$M.ok"; }
  LQ=$HOME/lanequant.gguf
  # (a cancelled e2e leaves its model folder behind: the e2e deletes it after each quant anyway)
  [ -d "$HOME/mantissa-models/gemma-4-26B-A4B-it" ] && rm -rf "$HOME/mantissa-models/gemma-4-26B-A4B-it" && say "deleted an e2e leftover"
  df -h "$HOME" | tail -1 >> "$S"
  P=$OUT/lq-prompt.ids; head -1 "$G/ref-cpu.tokens" > "$P"
  for q in ${LIST:-}; do
    case $q in *[!A-Za-z0-9_-]*) say "$q: not a quant name"; continue ;; esac
    rm -f "$LQ"
    curl -sS -L --fail -o "$LQ" "https://huggingface.co/$HF/resolve/main/gemma-4-26B-A4B-it-$q.gguf" || { say "$q: download failed"; continue; }
    say "=== $q ($(du -h "$LQ" | cut -f1))"
    for th in 0 -1 0 -1; do
      a=(--cpu-threads "$th"); [ "$th" = -1 ] && a=()
      timeout 900 "$ENG" --model "$LQ" --tokens "@$P" --gen 128 --max-context 1024 --mtp "$G/$M" "${a[@]}" > "$OUT/lq.txt" 2>&1
      say "lane $([ "$th" = 0 ] && echo off || echo on ): exit $? $(grep -E '^prompt' "$OUT/lq.txt" | sed 's/.*generated in/generated in/' | cut -c1-170)"
      grep -E '^mtp:' "$OUT/lq.txt" | head -1 >> "$S"
    done
    rm -f "$LQ"
  done
  say '```'
fi

# 7. ref/gemma4.py on the real model over the same tokens: every layer against the engine's, and both sets of logits
#    against llama.cpp's (which of the three is off)
if want ref3 && [ -n "$ENG" ] && [ -s "$OUT/real/dump/logits.f32" ]; then
  say ""
  say "### the real model: ref/gemma4.py, the engine and llama.cpp"
  say ""
  say '```'
  t0=$(date +%s)
  timeout 3600 "$PY" tools/gemma4_compare.py ref "$G/$F" "$OUT/real/dump" --llama "$G/ref-cpu" > "$OUT/real/ref.txt" 2>&1
  say "exit $? in $(( $(date +%s) - t0 )) s"
  tail -40 "$OUT/real/ref.txt" >> "$S"
  say '```'
fi

# e2e (only when named): a user's setup of each LIST entry, family:QUANT (qwen:UD-IQ1_S gemma4:UD-Q6_K
# inkling:UD-IQ4_XS), any of unsloth's files read from Hugging Face ("Another file ..." / --<family>-quant), in a checkout
# of the setup's branch (claude/project-thread-qh2o2e) with this branch merged in; then --bench and a chat through the
# real server (tools/e2e_chat.py).  One at a time; each quant's new model folders deleted after (the disk holds one).
if [[ ",$PARTS," == *",e2e,"* ]]; then
  say ""
  say "## end to end: setup, bench, chat"
  say ""
  say '```'
  EA=$HOME/mantissa-e2e
  EM=$HOME/mantissa-models
  mkdir -p "$EM"
  du -sh "$HOME"/* "$EM"/* "$G"/* 2>/dev/null | sort -rh | head -25 >> "$S"
  [ -d "$EA/.git" ] || git clone -q "$(git -C "$REPO_DIR" remote get-url origin)" "$EA"
  git -C "$EA" fetch -q origin claude/project-thread-qh2o2e && git -C "$EA" checkout -q --force FETCH_HEAD &&
    git -C "$EA" fetch -q origin "${GITHUB_REF_NAME:-claude/project-thread-hp0fp7}" &&   # (the branch the run was started on)
    if git -C "$EA" -c user.name=e2e -c user.email=e2e@localhost merge -q --no-edit FETCH_HEAD > "$OUT/e2e-merge.txt" 2>&1; then
      say "checkout: the setup's branch $(git -C "$EA" rev-parse --short HEAD^1) + this one $(git -C "$EA" rev-parse --short HEAD^2 2>/dev/null)"
    else
      git -C "$EA" merge --abort 2>/dev/null; git -C "$EA" checkout -q --force FETCH_HEAD
      say "checkout: the merge conflicts - this branch alone $(git -C "$EA" rev-parse --short HEAD)"; head -5 "$OUT/e2e-merge.txt" >> "$S"
    fi
  for e in ${LIST:-}; do
    fam=${e%%:*}; q=${e#*:}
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
    ( cd "$EA" && timeout 7200 ./mantissa.sh --setup --yes --plain --download-model --no-start --no-vision \
        "${flag[@]}" --models-dir "$EM" ) > "$OUT/e2e-setup-$fam-$q.txt" 2>&1
    say "setup: exit $? in $(( $(date +%s) - t0 )) s"
    grep -E '\[ok\]|\[!!\]|FAIL|rror|refus|would not' "$OUT/e2e-setup-$fam-$q.txt" | tail -12 | cut -c1-220 >> "$S"
    echo "  -- the setup's last lines:" >> "$S"; grep -v '^\s*$' "$OUT/e2e-setup-$fam-$q.txt" | tail -6 | cut -c1-220 | sed 's/^/  /' >> "$S"
    CF=$(find "$EA" -maxdepth 1 -name 'mantissa-*.json' -newermt "@$t0" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2)
    if [ -n "$CF" ]; then
      say "config: $(basename "$CF")"
      ( cd "$EA" && timeout 1800 ./mantissa.sh --bench --config "$CF" ) > "$OUT/e2e-bench-$fam-$q.txt" 2>&1
      say "bench: exit $?"
      grep -E 'decode|prefill|loaded' "$OUT/e2e-bench-$fam-$q.txt" | cut -c1-160 >> "$S"
      grep -v '^\s*$' "$OUT/e2e-bench-$fam-$q.txt" | tail -8 | cut -c1-220 | sed 's/^/  bench| /' >> "$S"
      for lg in $(find "$EA" -maxdepth 1 -name 'mantissa-*.log' -newermt "@$t0" 2>/dev/null); do
        echo "  -- $(basename "$lg"), last lines:" >> "$S"; grep -v '^\s*$' "$lg" | tail -12 | cut -c1-220 | sed 's/^/  /' >> "$S"
      done
      EPY=$EA/.venv/bin/python; [ -x "$EPY" ] || EPY=$PY
      ( cd "$EA" && timeout 2400 "$EPY" tools/e2e_chat.py "$CF" --log "$OUT/e2e-server-$fam-$q.log" ) > "$OUT/e2e-chat-$fam-$q.txt" 2>&1
      say "chat: exit $?"
      cut -c1-300 "$OUT/e2e-chat-$fam-$q.txt" | head -30 >> "$S"
    fi
    for d in $(ls "$EM"); do
      grep -qxF "$d" <<< "$before" || { rm -rf "${EM:?}/$d"; say "deleted $d"; }
    done
  done
  df -h "$HOME" | tail -1 >> "$S"
  say '```'
fi

# pctune (only when named): would another PC get what its hardware allows, and does the tuning for this PC
# (tools/calibrate.py) help?  LIST = family:quant entries as e2e's (qwen:GSQ-RCO-IQ3_XXS gemma4:UD-Q4_K_XL
# inkling:UD-Q4_K_XL); VRAM_CAP_GB (default 8): the card set up and run as one of that much VRAM - the setup told so
# (MANTISSA_TEST_VRAM_GB), the rest held by a ballast - so a 16 GB RTX 4060 Ti stands in for an 8 GB RTX 4060.
# Each: the setup (no tuning), the bench with the defaults, calibrate.py, the bench with what it kept; first, what
# the hardware allows (tools/hw_bandwidth.cu: the GPU's memory, PCIe, the RAM).
if [[ ",$PARTS," == *",pctune,"* ]]; then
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
    for d in $(ls "$EM"); do
      grep -qxF "$d" <<< "$before" || { rm -rf "${EM:?}/$d"; say "deleted $d"; }
    done
  done
  unset MANTISSA_TEST_VRAM_GB
  [ -n "$BPID" ] && kill "$BPID" 2>/dev/null
  df -h "$HOME" | tail -1 >> "$S"
  say '```'
fi

# manifest (only when named): LIST entries REPO:QUANT, each quant's pinned download manifest from Hugging Face
# (tools/hf_quant.py: the files' sizes and sha256 at one revision, the header looked at), printed whole in the summary
if [[ ",$PARTS," == *",manifest,"* ]]; then
  say ""
  say "## download manifests"
  for e in ${LIST:-}; do
    repo=${e%%:*}; q=${e#*:}
    say ""
    say "=== $repo $q"
    say '```json'
    timeout 600 "$PY" tools/hf_quant.py manifest "$repo" "$q" --out "$OUT/manifest-$q.json" > "$OUT/manifest-$q.txt" 2>&1
    rc=$?
    if [ -s "$OUT/manifest-$q.json" ]; then cat "$OUT/manifest-$q.json" >> "$S"; else tail -8 "$OUT/manifest-$q.txt" >> "$S"; fi
    say '```'
    say "exit $rc"
  done
fi
