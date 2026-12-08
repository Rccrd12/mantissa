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

say "## Kernels"
say ""
export PATH=/usr/local/cuda/bin:$PATH
# Q4_1 / Q5_1 matvec (Gemma 4's experts' down projections), against a CPU sum over the GPU's own Q8_1 activations
if nvcc -O3 -std=c++17 --use_fast_math -arch=sm_120 -Iinclude -Ithird_party/ggml tests/q41_q51_mmvq_test.cu \
     src/kernels/cuda/native_mmvq.cu src/kernels/cuda/iq_kernels.cu src/kernels/cuda/pdl.cu \
     -o "$OUT/q41_q51_mmvq_test" > "$OUT/q41_q51-build.log" 2>&1; then
  "$OUT/q41_q51_mmvq_test" > "$OUT/q41_q51.txt" 2>&1
  say "- Q4_1/Q5_1 matvec: exit $? ($(tail -1 "$OUT/q41_q51.txt"))"
  grep -E '^FAIL' "$OUT/q41_q51.txt" | head -5 | sed 's/^/    /' | tee -a "$S"
else
  say "- Q4_1/Q5_1 matvec: build FAILED"; tail -20 "$OUT/q41_q51-build.log" | sed 's/^/    /' | tee -a "$S"
fi
rm -f "$OUT/q41_q51_mmvq_test"
# mantissa-gemma4: its own sources at -O3, the kernels' with --use_fast_math as the CMake build has them
B=$HOME/gemma4-build; mkdir -p "$B"
NF="-O3 -std=c++17 -arch=sm_120 -Iinclude -Ithird_party/ggml"
ENG=$B/mantissa-gemma4
if nvcc $NF --use_fast_math -c src/kernels/cuda/native_mmvq.cu -o "$B/mmvq.o" > "$OUT/engine-build.log" 2>&1 &&
   nvcc $NF -c src/kernels/cuda/iq_kernels.cu -o "$B/iq.o" >> "$OUT/engine-build.log" 2>&1 &&
   nvcc $NF -c src/kernels/cuda/pdl.cu -o "$B/pdl.o" >> "$OUT/engine-build.log" 2>&1 &&
   nvcc $NF src/gemma4/gemma4_main.cu "$B/mmvq.o" "$B/iq.o" "$B/pdl.o" -o "$ENG" >> "$OUT/engine-build.log" 2>&1; then
  say "- mantissa-gemma4 built"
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
g++ -O2 -std=c++17 tools/gemma4/llama_logits.cpp -I"$G/llama.cpp/include" -I"$G/llama.cpp/ggml/include" -L"$LB" -lllama \
    -Wl,-rpath,"$LB" -o "$G/llama_logits" || { say "- llama_logits build FAILED"; exit 1; }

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
  "$PY" tests/gemma4_tiny.py "$T/tiny.gguf" && \
    "$ENG" --model "$T/tiny.gguf" --tokens "1 5 9 14 20 33 40 41 7 3 60 12" --gen 6 --dump "$T/dump" > "$T/run.txt" 2>&1
  tail -3 "$T/run.txt" >> "$S"
  "$PY" tools/gemma4_compare.py ref "$T/tiny.gguf" "$T/dump" 2>&1 | tail -8 >> "$S"
  say "tiny: exit $?"
  R=$OUT/real; mkdir -p "$R/dump"
  timeout 1800 "$ENG" --model "$G/$F" --tokens "@$G/ref-cpu.tokens" --dump "$R/dump" --max-context 1024 > "$R/teacher.txt" 2>&1
  say "real, teacher-forced over llama.cpp's tokens: exit $?"
  grep -E '^gemma4:|^prompt' "$R/teacher.txt" | tail -6 >> "$S"
  "$PY" tools/gemma4_compare.py llama "$G/ref-cpu" "$R/dump" 2>&1 | tail -3 >> "$S"
  say "compare: exit $?"
  head -1 "$G/ref-cpu.tokens" > "$R/prompt.ids"
  timeout 1800 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 128 --max-context 1024 > "$R/gen.txt" 2>&1
  say "generation: exit $?"
  grep -E '^prompt|^generated' "$R/gen.txt" | cut -c1-400 >> "$S"
  timeout 900 "$ENG" --model "$G/$F" --tokens "@$R/prompt.ids" --gen 48 --max-context 1024 --profile > "$R/profile.txt" 2>&1
  grep -E '^prompt|^profile' "$R/profile.txt" >> "$S"
  "$PY" - "$G/$F" "$R/gen.txt" >> "$S" 2>&1 <<'PYEOF'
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

# 7. ref/gemma4.py against llama.cpp: the tiny random model, then the real one over the reference's tokens
say ""
say "### ref/gemma4.py against llama.cpp"
say ""
say '```'
"$PY" tests/gemma4_ref_test.py 2>&1 | tail -3 >> "$S"
t0=$(date +%s)
"$PY" tests/gemma4_ref_check.py "$G/ref-cpu" "$G/$F" 2>&1 | tail -3 >> "$S"
say "(the real model: $(( $(date +%s) - t0 )) s)"
say '```'

# 8. which of unsloth's quants have experts the GPU kernels read (no Q5_1): their headers, by ranged requests
say ""
say "### unsloth's quants: the experts' types"
say ""
for q in $(grep -E '\.gguf$' "$OUT/hf-files.txt" | grep -v -i -E 'mmproj|mtp|bf16|f16|-0000[2-9]-' ); do
  "$PY" tools/gguf_inspect.py --json "hf:$HF/$q" > "$OUT/inspect-$(basename "$q").json" 2>"$OUT/inspect-$(basename "$q").err"
  "$PY" - "$OUT/inspect-$(basename "$q").json" "$q" >> "$S" <<'PYEOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"- {sys.argv[2]}: unreadable ({e})"); sys.exit()
gib = lambda b: f"{b / 2**30:.2f} GiB"
print(f"- {sys.argv[2]}: experts {', '.join(f'{k} {v}' for k, v in r.get('types', {}).items())}; "
      f"no GPU kernel: {', '.join(r.get('types_without_gpu_kernel') or []) or 'none'}; "
      f"routed {gib(r.get('bytes', {}).get('experts', 0))}, {gib(r.get('routed_bytes_a_token', 0))} a token")
PYEOF
done
