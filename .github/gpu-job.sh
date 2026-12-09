#!/bin/bash
# The job .github/workflows/gpu-run.yml runs on the GPU runner: whatever the work in progress needs measured on a real
# card.  It changes with that work; the run's summary and its files (the artifact) are what it reports.
# $1: the folder for the files to keep.  Writes $1/summary.md.
# This branch (anyone else's Qwen4-35B-A3B files): the n-gram table's Q4_0 rows of a real Heretic file decoded by the
# engine's reader against llama.cpp's gguf-py (rows read in ranges, nothing downloaded), the row types' test, and the
# headers of orcarouter's quants (named Mix-33G / Mix-31G, gated) and Heretic's again.
set -uo pipefail
OUT=$1
mkdir -p "$OUT"
S=$OUT/summary.md
trap 'echo "===== summary.md ====="; cat "$S"' EXIT
say() { echo "$@" | tee -a "$S"; }
PY=$HOME/mantissa-ab/head/.venv/bin/python
[ -x "$PY" ] || PY=python3
# numpy and llama.cpp's gguf-py (PyPI's gguf) for the reference dequantization, in a venv of this job's own
HV=$HOME/hfq-venv
[ -x "$HV/bin/python" ] || python3 -m venv "$HV" > /dev/null 2>&1
"$HV/bin/python" -m pip install -q numpy gguf > "$OUT/pip.txt" 2>&1 || { echo "pip failed"; tail -5 "$OUT/pip.txt"; }
say "## Anyone else's Qwen4-35B-A3B files ($(git log --oneline -1 | cut -c1-60))"
say "HF token on the runner: $([ -n "${HF_TOKEN:-}" ] || [ -s "$HOME/.cache/huggingface/token" ] && echo yes || echo no)"

say ""
say "### the n-gram table's row types (tests/ple_types_test.cpp)"
g++ -std=c++20 -O2 -Iinclude tests/ple_types_test.cpp src/kernels/ngram.cpp src/ngram/ple_reader.cpp \
    src/platform/direct_file.cpp src/platform/memory.cpp -o "$OUT/ple_types_test" -lpthread > "$OUT/ple-build.txt" 2>&1 &&
  "$OUT/ple_types_test" >> "$S" 2>&1 || { say "build or test FAILED"; tail -20 "$OUT/ple-build.txt" >> "$S"; }

say ""
say "### real rows: the engine's reader against gguf-py"
cat > "$OUT/ple_rows.cpp" <<'CPP'
// argv: type head_dim rows raw.bin ref.bin -> the largest difference between ple_dequant_row and gguf-py's floats
#include "strata/kernels/ngram.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
    const unsigned t = std::atoi(argv[1]); const int dim = std::atoi(argv[2]); const int rows = std::atoi(argv[3]);
    const unsigned rb = strata::kernels::ple_row_bytes(t, dim);
    if (!rb) { std::printf("type %u: not a table type\n", t); return 1; }
    std::vector<unsigned char> raw((size_t) rb * rows); std::vector<float> ref((size_t) dim * rows), out(dim);
    FILE* f = std::fopen(argv[4], "rb"); if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) return 2; std::fclose(f);
    f = std::fopen(argv[5], "rb"); if (std::fread(ref.data(), 4, ref.size(), f) != ref.size()) return 3; std::fclose(f);
    double worst = 0, mag = 0;
    for (int r = 0; r < rows; ++r) {
        strata::kernels::ple_dequant_row(t, raw.data() + (size_t) r * rb, dim, 1.0f, out.data());
        for (int j = 0; j < dim; ++j) { worst = std::fmax(worst, std::fabs(out[j] - ref[(size_t) r * dim + j]));
                                        mag = std::fmax(mag, std::fabs(ref[(size_t) r * dim + j])); }
    }
    std::printf("type %u, %d rows of %d: largest difference %.3g (values up to %.3g) -> %s\n", t, rows, dim, worst, mag,
                worst == 0 ? "identical" : "DIFFERENT");
    return worst == 0 ? 0 : 4;
}
CPP
g++ -std=c++20 -O2 -Iinclude "$OUT/ple_rows.cpp" src/kernels/ngram.cpp src/ngram/ple_reader.cpp src/platform/direct_file.cpp \
    src/platform/memory.cpp -o "$OUT/ple_rows" -lpthread > "$OUT/ple-rows-build.txt" 2>&1 ||
  { say "ple_rows: build FAILED"; grep -m8 -E "error|Error" "$OUT/ple-rows-build.txt" | cut -c1-200 >> "$S"; }
GGUF_PY=""
for d in "$HOME/mantissa-ab/head/third_party/llama.cpp/gguf-py" "$HOME/gemma4/llama.cpp/gguf-py" "$HOME/llama-pin/gguf-py"; do
  [ -d "$d" ] && GGUF_PY=$d && break
done
GV=$("$HV/bin/python" -c 'import importlib.metadata as m; print(m.version("gguf"))' 2>&1)
say "gguf-py: ${GGUF_PY:-the gguf package $GV}"
for q in IQ3_XXS Q2_K IQ4_XS; do
  timeout 600 "$HV/bin/python" - "$q" "$OUT" "$GGUF_PY" >> "$S" 2>&1 <<'PYEOF'
import sys, struct, urllib.request
sys.path.insert(0, "tools")
q, out, gguf_py = sys.argv[1], sys.argv[2], sys.argv[3]
if gguf_py:
    sys.path.insert(0, gguf_py)
import numpy as np
import hf_quant as H, gguf_inspect as GI
from gguf import GGMLQuantizationType as T, quants
repo = "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF"
sha = H.commit(repo)
name = f"Qwen4-35B-A3B-Heretic-{q}.gguf"
f0, files, _ = GI.open_model(f"hf:{repo}/{name}", sha, opener=H.urlopen)
t = next(t for t in f0.tensors if t.name == "per_layer_token_embd.weight")
dim, nrows = t.shape[0], t.shape[1]
blk = {"Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q8_0": (32, 34), "IQ4_NL": (32, 18)}[t.type_name]
rb = dim // blk[0] * blk[1]
picks = [0, 1, 2, 3, 1000, 151643, nrows // 2, nrows - 1]
raw = b""
url = f"https://huggingface.co/{repo}/resolve/{sha}/{name}"
for r in picks:
    at = f0.data_start + t.offset + r * rb
    req = urllib.request.Request(url, headers={"Range": f"bytes={at}-{at + rb - 1}", "User-Agent": H.UA})
    with H.urlopen(req) as resp:
        raw += resp.read()
open(f"{out}/{q}.raw", "wb").write(raw)
ref = quants.dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(len(picks), rb), T[t.type_name]).astype(np.float32)
ref.tofile(f"{out}/{q}.ref")
print(f"- {q}: table {t.type_name} [{dim} x {nrows}], rows {picks}")
import subprocess
r = subprocess.run([f"{out}/ple_rows", str(t.type_id), str(dim), str(len(picks)), f"{out}/{q}.raw", f"{out}/{q}.ref"],
                   capture_output=True, text=True)
print("  " + (r.stdout.strip() or r.stderr.strip()) + f" (exit {r.returncode})")
PYEOF
done

for repo in orcarouter/Qwen4-35B-A3B-abliterated-GGUF; do
  say ""
  say "### $repo"
  timeout 900 "$PY" tools/hf_quant.py survey "$repo" --json "$OUT/survey-$(echo "$repo" | tr / _).json" >> "$S" 2>&1 ||
    say "survey: exit $?"
  "$PY" -c "import sys; sys.path.insert(0, 'tools'); import hf_quant as H; print('gated:', H.gated('$repo'))" >> "$S" 2>&1
done
say ""
say "### the setup's check, a Q4_0 table now read (mantissa.py qwen_external, nothing downloaded)"
say '```'
for q in IQ3_XXS Q2_K; do
  timeout 600 "$PY" - "$q" >> "$S" 2>&1 <<'PYEOF'
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "tools")
import mantissa
q = sys.argv[1]
try:
    key = mantissa.qwen_external("synthetic0x/Qwen4-35B-A3B-Heretic-GGUF", q)
    print(q, "->", key, "| ngram", mantissa.qwen_entry(key)["ngram"])
except SystemExit as x:
    print(q, "-> refused:", x)
PYEOF
done
say '```'
