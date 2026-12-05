"""tools/vision/mtmd_patch.py - what mantissa-vision needs changed in llama.cpp, at the commit setup pins.

  - Qwen4-35B-A3B: mantissa-vision opens its GGUF vocab-only, and its pre-tokenizer "qwen4" (Qwen3.5's split, which
    tools/strata_tokenizer.py reads as qwen35's) is not known at the pinned commit - it loads as "qwen35";
  - the encoder's float32 sums on NVIDIA GPUs (ggml_vision_precision.py; compiled only into mantissa-vision: the engines'
    ggml is the same code as before).
Every edit is anchored on the pinned source and idempotent: a second run changes nothing, and an anchor that is
missing (another llama.cpp) stops with the file it was looking in.

    python mtmd_patch.py <llama.cpp dir>
"""
from __future__ import annotations

import pathlib
import sys


def edit(path: pathlib.Path, pairs: list[tuple[str, str]], count: int | None = 1):
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if new in s:
            continue                                   # already applied
        n = s.count(old)
        if n == 0 or (count is not None and n != count):
            raise SystemExit(f"mtmd patch: {path}: anchor found {n} times:\n{old}")
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8", newline="\n")


def main():
    root = pathlib.Path(sys.argv[1])
    here = pathlib.Path(__file__).resolve().parent
    vocab = root / "src" / "llama-vocab.cpp"
    if '"qwen4"' not in vocab.read_text(encoding="utf-8"):
        edit(vocab, [('                    tokenizer_pre == "qwen35") {\n',
                      '                    tokenizer_pre == "qwen35" ||\n'
                      '                    tokenizer_pre == "qwen4") {\n')])
    print(f"llama.cpp at {root}: the qwen4 pre-tokenizer known")
    sys.path.insert(0, str(here))
    import ggml_vision_precision
    ggml_vision_precision.main(root)


if __name__ == "__main__":
    main()
