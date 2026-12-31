"""tools/vision/mtmd_patch.py - what mantissa-vision needs changed in llama.cpp, at the commit setup pins.

  - Qwen4-35B-A3B: mantissa-vision opens its GGUF vocab-only, and its pre-tokenizer "qwen4" (Qwen3.5's split, which
    tools/strata_tokenizer.py reads as qwen35's) is not known at the pinned commit - it loads as "qwen35";
  - the encoder's float32 sums on NVIDIA GPUs (ggml_vision_precision.py; compiled only into mantissa-vision: the engines'
    ggml is the same code as before);
  - on the CPU, a layer's input is kept within FP16's range (f16_range below; compiled only into mantissa-vision too);
  - Inkling 2's image tower, which the pinned commit doesn't have (mtmd_inkling2v.py).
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


def f16_range(root: pathlib.Path):
    """ggml's CPU matmul turns the F32 input of an F16 weight into FP16, whose largest number is 65504: above it the
    value becomes infinite and its row of the picture NaN, and one such row is enough for an answer about nothing.
    Mistral 5 Nano's encoder works near it in its last block's SwiGLU: 66421 on assets/social-preview.png, up to 61476
    on six smaller pictures.  mantissa-vision takes 65504 there; every value within the range converts to the same bits
    as before."""
    edit(root / "ggml" / "src" / "ggml-cpu" / "ggml-cpu.c", [
        ("void ggml_compute_forward_mul_mat(\n",
         "#ifdef MANTISSA_VISION_F16_RANGE\n"
         "// (Mantissa, tools/vision/mtmd_patch.py: mantissa-vision only) FP16 with the values beyond its range at its largest\n"
         "// number, not infinite: a ViT block's SwiGLU can pass 65504\n"
         "static void mantissa_fp32_to_fp16_in_range(const float * x, ggml_fp16_t * y, int64_t n) {\n"
         "    float t[256];\n"
         "    for (int64_t i = 0; i < n; i += 256) {\n"
         "        const int64_t m = n - i < 256 ? n - i : 256;\n"
         "        for (int64_t j = 0; j < m; ++j) {\n"
         "            const float v = x[i + j];\n"
         "            t[j] = v > 65504.0f ? 65504.0f : v < -65504.0f ? -65504.0f : v;\n"
         "        }\n"
         "        ggml_cpu_fp32_to_fp16(t, y + i, m);\n"
         "    }\n"
         "}\n"
         "#endif // MANTISSA_VISION_F16_RANGE\n\n"
         "void ggml_compute_forward_mul_mat(\n"),
        ("    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;\n",
         "#ifdef MANTISSA_VISION_F16_RANGE\n"
         "    ggml_from_float_t        const from_float           = vec_dot_type == GGML_TYPE_F16\n"
         "        ? (ggml_from_float_t) mantissa_fp32_to_fp16_in_range : type_traits_cpu[vec_dot_type].from_float;\n"
         "#else\n"
         "    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;\n"
         "#endif // MANTISSA_VISION_F16_RANGE\n")])


def main():
    root = pathlib.Path(sys.argv[1])
    here = pathlib.Path(__file__).resolve().parent
    vocab = root / "src" / "llama-vocab.cpp"
    if '"qwen4"' not in vocab.read_text(encoding="utf-8"):
        edit(vocab, [('                    tokenizer_pre == "qwen35") {\n',
                      '                    tokenizer_pre == "qwen35" ||\n'
                      '                    tokenizer_pre == "qwen4") {\n')])
    print(f"llama.cpp at {root}: the qwen4 pre-tokenizer known")
    f16_range(root)
    print(f"llama.cpp at {root}: the CPU's FP16 inputs kept in range (mantissa-vision's MANTISSA_VISION_F16_RANGE)")
    sys.path.insert(0, str(here))
    import mtmd_inkling2v
    print(f"llama.cpp at {root}: Inkling 2's image tower " +
          ("added" if mtmd_inkling2v.patch(root, edit) else "there already"))
    import ggml_vision_precision
    ggml_vision_precision.main(root)


if __name__ == "__main__":
    main()
