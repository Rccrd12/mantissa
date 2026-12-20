"""tools/nemochonk_vision_vocab.py - the vocabulary file mantissa-vision opens beside Mistral 5 Nano's mmproj.

    python tools/nemochonk_vision_vocab.py models/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf models/mistral5-vocab.gguf

mantissa-vision opens the text model vocab-only (llama.cpp's mtmd wants one), and the llama.cpp it is built on may not
know the `nemochonk` architecture or its `tekken-num3` pre-tokenizer: it would refuse the model's own GGUF.  This
writes its vocabulary alone (tokens, types, merges, special ids) as a `llama` GGUF with the `tekken` pre-tokenizer and
no tensors, a few MB.  The encoder never tokenizes text with it (the server does), so the pre-tokenizer's numbers
rule doesn't matter.  The config's "vision" names it as "model".  Needs gguf-py (tools/_paths.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

COPIED = ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.unknown_token_id",
          "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", help="the model's GGUF (the first part of a split one)")
    ap.add_argument("dst")
    a = ap.parse_args(argv)
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf

    r = gguf.GGUFReader(a.src)
    f = r.fields

    def strings(key):
        fl = f[key]
        return [bytes(fl.parts[i]).decode("utf-8") for i in fl.data]

    def ints(key):
        fl = f[key]
        return [int(fl.parts[i][0]) for i in fl.data]

    arch = bytes(f["general.architecture"].parts[-1]).decode()
    if arch != "nemochonk":
        print(f"{a.src}: architecture {arch}, not nemochonk", file=sys.stderr)
        return 1
    tokens = strings("tokenizer.ggml.tokens")
    w = gguf.GGUFWriter(a.dst, "llama")
    w.add_name("Mistral 5 Nano vocabulary (mantissa-vision)")
    w.add_uint32("llama.vocab_size", len(tokens))
    w.add_tokenizer_model(bytes(f["tokenizer.ggml.model"].parts[-1]).decode())
    w.add_tokenizer_pre("tekken")
    w.add_token_list(tokens)
    w.add_token_types(ints("tokenizer.ggml.token_type"))
    if "tokenizer.ggml.scores" in f:
        w.add_token_scores([float(f["tokenizer.ggml.scores"].parts[i][0]) for i in f["tokenizer.ggml.scores"].data])
    if "tokenizer.ggml.merges" in f:
        w.add_token_merges(strings("tokenizer.ggml.merges"))
    for key in COPIED:
        if key not in f:
            continue
        v = f[key].parts[-1][0]
        if key.endswith("_token"):
            w.add_bool(key, bool(v))
        else:
            w.add_uint32(key, int(v))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.close()
    print(f"wrote {a.dst}: {len(tokens)} tokens", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
