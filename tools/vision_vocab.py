"""tools/vision_vocab.py - the vocabulary file mantissa-vision opens in place of a model's own GGUF.

    python tools/vision_vocab.py models/Qwen4-35B-A3B-Gyro-M-fast-00001-of-00002.gguf vision/qwen4-vocab.gguf

mantissa-vision opens the text model vocab-only, but llama.cpp reads the whole tensor directory first and refuses a
type it doesn't know, as the trellis types of AgentionAI's Gyro quants.  This writes the GGUF's metadata as it is - the
architecture, the tokenizer - with no tensors: a few MB.

    python tools/vision_vocab.py --as-llama gpt-4o models/Inkling-2-Mini-UD-Q4_K_XL.gguf vision/inkling2-vocab.gguf

It refuses an architecture and a pre-tokenizer it doesn't know too, as Inkling 2's: then the vocabulary goes under the
`llama` architecture with a pre-tokenizer it has.  The encoder never tokenizes text with it (the server does).
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_reader import GGUFFile   # noqa: E402

UNREAD = ("TQ2_T", "TQK4", "TQK5", "TQK6", "TQK7", "TQP5", "TQP6", "TQP7")   # (types llama.cpp doesn't have)


def write(src: Path, dst: Path, g: GGUFFile | None = None) -> None:
    """`src`'s metadata, byte for byte, in a GGUF without tensors at `dst` - but for how many parts it is split in: this
    one is whole, and llama.cpp would look for the others beside it."""
    g = g or GGUFFile(src)
    with open(src, "rb") as f:
        head = f.read(g.metadata_end)
    head = head[:8] + struct.pack("<Q", 0) + head[16:]           # (magic, version, tensors, metadata entries)
    count = struct.pack("<Q", 11) + b"split.count" + struct.pack("<I", 2)   # (a uint16)
    at = head.find(count) + len(count)
    if at >= len(count):
        head = head[:at] + struct.pack("<H", 1) + head[at + 2:]
    head += bytes(-len(head) % g.alignment)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    part.write_bytes(head)
    os.replace(part, dst)


def _entry(key: str, text: str) -> bytes:
    """A string entry of a GGUF's metadata."""
    k, v = key.encode(), text.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v


def write_as_llama(src: Path, dst: Path, pre: str) -> None:
    """`src`'s vocabulary (its tokenizer.ggml entries, byte for byte) as a `llama` GGUF without tensors at `dst`, its
    pre-tokenizer `pre`: for a model whose architecture the encoder's llama.cpp doesn't know."""
    g = GGUFFile.__new__(GGUFFile)                               # (its readers alone, to walk the entries)
    g.path = Path(src)
    out, n_tokens = [], 0
    with open(src, "rb") as f:
        magic, version, _, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"{g.path.name}: not a GGUF v3 file")
        for _ in range(n_kv):
            at = f.tell()
            key = g._str(f)
            value = g._value(f)
            if not key.startswith("tokenizer.ggml.") or key == "tokenizer.ggml.pre":
                continue
            if key == "tokenizer.ggml.tokens":
                n_tokens = len(value)
            end = f.tell()
            f.seek(at)
            out.append(f.read(end - at))
    if not n_tokens:
        raise ValueError(f"{g.path.name}: no vocabulary in it")
    size = b"llama.vocab_size"
    out = [_entry("general.architecture", "llama"), _entry("general.name", f"{g.path.stem} vocabulary (mantissa-vision)"),
           struct.pack("<Q", len(size)) + size + struct.pack("<II", 4, n_tokens), _entry("tokenizer.ggml.pre", pre), *out]
    head = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(out)) + b"".join(out)
    head += bytes(-len(head) % 32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    part.write_bytes(head)
    os.replace(part, dst)


def text_model(gguf: Path, vocab: Path) -> Path:
    """The file mantissa-vision opens as the text model: `gguf`, or `vocab` written from it when it holds a type
    llama.cpp can't read."""
    if not gguf.is_file():
        return gguf
    g = GGUFFile(gguf)
    if not any(t.type_name in UNREAD for t in g.tensors):
        return gguf
    write(gguf, vocab, g)
    return vocab


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path, help="the model's GGUF (the first part of a split one)")
    ap.add_argument("dst", type=Path)
    ap.add_argument("--as-llama", metavar="PRE", help="the vocabulary alone, as a llama GGUF with this pre-tokenizer")
    a = ap.parse_args()
    write_as_llama(a.src, a.dst, a.as_llama) if a.as_llama else write(a.src, a.dst)
