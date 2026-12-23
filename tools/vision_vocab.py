"""tools/vision_vocab.py - the vocabulary file mantissa-vision opens in place of a model's own GGUF.

    python tools/vision_vocab.py models/Qwen4-35B-A3B-Gyro-M-fast-00001-of-00002.gguf vision/qwen4-vocab.gguf

mantissa-vision opens the text model vocab-only, but llama.cpp reads the whole tensor directory first and refuses a
type it doesn't know, as the trellis types of AgentionAI's Gyro quants.  This writes the GGUF's metadata as it is - the
architecture, the tokenizer - with no tensors: a few MB.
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
    """`src`'s metadata, byte for byte, in a GGUF without tensors at `dst`."""
    g = g or GGUFFile(src)
    with open(src, "rb") as f:
        head = f.read(g.metadata_end)
    head = head[:8] + struct.pack("<Q", 0) + head[16:]           # (magic, version, tensors, metadata entries)
    head += bytes(-len(head) % g.alignment)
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
    a = ap.parse_args()
    write(a.src, a.dst)
