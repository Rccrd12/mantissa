#!/usr/bin/env python3
"""The list of experts Mistral 5 Nano starts from on a PC that has none of its own yet (serve/server.py: START_EXPERTS),
from one mantissa-nemochonk wrote (NEMO_PICKS) while it read or answered test texts: never from a user's conversations.

    python tools/nemochonk_picks.py picks.bin serve/mistral5-experts.bin

Of every layer it keeps the order in four steps, the 48 most picked experts, the next 48, the next 288 and the rest, each
with its step's mean count: enough to fill the cache at the first start, and little of any one text.  The counts are brought
to 2,048 tokens' worth, so a PC's own conversations soon weigh more.  The format, NPK2: the magic, the layers, the experts of
each, then a count for each."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

PICKED = 10 * 2048   # (experts a token, tokens)
STEPS = (48, 48, 288, 128)


def start_list(data: bytes) -> bytes:
    magic, layers, experts = struct.unpack("<4s2I", data[:12])
    if magic != b"NPK2" or experts != sum(STEPS) or len(data) != 12 + layers * experts * 4:
        raise ValueError("not a list of picked experts")
    n = struct.unpack(f"<{layers * experts}I", data[12:])
    order = {}
    for i in range(layers):
        layer = n[i * experts:(i + 1) * experts]
        if sum(layer):
            order[i] = sorted(range(experts), key=lambda e: (-layer[e], e))
    out, at = [0] * (layers * experts), 0
    for size in STEPS:
        share = sum(n[i * experts + e] / sum(n[i * experts:(i + 1) * experts]) for i, o in order.items() for e in o[at:at + size])
        for i, o in order.items():
            for e in o[at:at + size]:
                out[i * experts + e] = round(PICKED * share / len(order) / size)
        at += size
    return data[:12] + struct.pack(f"<{len(out)}I", *out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    Path(sys.argv[2]).write_bytes(start_list(Path(sys.argv[1]).read_bytes()))
