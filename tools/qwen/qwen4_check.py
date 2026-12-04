#!/usr/bin/env python3
"""Read a qwen4exp GGUF's header and say what the `maya` engine's Qwen path would need to run it.

The Qwen path was written for ONE geometry, Qwen3.8-Flash-Next's (n_embd 2560, 48 layers, 512 experts, ...).
Qwen4 35B-A3B is the same `qwen4exp` architecture with other sizes. This script reads the geometry from the
file's metadata, compares it with the one the engine is built for, and checks each layer's tensors against the
manifest of `src/core/layout.cpp`, under the file's OWN geometry. It reads headers only: a few MB per file.

    python tools/qwen/qwen4_check.py <first shard>.gguf [<more shards or the engram file> ...]

Shards of the same model (`-00001-of-00002.gguf`) are found next to the first one when not listed.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile  # noqa: E402

A = "qwen4exp."

# What the engine is built for today (include/strata/core/layout.hpp ModelGeometry, ngram.hpp, cpu/expert.hpp)
BUILT_FOR = {
    "n_embd": 2560, "n_layers": 48, "ssm_k_heads": 16, "ssm_v_heads": 48, "ssm_state": 128, "ssm_d_conv": 4,
    "n_head": 24, "n_head_kv": 2, "head_dim": 256, "idx_q_heads": 4, "idx_key_dim": 128,
    "hc": 4, "hc_lr": 320, "n_expert": 512, "n_expert_used": 10, "n_ff_exp": 640, "n_ff_shexp": 640,
    "ple_head_dim": 160, "ple_ngram": 3, "ple_heads_per_ngram": 8, "ple_conv": 4,
}


def meta(m: dict, key: str, default=None):
    return m.get(A + key, default)


def shards_of(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for p in paths:
        mm = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", p.name)
        if mm:
            for i in range(1, int(mm.group(3)) + 1):
                q = p.with_name(f"{mm.group(1)}-{i:05d}-of-{mm.group(3)}.gguf")
                if q.exists() and q not in out:
                    out.append(q)
        elif p not in out:
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=pathlib.Path)
    a = ap.parse_args()

    files = shards_of(a.files)
    m: dict = {}
    tensors: dict[str, object] = {}
    for f in files:
        g = GGUFFile(f)
        print(f"{f.name}: {len(g.tensors)} tensors, {len(g.metadata)} keys, types {g.by_type()}")
        for k, v in g.metadata.items():
            m.setdefault(k, v)
        for t in g.tensors:
            tensors[t.name] = t

    print("\n== metadata")
    for k in sorted(m):
        if k.startswith("tokenizer.ggml.") and k not in ("tokenizer.ggml.pre", "tokenizer.ggml.model"):
            continue
        v = m[k]
        if isinstance(v, list) and len(v) > 64:
            v = f"[{len(v)} values: {v[:8]} ...]"
        elif isinstance(v, str) and len(v) > 160:
            v = v[:160] + f"... ({len(v)} chars)"
        print(f"  {k} = {v}")

    arch = m.get("general.architecture")
    if arch != "qwen4exp":
        print(f"\nnot a qwen4exp file (architecture '{arch}'): the Qwen path cannot run it")
        return 1

    nextn = int(meta(m, "nextn_predict_layers", 0) or 0)
    n_layers = int(meta(m, "block_count")) - nextn
    n_embd = int(meta(m, "embedding_length"))
    head_kv = meta(m, "attention.head_count_kv")
    if isinstance(head_kv, list):
        head_kv = max(head_kv)

    def shape(name: str):
        t = tensors.get(name)
        return list(t.shape) if t is not None else None

    # the geometry, from metadata where it is there and from tensor shapes where it is not
    geo = {
        "n_embd": n_embd,
        "n_layers": n_layers,
        "ssm_state": meta(m, "ssm.state_size"),
        "ssm_k_heads": meta(m, "ssm.group_count"),
        "ssm_v_heads": meta(m, "ssm.time_step_rank"),
        "ssm_d_conv": meta(m, "ssm.conv_kernel"),
        "n_head": meta(m, "attention.head_count"),
        "n_head_kv": head_kv,
        "head_dim": meta(m, "attention.key_length"),
        "idx_q_heads": meta(m, "attention.indexer.head_count"),
        "idx_key_dim": meta(m, "attention.indexer.key_length"),
        "hc": meta(m, "hyper_connection.count"),
        "hc_lr": meta(m, "hyper_connection.low_rank"),
        "n_expert": meta(m, "expert_count"),
        "n_expert_used": meta(m, "expert_used_count"),
        "n_ff_exp": meta(m, "expert_feed_forward_length"),
        "n_ff_shexp": meta(m, "expert_shared_feed_forward_length"),
        "ple_head_dim": meta(m, "embedding_length_per_layer_input"),
        "ple_ngram": meta(m, "ple.ngram_size"),
        "ple_heads_per_ngram": meta(m, "ple.heads_per_ngram"),
        "ple_conv": meta(m, "ple.conv_kernel"),
    }
    # fill the gaps from shapes (ne0 is the contiguous axis)
    s = shape("blk.0.hc_attn_up.weight")
    if geo["hc_lr"] is None and s:
        geo["hc_lr"] = s[0]
    s = shape("blk.0.ssm_alpha.weight")
    if geo["ssm_v_heads"] is None and s:
        geo["ssm_v_heads"] = s[1]
    s = shape("blk.0.ffn_down_shexp.weight")
    if geo["n_ff_shexp"] is None and s:
        geo["n_ff_shexp"] = s[0]

    print("\n== geometry: the file against what the engine is built for")
    differ = []
    for k, built in BUILT_FOR.items():
        got = geo.get(k)
        mark = "" if got == built else ("   <-- DIFFERENT" if got is not None else "   <-- not in the metadata")
        if got != built:
            differ.append(k)
        print(f"  {k:20s} file {str(got):>10s}   engine {built:>6d}{mark}")

    ple_layers = meta(m, "ple.layers") or meta(m, "ple_layers")
    print(f"  ple layers           {ple_layers} (the engine runs the PLE at layer 1 only)")
    ratios = meta(m, "attention.compress_ratios")
    if ratios:
        full = [i for i, r in enumerate(ratios[:n_layers]) if r]
        every4 = [i for i in range(n_layers) if i % 4 == 3]
        print(f"  full-attention layers {full}" + ("" if full == every4 else "   <-- NOT every 4th: is_qsa_layer() would be wrong"))
    print(f"  tokenizer.ggml.pre    {m.get('tokenizer.ggml.pre')}" +
          ("   <-- 'qwen4': Qwen3.5 pre-tokenizing with ignore_merges, the engine's tokenizer must learn it"
           if m.get("tokenizer.ggml.pre") == "qwen4" else ""))

    # ---- tensor names: the manifest of src/core/layout.cpp, under the FILE's geometry
    g = {k: (int(v) if v is not None else 0) for k, v in geo.items()}
    hc_dim = g["hc"] * n_embd
    conv_ch = 2 * g["ssm_state"] * g["ssm_k_heads"] + g["ssm_state"] * g["ssm_v_heads"]
    vdim = g["ssm_state"] * g["ssm_v_heads"]
    want = [
        ("hc_attn_down.weight", [hc_dim, g["hc_lr"]], "all"), ("hc_attn_up.weight", [g["hc_lr"], hc_dim], "all"),
        ("hc_attn_inject.weight", [hc_dim, g["hc"]], "all"), ("hc_ffn_down.weight", [hc_dim, g["hc_lr"]], "all"),
        ("hc_ffn_up.weight", [g["hc_lr"], hc_dim], "all"), ("hc_ffn_inject.weight", [hc_dim, g["hc"]], "all"),
        ("ffn_gate_inp.weight", [n_embd, g["n_expert"]], "all"),
        ("ffn_gate_shexp.weight", [n_embd, g["n_ff_shexp"]], "all"),
        ("ffn_up_shexp.weight", [n_embd, g["n_ff_shexp"]], "all"),
        ("ffn_down_shexp.weight", [g["n_ff_shexp"], n_embd], "all"),
        ("ffn_gate_exps.weight", [n_embd, g["n_ff_exp"], g["n_expert"]], "all"),
        ("ffn_up_exps.weight", [n_embd, g["n_ff_exp"], g["n_expert"]], "all"),
        ("ffn_down_exps.weight", [g["n_ff_exp"], n_embd, g["n_expert"]], "all"),
        ("attn_qkv.weight", [n_embd, conv_ch], "gdn"), ("attn_gate.weight", [n_embd, vdim], "gdn"),
        ("ssm_out.weight", [vdim, n_embd], "gdn"), ("ssm_alpha.weight", [n_embd, g["ssm_v_heads"]], "gdn"),
        ("ssm_beta.weight", [n_embd, g["ssm_v_heads"]], "gdn"),
        ("attn_q.weight", [n_embd, 2 * g["n_head"] * g["head_dim"]], "qsa"),
        ("attn_k.weight", [n_embd, g["n_head_kv"] * g["head_dim"]], "qsa"),
        ("attn_v.weight", [n_embd, g["n_head_kv"] * g["head_dim"]], "qsa"),
        ("attn_output.weight", [g["n_head"] * g["head_dim"], n_embd], "qsa"),
        ("indexer.q_proj.weight", [n_embd, g["idx_q_heads"] * g["idx_key_dim"]], "qsa"),
        ("indexer.k_proj.weight", [n_embd, g["idx_key_dim"]], "qsa"),
    ]
    print("\n== layer tensors against the engine's manifest (layout.cpp), under the file's geometry")
    problems: dict[str, list[int]] = {}
    for L in range(n_layers):
        qsa = L % 4 == 3
        for suffix, shp, fam in want:
            if (fam == "gdn" and qsa) or (fam == "qsa" and not qsa):
                continue
            s = shape(f"blk.{L}.{suffix}")
            key = f"{suffix}: missing" if s is None else (f"{suffix}: shape {s} (manifest {shp})" if s[:len(shp)] != shp else None)
            if key:
                problems.setdefault(key, []).append(L)
    if not problems:
        print("  every layer has the manifest's tensors with the expected shapes")
    for k, layers in sorted(problems.items()):
        print(f"  {k}  [layers {layers[0]}..{layers[-1]}, {len(layers)}]")

    known = {w[0] for w in want} | {"hc_attn_norm.weight", "hc_ffn_norm.weight", "ffn_gate_inp_shexp.weight",
                                     "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_conv1d.weight",
                                     "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight",
                                     "indexer.k_norm.weight", "attn_norm.weight", "post_attention_norm.weight"}
    extra: dict[str, list] = {}
    for name, t in tensors.items():
        mm = re.match(r"blk\.(\d+)\.(.*)$", name)
        if mm and int(mm.group(1)) < n_layers and mm.group(2) not in known:
            extra.setdefault(mm.group(2), []).append((int(mm.group(1)), list(t.shape), t.type_name))
    print("\n== per-layer tensors the manifest does not name (merged tensors would show up here)")
    for suffix, rows in sorted(extra.items()):
        print(f"  {suffix}: {len(rows)} layers, e.g. blk.{rows[0][0]} {rows[0][1]} {rows[0][2]}")

    print("\n== global and MTP tensors")
    for name, t in sorted(tensors.items()):
        mm = re.match(r"blk\.(\d+)\.", name)
        if mm is None or int(mm.group(1)) >= n_layers:
            print(f"  {name} {list(t.shape)} {t.type_name}")

    print("\n== layer 0 and layer 3, every tensor")
    for L in (0, 3):
        for name, t in sorted(tensors.items()):
            if name.startswith(f"blk.{L}."):
                print(f"  {name} {list(t.shape)} {t.type_name}")

    print(f"\nsummary: {len(differ)} geometry values differ from the engine's ({', '.join(differ) or 'none'}); "
          f"{len(problems)} manifest problems; {len(extra)} unnamed per-layer tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
