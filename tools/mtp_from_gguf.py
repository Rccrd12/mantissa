"""tools/mtp_from_gguf.py - the MTP draft layer's runtime files straight from a qwen4exp
GGUF that ships its NextN block (nextn_predict_layers 1: Qwen4-35B-A3B's blk.40): the model's own shard 1, or a
standalone MTP GGUF (llama.cpp's convert_hf_to_gguf.py --mtp: the block under its own number, with a token embedding and
head this does not read - unsloth's MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf, Qwen's 2026-12-07 update of the layer).

    python tools/mtp_from_gguf.py --gguf <model or MTP>.gguf --out <pack>/mtp

The block's tensors are dequantized (gguf-py) and written as the drafter reads them (src/core/mtp.cpp):
  experts.bin   the 256 routed experts as Q2_0 blobs (gate/up rows interleaved, then down; codes, then scales) - the
                drafter's only expert format.  A draft's quality only moves the acceptance rate: every drafted token is
                checked by the model itself, so the answer is the same with or without the drafter.
  dense.bin     the projections as Q8_0, the hyper-connection and router weights as BF16, the norms as F32
  dense.txt     one line per tensor: name kind rows cols offset bytes

The GGUF holds the trunk's norms with the Gemma "+1" already applied (llama.cpp's converter); the NextN block's two
input norms (enorm, hnorm) are taken as stored too (--input-norms-plus-one adds it, for a file that kept the raw
gammas).  eh_proj is [embedding | hidden] along its input (--eh-order hidden-first for the other order).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

HC = 4                                # hyper-connection streams, when the GGUF does not say


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray, h: int, ff: int) -> bytes:
    """The engine's expert blob: gate/up rows interleaved (codes), down codes, then the scales the same way
    (src/kernels/cuda/s2_expert_grouped.cu S2Geo).  gu: (2*ff, h/64*18) Q2_0 rows, gate then up; dn: (h, ff/64*18)."""
    gub = gu.reshape(2 * ff, h // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(h, ff // 64, 18)
    out = b"".join([inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(),
                    dnb[:, :, :2].tobytes()])
    assert len(out) == 3 * (h * ff * 18 // 64), len(out)
    return out


def q2_0(w: np.ndarray) -> np.ndarray:
    """Q2_0 (64-value blocks, grid {-1,0,1,2} x d, the scale chosen per block for the least squared
    error)."""
    x = w.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


def bf16(x: np.ndarray) -> bytes:
    """float32 -> BF16, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's GGUF (the shard holding the NextN block)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eh-order", choices=("emb-first", "hidden-first"), default="emb-first")
    ap.add_argument("--input-norms-plus-one", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    r = gguf.GGUFReader(a.gguf)
    arch = str(bytes(r.fields["general.architecture"].parts[-1]), "utf-8")
    kv = lambda k: int(r.fields[f"{arch}.{k}"].parts[-1][0]) if f"{arch}.{k}" in r.fields else None  # noqa: E731
    nextn, blocks = kv("nextn_predict_layers"), kv("block_count")
    tens = {t.name: t for t in r.tensors}
    # the NextN block: blk.<block_count - nextn_predict_layers> - found by its eh_proj, which only the NextN block has
    # (a standalone MTP GGUF may say other counts, or none)
    found = sorted(int(n.split(".")[1]) for n in tens if re.fullmatch(r"blk\.\d+\.nextn\.eh_proj\.weight", n))
    if arch != "qwen4exp" or not found:
        print(f"{a.gguf}: not a qwen4exp GGUF with a NextN block (architecture {arch}, nextn_predict_layers {nextn})")
        return 2
    b = found[0]
    if blocks and nextn and blocks - nextn != b:
        print(f"note: the NextN block is blk.{b}, not blk.{blocks - nextn} as block_count {blocks} and "
              f"nextn_predict_layers {nextn} say")

    def ne(name: str, i: int) -> int | None:            # (a tensor's size along ggml's dimension i, when it is there)
        t = tens.get(f"blk.{b}.{name}")
        return int(t.shape[i]) if t is not None and len(t.shape) > i else None
    # (the sizes from the metadata, else from the block's own tensors: eh_proj [2H -> H], the experts [H, FF, experts])
    h_ = kv("embedding_length") or ne("nextn.eh_proj.weight", 1)
    ff_ = kv("expert_feed_forward_length") or ne("ffn_gate_exps.weight", 1)
    ne_ = kv("expert_count") or ne("ffn_gate_exps.weight", 2)
    hc_ = kv("hyper_connection.count") or HC
    if not (h_ and ff_ and ne_) or h_ % 64 or ff_ % 64:
        print(f"{a.gguf}: sizes embedding {h_}, expert ff {ff_}, experts {ne_} - not a drafter the engine can run")
        return 2
    if (h_, ff_) not in ((2048, 512), (2560, 640)):
        print(f"{a.gguf}: experts of {h_} x {ff_}: the engine's Q2_0 drafter kernel is 2048x512 (Qwen4-35B-A3B) "
              "and 2560x640 (Qwen3.8-Flash-Next) only")
        return 2
    print(f"NextN block blk.{b}: embedding {h_}, {ne_} experts of {ff_}, hyper-connections {hc_}")

    def raw_f32(name: str) -> np.ndarray:
        t = tens[name]
        return np.asarray(dequantize(np.asarray(t.data), t.tensor_type), dtype=np.float32).reshape(
            [int(x) for x in reversed(t.shape)])

    def f32(name: str) -> np.ndarray:
        full = f"blk.{b}.{name}"
        if full in tens:
            return raw_f32(full)
        # llama.cpp's newer converter merges [down | inject] of a hyper-connection (Qwen4's GGUFs): the inject is
        # the last hc rows
        for part, keep in (("_down.weight", slice(None, -hc_)), ("_inject.weight", slice(-hc_, None))):
            if name.endswith(part):
                merged = f"blk.{b}.{name[:-len(part)]}_down_inject.weight"
                if merged in tens:
                    return raw_f32(merged)[keep]
        raise KeyError(f"{full} is not in {Path(a.gguf).name} (nor merged with its pair)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # ---- the experts: per expert, so the whole block never sits in RAM as float32
    gate_t, up_t, down_t = (tens[f"blk.{b}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
    raw = [np.asarray(t.data) for t in (gate_t, up_t, down_t)]
    said = time.time()
    with open(out / "experts.bin.tmp", "wb") as f:
        for e in range(ne_):
            g = dequantize(raw[0][e], gate_t.tensor_type).reshape(ff_, h_)
            u = dequantize(raw[1][e], up_t.tensor_type).reshape(ff_, h_)
            d = dequantize(raw[2][e], down_t.tensor_type).reshape(h_, ff_)
            gu = q2_0(np.concatenate([g, u], axis=0)).reshape(2 * ff_, h_ // 64 * 18)
            dn = q2_0(d).reshape(h_, ff_ // 64 * 18)
            f.write(blob_of(gu, dn, h_, ff_))
            if e + 1 == ne_ or time.time() - said >= 2:  # ("[done/total] ": the setup's window draws its bar from it)
                said = time.time()
                print(f"[{e + 1}/{ne_}] the MTP drafter's experts ({said - t0:.0f} s)", flush=True)
    (out / "experts.bin.tmp").replace(out / "experts.bin")
    # ---- the rest, by the drafter's names
    eh = f32("nextn.eh_proj.weight")                     # (H, 2H): rows out, columns in
    emb, hid = (eh[:, :h_], eh[:, h_:]) if a.eh_order == "emb-first" else (eh[:, h_:], eh[:, :h_])
    plus = 1.0 if a.input_norms_plus_one else 0.0
    dense = [
        ("fc_embedding.weight", "q8_0", emb), ("fc_hidden.weight", "q8_0", hid),
        ("pre_fc_norm_embedding.weight", "f32", f32("nextn.enorm.weight") + plus),
        ("pre_fc_norm_hidden.weight", "f32", f32("nextn.hnorm.weight") + plus),
        ("self_attn.q_proj.weight", "q8_0", f32("attn_q.weight")),
        ("self_attn.k_proj.weight", "q8_0", f32("attn_k.weight")),
        ("self_attn.v_proj.weight", "q8_0", f32("attn_v.weight")),
        ("self_attn.o_proj.weight", "q8_0", f32("attn_output.weight")),
        ("self_attn.q_norm.weight", "f32", f32("attn_q_norm.weight")),
        ("self_attn.k_norm.weight", "f32", f32("attn_k_norm.weight")),
        ("attn_hyper_connection.hc_norm.weight", "f32", f32("hc_attn_norm.weight")),
        ("attn_hyper_connection.input_mix_weight_down.weight", "bf16", f32("hc_attn_down.weight")),
        ("attn_hyper_connection.input_mix_weight_up.weight", "bf16", f32("hc_attn_up.weight")),
        ("attn_hyper_connection.block_inject_weight.weight", "bf16", f32("hc_attn_inject.weight")),
        ("mlp_hyper_connection.hc_norm.weight", "f32", f32("hc_ffn_norm.weight")),
        ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", f32("hc_ffn_down.weight")),
        ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", f32("hc_ffn_up.weight")),
        ("mlp_hyper_connection.block_inject_weight.weight", "bf16", f32("hc_ffn_inject.weight")),
        ("hyper_connection_mixer.hc_norm.weight", "f32", f32("nextn.hc_head_norm.weight")),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", f32("nextn.hc_head_down.weight")),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", f32("nextn.hc_head_up.weight")),
        ("mlp.gate.weight", "bf16", f32("ffn_gate_inp.weight")),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", f32("ffn_gate_shexp.weight")),
        ("mlp.shared_expert.up_proj.weight", "q8_0", f32("ffn_up_shexp.weight")),
        ("mlp.shared_expert.down_proj.weight", "q8_0", f32("ffn_down_shexp.weight")),
        ("mlp.shared_expert_gate.weight", "bf16", f32("ffn_gate_inp_shexp.weight").reshape(1, -1)),
    ]
    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, x in dense:
            x = np.asarray(x, dtype=np.float32)
            if x.ndim == 1:
                rows, cols = 1, x.size
            else:
                rows, cols = x.shape[0], int(np.prod(x.shape[1:]))
            raw_b = q8_0(x.reshape(rows, cols)) if kind == "q8_0" else bf16(x) if kind == "bf16" else x.tobytes()
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw_b)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw_b)}")
            off += len(raw_b)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"MTP draft layer from blk.{b} of {Path(a.gguf).name}: experts.bin {(out / 'experts.bin').stat().st_size} B, "
          f"dense.bin {off} B, {len(lines)} tensors -> {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
