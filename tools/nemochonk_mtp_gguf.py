"""Mistral 5 Nano's MTP head, from the original checkpoint's mtp_* tensors, into a GGUF mantissa-nemochonk reads.

    python tools/nemochonk_mtp_gguf.py mtp.safetensors mtp.gguf [--block 40]

The input is a safetensors file holding the checkpoint's `mtp_*` tensors (the GGUF quants leave them out). The names
are llama.cpp's for the same head (convert_hf_to_gguf.py --mtp, conversion/nemochonk.py): the layer under
`blk.<block>.` like a main attention + MoE block, and `blk.<block>.nextn.{eh_proj,enorm,hnorm,shared_head_norm}`.
As there, a BF16 weight's `qscale_weight` is left out (the BF16 values are the weights) and the routed experts' MXFP4
packs are moved into ggml's block_mxfp4 without changing a bit. Projections go to Q8_0; norms, the router and its
biases stay F32.  Needs numpy and gguf-py.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys

import numpy as np
import gguf

N_EXPERT = 512


class Safetensors:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.hdr.pop("__metadata__", None)
        self.base = 8 + n

    def raw(self, name):
        t = self.hdr[name]
        a, b = t["data_offsets"]
        self.f.seek(self.base + a)
        return self.f.read(b - a), t["dtype"], t["shape"]

    def f32(self, name):
        data, dt, shape = self.raw(name)
        if dt == "BF16":
            u = np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        if dt == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"{name}: {dt}")

    def u8(self, name):
        data, dt, shape = self.raw(name)
        if dt != "U8":
            raise ValueError(f"{name}: {dt}, U8 expected")
        return np.frombuffer(data, dtype=np.uint8).reshape(shape)


def repack_mxfp4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """packed [rows, cols/2] (element 2i low nibble, 2i+1 high), scale [rows, cols/32] E8M0 -> [rows, cols/32 * 17]
    ggml block_mxfp4: the scale byte, then byte j = element j (low nibble) | element j + 16 (high nibble)."""
    rows, half = packed.shape
    nb = half * 2 // 32
    codes = np.empty((rows, nb, 32), dtype=np.uint8)
    p = packed.reshape(rows, nb, 16)
    codes[:, :, 0::2] = p & 0x0F
    codes[:, :, 1::2] = p >> 4
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scale
    out[:, :, 1:] = codes[:, :, :16] | (codes[:, :, 16:] << 4)
    return out.reshape(rows, nb * 17)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--block", type=int, default=40, help="the main model's block count: the MTP block's index")
    a = ap.parse_args(argv)
    st = Safetensors(a.src)
    b = f"blk.{a.block}."
    w = gguf.GGUFWriter(a.dst, "nemochonk")
    w.add_block_count(a.block + 1)
    w.add_uint32("nemochonk.nextn_predict_layers", 1)
    w.add_string("general.name", "Mistral 5 Nano MTP head")

    def f32(name, src):
        w.add_tensor(name, np.ascontiguousarray(st.f32(src), dtype=np.float32))

    def q8(name, src):
        x = np.ascontiguousarray(st.f32(src), dtype=np.float32)
        w.add_tensor(name, gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0),
                     raw_dtype=gguf.GGMLQuantizationType.Q8_0)   # (the byte shape: gguf-py works out the values')

    m = "mtp_layers.0."
    for name, src in [("nextn.enorm.weight", "mtp_norm_e.weight"), ("nextn.hnorm.weight", "mtp_norm_h.weight"),
                      ("nextn.shared_head_norm.weight", "mtp_norm.weight"),
                      ("attn_norm.weight", m + "attention_norm.weight"), ("ffn_norm.weight", m + "ffn_norm.weight"),
                      ("ffn_pre_exp_norm.weight", m + "shortcut_moe_pre_norm.weight"),
                      ("ffn_routed_norm.weight", m + "routed_expert_norm.weight"),
                      ("indexer.q_norm.weight", m + "attention.indexer.q_input_norm.weight"),
                      ("indexer.q_norm.bias", m + "attention.indexer.q_input_norm.bias"),
                      ("indexer.k_norm.weight", m + "attention.indexer.k_norm.weight"),
                      ("indexer.k_norm.bias", m + "attention.indexer.k_norm.bias"),
                      ("ffn_gate_inp.weight", m + "gate.weight"), ("exp_probs_b.bias", m + "router_biases")]:
        f32(b + name, src)
    for name, src in [("nextn.eh_proj.weight", "mtp_linear.weight"),
                      ("attn_q.weight", m + "attention.wq.weight"), ("attn_k.weight", m + "attention.wk.weight"),
                      ("attn_v.weight", m + "attention.wv.weight"), ("attn_output.weight", m + "attention.wo.weight"),
                      ("indexer.attn_q_b.weight", m + "attention.indexer.wq_b.weight"),
                      ("indexer.attn_k.weight", m + "attention.indexer.wk.weight"),
                      ("indexer.proj.weight", m + "attention.indexer.weights_proj.weight"),
                      ("ffn_latent_down.weight", m + "routed_expert_down_proj.weight"),
                      ("ffn_latent_up.weight", m + "routed_expert_up_proj.weight"),
                      ("ffn_up_shexp.weight", m + "shared_experts.w1.weight"),
                      ("ffn_down_shexp.weight", m + "shared_experts.w2.weight")]:
        q8(b + name, src)
    for gname, proj in [("ffn_up_exps.weight", "w1"), ("ffn_down_exps.weight", "w2")]:
        parts = [repack_mxfp4(st.u8(f"{m}experts.{e}.{proj}.weight"), st.u8(f"{m}experts.{e}.{proj}.weight_scale"))
                 for e in range(N_EXPERT)]
        w.add_tensor(b + gname, np.stack(parts), raw_dtype=gguf.GGMLQuantizationType.MXFP4)   # [expert, rows, bytes]
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.dst}", file=sys.stderr)


if __name__ == "__main__":
    main()
