"""tests/gemma4_tiny.py - a tiny random Gemma 4 as a `gemma4` GGUF, the layout unsloth's 26B-A4B has, for holding
ref/gemma4.py (and later the engine's kernels) to llama.cpp without the real model.

    PYTHONPATH=<llama.cpp>/gguf-py python tests/gemma4_tiny.py OUT.gguf [--seed 0]

6 layers (sliding but 2 and 5: the real model's 5-and-1 pattern), 64 wide, 4 query heads; sliding layers 2 KV heads of
16 with a window of 5 (a 12-token sequence crosses it), full layers 1 KV head of 32 with no attn_v and rope factors;
a dense MLP beside 8 experts, 2 a token, gate and up fused, a scale an expert on down; the head tied to the
embeddings and softcapped. The tokenizer is a placeholder (64 tokens, llama's SPM type): feed ids.
"""
from __future__ import annotations

import argparse

import numpy as np
import gguf

ARCH = "gemma4"


def build(path, seed=0):
    rng = np.random.default_rng(seed)
    E, L, H, V = 64, 6, 4, 64
    swa = [True, True, False, True, True, False]
    kv = [2 if s else 1 for s in swa]
    Dsw, Dfu = 16, 32
    F, NE, NU, FE = 48, 8, 2, 16
    w = gguf.GGUFWriter(path, ARCH)
    w.add_block_count(L)
    w.add_context_length(256)
    w.add_embedding_length(E)
    w.add_feed_forward_length(F)
    w.add_head_count(H)
    w.add_head_count_kv(kv)
    w.add_rope_freq_base(1e6)
    w.add_float32(f"{ARCH}.rope.freq_base_swa", 1e4)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(NE)
    w.add_expert_used_count(NU)
    w.add_key_length(Dfu)
    w.add_value_length(Dfu)
    w.add_float32(f"{ARCH}.final_logit_softcapping", 30.0)
    w.add_sliding_window(5)
    w.add_uint32(f"{ARCH}.attention.shared_kv_layers", 0)
    w.add_uint32(f"{ARCH}.embedding_length_per_layer_input", 0)
    w.add_array(f"{ARCH}.attention.sliding_window_pattern", swa)
    w.add_uint32(f"{ARCH}.attention.key_length_swa", Dsw)
    w.add_uint32(f"{ARCH}.attention.value_length_swa", Dsw)
    w.add_uint32(f"{ARCH}.expert_feed_forward_length", FE)
    w.add_rope_dimension_count(Dfu)
    w.add_uint32(f"{ARCH}.rope.dimension_count_swa", Dsw)
    # a placeholder SPM vocabulary: the test feeds ids
    w.add_tokenizer_model("llama")
    toks = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(V - 3)]
    w.add_token_list(toks)
    w.add_token_scores([0.0] * V)
    w.add_token_types([2, 3, 3] + [1] * (V - 3))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def t(name, shape, scale=None, base=0.0):
        """shape in numpy order (GGUF's reversed); weights ~ N(base, scale)"""
        s = scale if scale is not None else 1.0 / np.sqrt(shape[-1])
        w.add_tensor(name, (base + s * rng.standard_normal(shape)).astype(np.float32))

    t("token_embd.weight", (V, E), 0.5)
    t("output_norm.weight", (E,), 0.1, 1.0)
    w.add_tensor("rope_freqs.weight", np.concatenate([np.ones(Dfu // 4), np.full(Dfu // 4, 1e30)]).astype(np.float32))
    for i in range(L):
        D = Dsw if swa[i] else Dfu
        p = f"blk.{i}."
        t(p + "attn_norm.weight", (E,), 0.1, 1.0)
        t(p + "attn_q.weight", (H * D, E))
        t(p + "attn_k.weight", (kv[i] * D, E))
        if swa[i]:
            t(p + "attn_v.weight", (kv[i] * D, E))
        t(p + "attn_output.weight", (E, H * D))
        t(p + "attn_q_norm.weight", (D,), 0.1, 1.0)
        t(p + "attn_k_norm.weight", (D,), 0.1, 1.0)
        t(p + "post_attention_norm.weight", (E,), 0.1, 1.0)
        t(p + "ffn_norm.weight", (E,), 0.1, 1.0)
        t(p + "ffn_gate.weight", (F, E))
        t(p + "ffn_up.weight", (F, E))
        t(p + "ffn_down.weight", (E, F))
        t(p + "post_ffw_norm.weight", (E,), 0.1, 1.0)
        t(p + "post_ffw_norm_1.weight", (E,), 0.1, 1.0)
        t(p + "post_ffw_norm_2.weight", (E,), 0.1, 1.0)
        t(p + "pre_ffw_norm_2.weight", (E,), 0.1, 1.0)
        t(p + "ffn_gate_inp.weight", (NE, E), 1.0)
        t(p + "ffn_gate_inp.scale", (E,), 0.1, 1.0)
        t(p + "ffn_gate_up_exps.weight", (NE, 2 * FE, E))
        t(p + "ffn_down_exps.weight", (NE, E, FE))
        t(p + "ffn_down_exps.scale", (NE,), 0.2, 1.0)
        t(p + "layer_output_scale.weight", (1,), 0.1, 0.8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.out, a.seed)
