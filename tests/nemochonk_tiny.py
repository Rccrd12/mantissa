"""tests/nemochonk_tiny.py - a tiny random Mistral 5 Nano as a `nemochonk` GGUF, the layout AtomicChat's
NemoChonk-Nano-95B-A7B-Preview-GGUF has, for holding ref/nemochonk.py (and later the engine's kernels) to llama.cpp
without the real model.

    PYTHONPATH=<llama.cpp>/gguf-py python tests/nemochonk_tiny.py OUT.gguf [--seed 0] [--top-k 64]

8 blocks, 64 wide, the real model's kinds of block: gated DeltaProduct mixers (2 heads, states of 128 x 64, the sizes
llama.cpp requires) and MQA mixers (4 query heads of 32, one KV head, no rope), each followed by an expert
feed-forward, a dense one or none; 8 experts, 2 a token, a latent of 32; three residual streams.  --top-k under the
sequence's length turns the lightning indexer on.  The tokenizer is a placeholder (64 tokens, llama's SPM type): feed
ids.
"""
from __future__ import annotations

import argparse

import numpy as np
import gguf

ARCH = "nemochonk"
#          M E   M -   * E   M E   M     * -   M E   * E
BLOCKS = ["ME", "M-", "*E", "ME", "M", "*-", "ME", "*E"]


def build(path, seed=0, top_k=64, decay_min=-4.0, bias_space="logit", w_norm=True):
    rng = np.random.default_rng(seed)
    E, H, D, V = 64, 4, 32, 64
    G, DS, DV, R, K = 2, 128, 64, 3, 4                  # GDP heads, key and value widths, updates, conv taps
    F, NE, NU, LAT, FE = 48, 8, 2, 32, 32
    IH, ID = 2, 16
    S = 3
    L = len(BLOCKS)
    w = gguf.GGUFWriter(path, ARCH)
    w.add_block_count(L)
    w.add_context_length(256)
    w.add_embedding_length(E)
    w.add_feed_forward_length([F if "-" in b else 0 for b in BLOCKS])
    w.add_head_count(H)
    w.add_head_count_kv([0 if "M" in b else 1 for b in BLOCKS])
    w.add_key_length(D)
    w.add_value_length(D)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_layer_norm_eps(1e-6)
    w.add_expert_count(NE)
    w.add_expert_used_count(NU)
    w.add_expert_shared_count(1)
    w.add_expert_feed_forward_length([FE if "E" in b else 0 for b in BLOCKS])
    w.add_expert_weights_scale(1.5)
    w.add_expert_weights_norm(w_norm)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_moe_latent_size(LAT)
    w.add_indexer_head_count(IH)
    w.add_indexer_key_length(ID)
    w.add_indexer_top_k(top_k)
    w.add_ssm_conv_kernel(K)
    w.add_ssm_group_count(G)
    w.add_ssm_state_size(DS)
    w.add_ssm_time_step_rank(G)
    w.add_ssm_inner_size(G * DV)
    w.add_router_bias_space(bias_space)
    if decay_min:
        w.add_ssm_decay_min(decay_min)
    w.add_hyper_connection_count(S)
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

    def u(name, shape, lo, hi):
        w.add_tensor(name, rng.uniform(lo, hi, shape).astype(np.float32))

    t("token_embd.weight", (V, E), 0.5)
    t("output.weight", (V, E))
    t("output_norm.weight", (E,), 0.1, 1.0)
    u("hc_head_read.weight", (S,), 0.2, 0.9)
    for i, b in enumerate(BLOCKS):
        p = f"blk.{i}."
        t(p + "attn_norm.weight", (E,), 0.1, 1.0)
        u(p + "hc_attn_read.weight", (S,), 0.2, 0.9)
        u(p + "hc_attn_write.weight", (S,), 0.2, 1.8)
        w.add_tensor(p + "hc_attn_mix.weight", np.diag(rng.uniform(0.7, 1.0, S)).astype(np.float32))
        if "M" in b:
            t(p + "attn_q.weight", (G * DS, E))
            t(p + "attn_k.weight", (R * G * DS, E))
            t(p + "attn_v.weight", (R * G * DV, E))
            t(p + "attn_gate.weight", (G * DV, E))
            t(p + "attn_output.weight", (E, G * DV))
            t(p + "ssm_conv1d.weight", (G * (DS + R * (DS + DV)), K), 0.5)
            t(p + "ssm_alpha.weight", (G, E))
            t(p + "ssm_beta.weight", (G * R, E))
            w.add_tensor(p + "ssm_a.weight", -np.exp(rng.uniform(-1.0, 1.0, G)).astype(np.float32))
            t(p + "ssm_dt.bias", (G,), 0.5)
            t(p + "ssm_norm.weight", (G * DV,), 0.1, 1.0)
        else:
            t(p + "attn_q.weight", (H * D, E))
            t(p + "attn_k.weight", (D, E))
            t(p + "attn_v.weight", (D, E))
            t(p + "attn_output.weight", (E, H * D))
            t(p + "indexer.q_norm.weight", (E,), 0.1, 1.0)
            t(p + "indexer.q_norm.bias", (E,), 0.1)
            t(p + "indexer.k_norm.weight", (ID,), 0.1, 1.0)
            t(p + "indexer.k_norm.bias", (ID,), 0.1)
            t(p + "indexer.attn_q_b.weight", (IH * ID, E))
            t(p + "indexer.attn_k.weight", (ID, E))
            t(p + "indexer.proj.weight", (IH, E))
        if len(b) == 1:
            continue
        t(p + "ffn_norm.weight", (E,), 0.1, 1.0)
        u(p + "hc_ffn_read.weight", (S,), 0.2, 0.9)
        u(p + "hc_ffn_write.weight", (S,), 0.2, 1.8)
        w.add_tensor(p + "hc_ffn_mix.weight", np.diag(rng.uniform(0.7, 1.0, S)).astype(np.float32))
        if b[1] == "-":
            t(p + "ffn_up.weight", (F, E), 4.0 / np.sqrt(E))
            t(p + "ffn_down.weight", (E, F))
            continue
        u(p + "hc_moe_read.weight", (S,), 0.2, 0.9)
        t(p + "ffn_pre_exp_norm.weight", (E,), 0.1, 1.0)
        t(p + "ffn_gate_inp.weight", (NE, E), 1.0)
        t(p + "exp_probs_b.bias", (NE,), 0.3)
        t(p + "ffn_latent_down.weight", (LAT, E))
        t(p + "ffn_latent_up.weight", (E, LAT))
        t(p + "ffn_routed_norm.weight", (LAT,), 0.1, 1.0)
        t(p + "ffn_up_exps.weight", (NE, FE, LAT), 4.0 / np.sqrt(LAT))
        t(p + "ffn_down_exps.weight", (NE, LAT, FE))
        t(p + "ffn_up_shexp.weight", (FE, E), 4.0 / np.sqrt(E))
        t(p + "ffn_down_shexp.weight", (E, FE))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=64)
    a = ap.parse_args()
    build(a.out, a.seed, a.top_k)
