"""ref/nemochonk.py - Mistral 5 Nano's (mistralai/NemoChonk-Nano-95B-A7B-Preview) reference forward pass over a
`nemochonk` GGUF, one op at a time: the specification a NemoChonk engine's kernels are parity-tested against.

The definition is llama.cpp's (src/models/nemochonk.cpp of ggml-org/llama.cpp PR 35028 at 56489a5, the graph
AtomicChat's GGUFs were made for), read op for op; tests/nemochonk_ref_test.py holds this file to llama.cpp's own
logits on a tiny random model (tests/nemochonk_tiny.py), tests/nemochonk_ref_check.py on the real one.

    python ref/nemochonk.py MODEL.gguf --tokens 1,2,3 [--dump-dir DIR] [--logits OUT.npy]

Conventions as ref/gemma4.py's: weights from ref/load.py as (out, in), y = x @ W.T; activations (tokens, features);
float64 but the head; teacher-forced over the whole sequence.  Text only: no vision, no MTP block.

The model (Nano: 3072 wide, 44 blocks; a block is a mixer, then a feed-forward or none):
  streams  = 3 copies of token_embd[t]                       the wide residual: 3 streams of n_embd
  read(w, norm)   = rms(sum_s w_s streams_s, norm)           (w is sigmoid(read_logit), folded in by the converter)
  write(mix, w, u): streams_s = sum_k mix_sk streams_k + w_s u   (mix is diagonal, the retention)
  per block L:
    x        = read(hc_attn_read, attn_norm)
    shortcut = read(hc_moe_read, ffn_pre_exp_norm)           an expert block's router input, read BEFORE the mixer
    mixer    = GDP(x) on a linear block (attn_qkv-less: attn_q / attn_k / attn_v, ssm_*), else MQA(x)
    write(hc_attn_mix, hc_attn_write, mixer)
    y        = read(hc_ffn_read, ffn_norm)
    ffn      = moe(y, shortcut) or dense(y);  write(hc_ffn_mix, hc_ffn_write, ffn)
  logits = read(hc_head_read, output_norm) output^T

  MQA: q (16 heads of 256), one K/V head of 256, no rope, scale 1/16, causal; beyond indexer.top_k keys, only the
       top_k keys the lightning indexer scores highest: score_s = sum_h relu(qi_h . ki_s) w_h / sqrt(dim heads),
       qi = attn_q_b(layernorm(x, indexer.q_norm)), ki = layernorm(indexer.attn_k x, indexer.k_norm), w = proj x
  GDP: gated DeltaProduct, 3 Householder updates a token: conv (4 taps, causal) and silu over [q | k x3 | v x3]; q, k
       L2-normed per head of 128; v 64 a head; beta = sigmoid(ssm_beta x) per update; g = softplus(ssm_alpha x +
       ssm_dt.b) ssm_a (clamped below at ssm.decay_min) decays the state once, before the first update; then per
       update: S += k (beta (v - S^T k))^T; the output S^T q / sqrt(128) after the last one, times silu(attn_gate x),
       rms per head, ssm_norm, attn_output
  dense: down(relu2(up y));  relu2(x) = relu(16 tanh(x / 16))^2
  moe:  router logits = ffn_gate_inp(shortcut); probs = sigmoid; pick the top n_used of logits + bias (bias space
        "logit") or probs + bias ("score"); weights = their probs (renormalized when expert_weights_norm) times
        expert_weights_scale; latent = ffn_latent_down(shortcut) (768);
        out = shared(y) + ffn_latent_up(rms(sum_e w_e down_e(relu2(up_e latent)), ffn_routed_norm))
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ref.load import Gguf  # noqa: E402

DT = np.float64
RELU_CLAMP = 16.0      # squared_relu_tanh_clamp_scale (llama.cpp hard-codes it: the converter refuses any other)
HOUSEHOLDER = 3        # gdp.num_householder (the same)


def relu2(x):
    return np.maximum(RELU_CLAMP * np.tanh(x / RELU_CLAMP), 0.0) ** 2


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Config:
    def __init__(self, m: dict):
        a = m["general.architecture"]
        if a != "nemochonk":
            raise ValueError(f"architecture {a!r}: this reference is nemochonk's")

        def k(name, default=None):
            v = m.get(f"{a}.{name}", default)
            if v is None:
                raise KeyError(f"{a}.{name}")
            return v

        def per_layer(v, n):
            return [int(x) for x in v] if isinstance(v, (list, tuple)) else [int(v)] * n

        self.n_embd = int(k("embedding_length"))
        self.n_nextn = int(k("nextn_predict_layers", 0))
        self.n_layers = int(k("block_count")) - self.n_nextn
        self.n_head = int(k("attention.head_count"))
        self.n_head_kv = per_layer(k("attention.head_count_kv"), self.n_layers + self.n_nextn)
        self.head = int(k("attention.key_length"))
        self.eps = float(k("attention.layer_norm_rms_epsilon"))
        self.ln_eps = float(k("attention.layer_norm_epsilon"))
        self.idx_heads = int(k("attention.indexer.head_count"))
        self.idx_dim = int(k("attention.indexer.key_length"))
        self.idx_top_k = int(k("attention.indexer.top_k"))
        self.d_conv = int(k("ssm.conv_kernel"))
        self.d_state = int(k("ssm.state_size"))
        self.n_group = int(k("ssm.group_count"))
        self.d_inner = int(k("ssm.inner_size"))
        self.decay_min = float(k("ssm.decay_min", 0.0))
        self.n_stream = int(k("hyper_connection.count"))
        self.latent = int(k("moe_latent_size"))
        self.n_expert = int(k("expert_count"))
        self.n_used = int(k("expert_used_count"))
        self.w_scale = float(k("expert_weights_scale", 1.0))
        self.w_norm = bool(k("expert_weights_norm", False))
        self.bias_on_logits = str(k("router_bias_space")) == "logit"
        if int(k("expert_gating_func")) != 2:
            raise ValueError("NemoChonk routes with a sigmoid (expert_gating_func 2)")
        if self.d_inner % self.n_group or self.n_stream < 1:
            raise ValueError("unsupported NemoChonk sizes")
        self.d_v = self.d_inner // self.n_group      # 64 a head

    def recurrent(self, L):
        return self.n_head_kv[L] == 0


class Ref:
    def __init__(self, path, dump=None):
        self.g = Gguf(path)
        self.c = Config(self.g.g.metadata)
        self.dump = dump
        self.cache = {}

    def has(self, name):
        return name in self.g._by_name

    def w(self, name, dt=DT):
        if name not in self.cache:
            self.cache[name] = np.asarray(self.g.tensor(name), dtype=dt)
        return self.cache[name]

    def drop(self, prefix):
        for key in [key for key in self.cache if key.startswith(prefix)]:
            del self.cache[key]

    def cb(self, name, t):
        if self.dump is not None:
            self.dump[name] = np.asarray(t, dtype=np.float32).copy()
        return t

    def rms(self, x, w=None, eps=None):
        eps = self.c.eps if eps is None else eps
        y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return y if w is None else y * w

    def layernorm(self, x, w, b):
        mu = x.mean(-1, keepdims=True)
        d = x - mu
        return d / np.sqrt(np.mean(d * d, axis=-1, keepdims=True) + self.c.ln_eps) * w + b

    @staticmethod
    def l2(x, eps=1e-6):
        return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)

    # ---- the wide residual
    def read(self, streams, w, norm):
        return self.rms(np.tensordot(w, streams, axes=(0, 0)), norm)        # streams (S, T, n_embd)

    @staticmethod
    def write(streams, mix, w, u):
        return np.tensordot(mix, streams, axes=(1, 0)) + w[:, None, None] * u[None]

    # ---- MQA with the lightning indexer
    def indexer_keep(self, L, x, pos):
        """(T, T) bool: the keys each query attends to.  Every causal key up to indexer.top_k of them, then the top_k
        the indexer scores highest (llama.cpp: build_indexer_mask, only when the cache holds more than top_k)."""
        c = self.c
        p = f"blk.{L}.indexer."
        T = x.shape[0]
        pos = np.asarray(pos)
        causal = pos[None, :] <= pos[:, None]
        if T <= c.idx_top_k:
            return causal
        ki = self.layernorm(x @ self.w(p + "attn_k.weight").T, self.w(p + "k_norm.weight"), self.w(p + "k_norm.bias"))
        qi = self.layernorm(x, self.w(p + "q_norm.weight"), self.w(p + "q_norm.bias")) @ self.w(p + "attn_q_b.weight").T
        qi = qi.reshape(T, c.idx_heads, c.idx_dim)
        wt = (x @ self.w(p + "proj.weight").T) / math.sqrt(c.idx_dim * c.idx_heads)        # (T, heads)
        score = np.einsum("thd,sd->ths", qi, ki)
        score = np.einsum("ths,th->ts", np.maximum(score, 0.0), wt)
        score = np.where(causal, score, -np.inf)
        keep = np.zeros_like(causal)
        for t in range(T):
            n = int(causal[t].sum())
            if n <= c.idx_top_k:
                keep[t] = causal[t]
            else:
                keep[t, np.argsort(-score[t], kind="stable")[:c.idx_top_k]] = True
        return self.cb(f"blk.{L}.indexer_keep", keep)

    def mqa(self, L, x, pos):
        c = self.c
        p = f"blk.{L}."
        T, D = x.shape[0], c.head
        q = (x @ self.w(p + "attn_q.weight").T).reshape(T, c.n_head, D)
        k = x @ self.w(p + "attn_k.weight").T                                   # one KV head
        v = x @ self.w(p + "attn_v.weight").T
        keep = self.indexer_keep(L, x, pos)
        s = np.einsum("thd,sd->hts", q, k) / math.sqrt(D)
        s = np.where(keep[None], s, -np.inf)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        out = np.einsum("hts,sd->thd", e / e.sum(-1, keepdims=True), v).reshape(T, c.n_head * D)
        self.cb(p + "attn", out)
        return out @ self.w(p + "attn_output.weight").T

    # ---- gated DeltaProduct
    def gdp(self, L, x):
        c = self.c
        p = f"blk.{L}."
        T = x.shape[0]
        H, d, dv, r = c.n_group, c.d_state, c.d_v, HOUSEHOLDER
        qkv = np.concatenate([x @ self.w(p + "attn_q.weight").T, x @ self.w(p + "attn_k.weight").T,
                              x @ self.w(p + "attn_v.weight").T], axis=-1)        # (T, H d (1 + r) + r H dv)
        cw = self.w(p + "ssm_conv1d.weight")                                       # (channels, d_conv)
        pad = np.concatenate([np.zeros((c.d_conv - 1, qkv.shape[1]), dtype=DT), qkv])
        conv = sum(pad[j:j + T] * cw[:, j] for j in range(c.d_conv))
        mixed = conv * sigmoid(conv)
        q = self.l2(mixed[:, :H * d].reshape(T, H, d))
        k = self.l2(mixed[:, H * d:H * d * (1 + r)].reshape(T, r, H, d))
        v = mixed[:, H * d * (1 + r):].reshape(T, r, H, dv)
        beta = sigmoid(x @ self.w(p + "ssm_beta.weight").T).reshape(T, r, H)
        g = softplus(x @ self.w(p + "ssm_alpha.weight").T + self.w(p + "ssm_dt.bias")) * self.w(p + "ssm_a.weight" if self.has(p + "ssm_a.weight") else p + "ssm_a")
        if c.decay_min < 0:
            g = np.clip(g, c.decay_min, 0.0)
        S = np.zeros((H, d, dv), dtype=DT)                                         # S[h] (key dim, value dim)
        out = np.empty((T, H, dv), dtype=DT)
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            for i in range(r):
                kk = k[t, i]                                                       # (H, d)
                delta = (v[t, i] - np.einsum("hkv,hk->hv", S, kk)) * beta[t, i][:, None]
                S = S + kk[:, :, None] * delta[:, None, :]
            out[t] = np.einsum("hkv,hk->hv", S, q[t]) / math.sqrt(d)
        self.cb(p + "gdp_core", out)
        o = out.reshape(T, H * dv) * (lambda z: z * sigmoid(z))(x @ self.w(p + "attn_gate.weight").T)
        o = self.rms(o.reshape(T, H, dv)).reshape(T, H * dv) * self.w(p + "ssm_norm.weight")
        return o @ self.w(p + "attn_output.weight").T

    # ---- feed-forwards
    def dense(self, L, y):
        p = f"blk.{L}."
        return relu2(y @ self.w(p + "ffn_up.weight").T) @ self.w(p + "ffn_down.weight").T

    def moe(self, L, y, shortcut):
        c = self.c
        p = f"blk.{L}."
        logits = shortcut @ self.w(p + "ffn_gate_inp.weight").T                 # (T, n_expert)
        probs = sigmoid(logits)
        sel = (logits if c.bias_on_logits else probs) + self.w(p + "exp_probs_b.bias")
        picks = np.argsort(-sel, axis=-1, kind="stable")[:, :c.n_used]
        wts = np.take_along_axis(probs, picks, -1)
        if c.w_norm:
            wts = wts / np.maximum(wts.sum(-1, keepdims=True), 6.103515625e-5)
        wts = wts * c.w_scale
        self.cb(p + "picks", picks.astype(np.float32))
        self.cb(p + "weights", wts)
        lat = shortcut @ self.w(p + "ffn_latent_down.weight").T                  # (T, latent)
        acc = np.zeros_like(lat)
        for e in np.unique(picks):
            rows, slot = np.nonzero(picks == e)
            up = np.asarray(self.g.expert(p + "ffn_up_exps.weight", int(e)), dtype=DT)      # (f, latent)
            dn = np.asarray(self.g.expert(p + "ffn_down_exps.weight", int(e)), dtype=DT)    # (latent, f)
            acc[rows] += wts[rows, slot][:, None] * (relu2(lat[rows] @ up.T) @ dn.T)
        routed = self.rms(acc, self.w(p + "ffn_routed_norm.weight")) @ self.w(p + "ffn_latent_up.weight").T
        shared = relu2(y @ self.w(p + "ffn_up_shexp.weight").T) @ self.w(p + "ffn_down_shexp.weight").T
        return self.cb(p + "moe", shared + routed)

    def layer(self, L, streams, pos):
        c = self.c
        p = f"blk.{L}."
        x = self.cb(p + "attn_norm", self.read(streams, self.w(p + "hc_attn_read.weight"), self.w(p + "attn_norm.weight")))
        moe = self.has(p + "ffn_up_exps.weight")
        shortcut = self.read(streams, self.w(p + "hc_moe_read.weight"), self.w(p + "ffn_pre_exp_norm.weight")) if moe else None
        mix = self.gdp(L, x) if c.recurrent(L) else self.mqa(L, x, pos)
        streams = self.write(streams, self.w(p + "hc_attn_mix.weight"), self.w(p + "hc_attn_write.weight"), mix)
        if self.has(p + "ffn_norm.weight"):
            y = self.read(streams, self.w(p + "hc_ffn_read.weight"), self.w(p + "ffn_norm.weight"))
            f = self.moe(L, y, shortcut) if moe else self.dense(L, y)
            streams = self.write(streams, self.w(p + "hc_ffn_mix.weight"), self.w(p + "hc_ffn_write.weight"), f)
        self.drop(p)
        return self.cb(p + "out", streams)

    def forward(self, tokens, pos=None):
        c = self.c
        tokens = list(tokens)
        pos = list(range(len(tokens))) if pos is None else list(pos)
        e = np.asarray(self.g.rows("token_embd.weight", tokens), dtype=DT)
        streams = np.repeat(e[None], c.n_stream, axis=0)
        for L in range(c.n_layers):
            streams = self.layer(L, streams, pos)
        h = self.read(streams, self.w("hc_head_read.weight"), self.w("output_norm.weight")).astype(np.float32)
        logits = (h @ self.w("output.weight", np.float32).T).astype(DT)
        return self.cb("logits", logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--tokens", required=True, help="comma or space separated ids, or @FILE (llama_logits' .tokens)")
    ap.add_argument("--dump-dir", default="")
    ap.add_argument("--logits", default="", help="write the logits (float32, tokens x vocab) here (.npy)")
    a = ap.parse_args()
    if a.tokens.startswith("@"):
        tokens = [int(t) for t in pathlib.Path(a.tokens[1:]).read_text().split()]
    else:
        tokens = [int(t) for t in a.tokens.replace(",", " ").split()]
    dump = {} if a.dump_dir else None
    r = Ref(a.gguf, dump)
    lg = r.forward(tokens)
    print("top-1:", lg.argmax(-1).tolist())
    if a.logits:
        np.save(a.logits, lg.astype(np.float32))
    if dump is not None:
        out = pathlib.Path(a.dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        for k, v in dump.items():
            np.save(out / f"{k}.npy", v)
        print(f"{len(dump)} seams -> {out}")


if __name__ == "__main__":
    main()
