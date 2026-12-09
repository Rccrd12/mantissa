"""ref/gemma4.py - Gemma 4's (google/gemma-4-26B-A4B-it and its family) reference forward pass over a `gemma4` GGUF,
one op at a time: the specification a Gemma 4 engine's kernels are parity-tested against.

The definition is llama.cpp's (src/models/gemma4.cpp at 0a59041a, the graph unsloth's GGUFs are made for), read
op for op; tests/gemma4_ref_check.py holds this file to llama.cpp's own logits on the real model
(tools/gemma4/llama_logits.cpp on the GPU runner).

    python ref/gemma4.py MODEL.gguf --tokens 2,105,... [--dump-dir DIR] [--logits OUT.npy]

Conventions as ref/inkling2.py's: weights from ref/load.py as (out, in), y = x @ W.T; activations (tokens, features);
every intermediate a kernel needs recorded by cb() under blk.L.<op>; float64 but the head (float32: it is 2816 x
262144). Teacher-forced over the whole sequence.

The forward (26B-A4B: 30 layers, 2816 wide; sliding layers 256-wide heads, 16 q / 8 kv, window 1024, rope base 1e4 on
all 256 dims; full layers 5, 11, .., 29: 512-wide heads, 16 q / 2 kv, no attn_v (V is K's projection), rope base 1e6
with rope_freqs' factors; every layer a dense MLP beside 128 experts, 8 a token):
  h0     = token_embd[t] * sqrt(n_embd)
  x      = rms(h, attn_norm)
  q      = rope(rms_head(x Wq, attn_q_norm));  k = rope(rms_head(x Wk, attn_k_norm));  v = rms_head(x Wv or x Wk)
           (rms_head: an RMS norm over each head's dims; v's has no weight; rope NEOX: pairs (i, i + n_rot/2),
           theta_i = pos * base^(-2i / n_rot) / factor_i)
  attn   = softmax(q . k) (scale 1: q and k are normed; causal; sliding: t - s < 1024) . v, GQA, then Wo
  a      = h + rms(attn, post_attention_norm)
  mlp    = rms(Wd (gelu(Wg y) * Wu y), post_ffw_norm_1),  y = rms(a, ffn_norm)
  router = softmax((rms(a) / sqrt(n_embd) * ffn_gate_inp.scale) Wr);  the top 8, their probabilities renormalized
  moe    = rms(sum_e p_e * s_e * Wd_e (gelu(G_e z) * U_e z), post_ffw_norm_2),  z = rms(a, pre_ffw_norm_2),
           [G_e; U_e] = ffn_gate_up_exps' expert e (gate's rows first), s_e = ffn_down_exps.scale[e]
  h      = (a + rms(mlp + moe, post_ffw_norm)) * layer_output_scale
  logits = 30 tanh((rms(h, output_norm) token_embd^T) / 30)
gelu is the tanh form (ggml_gelu); rms(x, w) = x / sqrt(mean(x^2) + 1e-6) * w (the GGUF's weights are the ones to
multiply by: the converter folds Gemma's 1 + w in).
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


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class Config:
    def __init__(self, m: dict):
        a = m["general.architecture"]
        if a != "gemma4":
            raise ValueError(f"architecture {a!r}: this reference is gemma4's")

        def k(name, default=None):
            v = m.get(f"{a}.{name}", default)
            if v is None:
                raise KeyError(f"{a}.{name}")
            return v

        self.n_embd = int(k("embedding_length"))
        self.n_layers = int(k("block_count"))
        self.n_head = int(k("attention.head_count"))
        kv = k("attention.head_count_kv")
        self.n_head_kv = [int(x) for x in kv] if isinstance(kv, (list, tuple)) else [int(kv)] * self.n_layers
        sw = k("attention.sliding_window_pattern")
        self.swa = [bool(x) for x in sw]
        self.window = int(k("attention.sliding_window"))
        self.head_full = int(k("attention.key_length"))
        self.head_swa = int(k("attention.key_length_swa"))
        self.rot_full = int(k("rope.dimension_count", self.head_full))
        self.rot_swa = int(k("rope.dimension_count_swa", self.head_swa))
        self.base_full = float(k("rope.freq_base"))
        self.base_swa = float(k("rope.freq_base_swa"))
        self.eps = float(k("attention.layer_norm_rms_epsilon"))
        self.n_expert = int(k("expert_count", 0))
        self.n_used = int(k("expert_used_count", 0))
        self.softcap = float(k("final_logit_softcapping", 0.0))
        if int(k("attention.shared_kv_layers", 0)):
            raise NotImplementedError("shared KV layers (Gemma 4 E2B / E4B): not in this reference yet")
        if int(k("embedding_length_per_layer_input", 0)):
            raise NotImplementedError("per-layer embeddings (Gemma 4 E2B / E4B): not in this reference yet")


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
        for k in [k for k in self.cache if k.startswith(prefix)]:
            del self.cache[k]

    def cb(self, name, t):
        if self.dump is not None:
            self.dump[name] = np.asarray(t, dtype=np.float32).copy()
        return t

    def rms(self, x, w=None):
        y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.c.eps)
        return y if w is None else y * w

    @staticmethod
    def rope(x, pos, n_rot, base, factors=None):
        """NEOX rope over the first n_rot dims of each head: x (T, H, D)"""
        half = n_rot // 2
        inv = base ** (-np.arange(half, dtype=DT) * 2.0 / n_rot)
        if factors is not None:
            inv = inv / np.asarray(factors, dtype=DT)[:half]
        ang = np.asarray(pos, dtype=DT)[:, None] * inv[None, :]          # (T, half)
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        y = x.copy()
        a, b = x[..., :half], x[..., half:n_rot]
        y[..., :half] = a * cos - b * sin
        y[..., half:n_rot] = b * cos + a * sin
        return y

    def attention(self, L, x, pos):
        c = self.c
        swa = c.swa[L]
        T = x.shape[0]
        D = c.head_swa if swa else c.head_full
        Hq, Hk = c.n_head, c.n_head_kv[L]
        p = f"blk.{L}."
        q = (x @ self.w(p + "attn_q.weight").T).reshape(T, Hq, D)
        k = (x @ self.w(p + "attn_k.weight").T).reshape(T, Hk, D)
        v = (x @ self.w(p + "attn_v.weight").T).reshape(T, Hk, D) if self.has(p + "attn_v.weight") else k.copy()
        q = self.rms(q, self.w(p + "attn_q_norm.weight"))
        k = self.rms(k, self.w(p + "attn_k_norm.weight"))
        v = self.rms(v)
        n_rot, base = (c.rot_swa, c.base_swa) if swa else (c.rot_full, c.base_full)
        factors = None if swa or not self.has("rope_freqs.weight") else self.w("rope_freqs.weight")
        q = self.cb(p + "q", self.rope(q, pos, n_rot, base, factors))
        k = self.cb(p + "k", self.rope(k, pos, n_rot, base, factors))
        self.cb(p + "v", v)
        pos = np.asarray(pos)
        mask = pos[None, :] <= pos[:, None]
        if swa:
            mask &= (pos[:, None] - pos[None, :]) < c.window
        rep = Hq // Hk
        out = np.empty((T, Hq, D), dtype=DT)
        for h in range(Hq):
            kh, vh = k[:, h // rep], v[:, h // rep]
            s = q[:, h] @ kh.T                       # scale 1.0 (f_attention_scale)
            s = np.where(mask, s, -np.inf)
            s = s - s.max(-1, keepdims=True)
            e = np.exp(s)
            out[:, h] = (e / e.sum(-1, keepdims=True)) @ vh
        out = self.cb(p + "attn", out.reshape(T, Hq * D))
        return out @ self.w(p + "attn_output.weight").T

    def moe(self, L, a):
        c = self.c
        p = f"blk.{L}."
        tmp = self.rms(a) / math.sqrt(c.n_embd) * self.w(p + "ffn_gate_inp.scale")
        logits = tmp @ self.w(p + "ffn_gate_inp.weight").T                   # (T, n_expert)
        logits = logits - logits.max(-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(-1, keepdims=True)
        picks = np.argsort(-probs, axis=-1, kind="stable")[:, :c.n_used]       # (T, 8)
        wts = np.take_along_axis(probs, picks, -1)
        wts = wts / wts.sum(-1, keepdims=True)
        self.cb(p + "picks", picks.astype(np.float32))
        self.cb(p + "weights", wts)
        z = self.rms(a, self.w(p + "pre_ffw_norm_2.weight"))
        scale = self.w(p + "ffn_down_exps.scale") if self.has(p + "ffn_down_exps.scale") else None
        out = np.zeros_like(a)
        for e in np.unique(picks):
            rows, slot = np.nonzero(picks == e)
            gu = np.asarray(self.g.expert(p + "ffn_gate_up_exps.weight", int(e)), dtype=DT)   # (2 n_ff, n_embd)
            dn = np.asarray(self.g.expert(p + "ffn_down_exps.weight", int(e)), dtype=DT)      # (n_embd, n_ff)
            n_ff = gu.shape[0] // 2
            h = z[rows] @ gu.T
            y = (gelu(h[:, :n_ff]) * h[:, n_ff:]) @ dn.T
            if scale is not None:
                y = y * scale[int(e)]
            out[rows] += wts[rows, slot][:, None] * y
        return out

    def layer(self, L, h, pos):
        p = f"blk.{L}."
        x = self.rms(h, self.w(p + "attn_norm.weight"))
        attn = self.attention(L, x, pos)
        a = self.cb(p + "attn_out", h + self.rms(attn, self.w(p + "post_attention_norm.weight")))
        y = self.rms(a, self.w(p + "ffn_norm.weight"))
        mlp = (gelu(y @ self.w(p + "ffn_gate.weight").T) * (y @ self.w(p + "ffn_up.weight").T)) @ self.w(p + "ffn_down.weight").T
        if self.has(p + "ffn_gate_inp.weight"):
            mlp = self.rms(mlp, self.w(p + "post_ffw_norm_1.weight"))
            moe = self.cb(p + "moe", self.rms(self.moe(L, a), self.w(p + "post_ffw_norm_2.weight")))
            ffn = mlp + moe
        else:
            ffn = mlp
        h = a + self.rms(ffn, self.w(p + "post_ffw_norm.weight"))
        if self.has(p + "layer_output_scale.weight"):
            h = h * self.w(p + "layer_output_scale.weight")[0]
        self.drop(p)
        return self.cb(p + "out", h)

    def forward(self, tokens, pos=None):
        c = self.c
        tokens = list(tokens)
        pos = list(range(len(tokens))) if pos is None else list(pos)
        h = np.asarray(self.g.rows("token_embd.weight", tokens), dtype=DT) * math.sqrt(c.n_embd)
        for L in range(c.n_layers):
            h = self.layer(L, h, pos)
        h = self.rms(h, self.w("output_norm.weight")).astype(np.float32)
        head = "output.weight" if self.has("output.weight") else "token_embd.weight"
        logits = (h @ self.w(head, np.float32).T).astype(DT)
        if c.softcap:
            logits = np.tanh(logits / c.softcap) * c.softcap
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
