"""tools/gguf_inspect.py - what a GGUF model is made of, and how much of it Mantissa already knows.

Reads the header only (the metadata and the tensor list: a few MB, never the weights) of a local file or of a file on
Hugging Face (ranged requests, nothing downloaded past the header), and says:

  * the engine that runs it today, if any: `mantissa` (qwen4exp: Qwen4-35B-A3B) or `mantissa-ik2` (inkling2,
    inkling2_loop), and for qwen4exp the checks the engine makes at load (src/core/layout.cpp) and the fused kernels
    whose instances fit its sizes (the others run their slower fallbacks);
  * each layer's blocks, by tensor names (llama.cpp's), and where each block is written: in the Qwen4 engine, in the
    Inkling engine, in an engine removed on 2026-12-04 (commit dc2c5177, still in git history: `git show
    dc2c5177^:<path>`), or nowhere yet;
  * the drafter the file carries (MTP / NextN layers), since a model without one decodes without drafts;
  * the bytes: routed experts, dense weights, embeddings, the KV cache a token, and roughly how many experts a card of
    6 to 24 GB would keep in VRAM. These are estimates from the header, not measurements.

    python tools/gguf_inspect.py MODEL.gguf                  # a local file (any shard: the others are found beside it)
    python tools/gguf_inspect.py hf:ORG/REPO/PATH.gguf [--revision REV]   # on Hugging Face, the header only
    python tools/gguf_inspect.py MODEL.gguf --json           # the same, as JSON
    python tools/gguf_inspect.py MODEL.gguf --context 65536  # the KV cache sized for this context (default 32768)

Nothing is written. The block list is in BLOCKS below: a block an engine gains goes there.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import sys
import urllib.request
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

GIB = 1024 ** 3
REMOVED = "dc2c5177^"   # the tree before "Keep only Inkling and Qwen4-35B-A3B" (2026-12-04)

# Where each block is written.  status: "mantissa" (the Qwen4 engine, src/core + src/kernels), "ik2" (the Inkling
# engine, src/ik2), "removed" (an engine taken out on 2026-12-04, at REMOVED), "partial", "new".
BLOCKS: dict[str, dict] = {
    # the token mixers
    "gdn": {"label": "Gated DeltaNet (linear attention, qwen4exp)", "status": "mantissa",
            "where": "src/core/layer.cpp, src/kernels/cuda/gdn.cu, fused_gdn.cu"},
    "qsa": {"label": "full attention + block indexer (QSA, qwen4exp)", "status": "mantissa",
            "where": "src/kernels/cuda/qsa*.cu"},
    "gqa": {"label": "plain GQA / MHA attention", "status": "moe",
            "where": "src/blocks/attn_blocks.cu gqa_forward (and Gemma 4's own kernels in src/gemma4)"},
    "gqa+indexer": {"label": "GQA + block-sparse indexer (not qwen4exp's)", "status": "removed",
                    "where": "minimax-m3: src/mm3 (EXL3 weights only)"},
    "mla": {"label": "MLA (latent KV: kv_a_mqa, kv_b / k_b, v_b)", "status": "moe",
            "where": "src/blocks/attn_blocks.cu mla_forward (checked on deepseek2: GLM-4.7-Flash)"},
    "mla+indexer": {"label": "MLA + DSA indexer", "status": "removed",
                    "where": "glm-dsa: src/core/glm_dsa_*; hy_v4_flash: src/hy4; DeepSeek-V4.1-Flash: src/ds4 "
                             "(from its own pack)"},
    "kda": {"label": "Kimi Delta Attention (GDN with a per-channel decay)", "status": "removed",
            "where": "glm5-next: include/strata/kernels/glm_kda.hpp, src/core/glm_*"},
    "swa": {"label": "sliding-window GQA attention", "status": "moe",
            "where": "src/blocks/attn_blocks.cu gqa_forward with a window (and Gemma 4's own kernels)"},
    "inkling_attn": {"label": "Inkling attention (relative bias, sinks, sliding window, convs)", "status": "ik2",
                     "where": "src/ik2"},
    "mamba2": {"label": "Mamba-2 state-space mixer", "status": "moe", "where": "src/blocks/mamba2.cu"},
    "ssm": {"label": "a state-space mixer of another kind (Mamba-like)", "status": "new", "where": ""},
    "mixer?": {"label": "a token mixer not recognised", "status": "new", "where": ""},
    # the feed-forward
    "moe": {"label": "routed experts, gate / up / down tensors", "status": "mantissa",
            "where": "the generic runtime: expert cache and adaptive tier, CPU pool, PCIe share (src/core/expert_*.cpp, "
                     "src/kernels/cpu, native_mmvq.cu)"},
    "moe_gate_up": {"label": "routed experts, gate and up in one tensor", "status": "moe",
                    "where": "src/gemma4 and src/ik2 (the Qwen4 engine refuses it: src/core/layout.cpp)"},
    "moe_gateless": {"label": "routed experts without a gate (relu squared)", "status": "moe",
                     "where": "src/gemma4 (Nemotron 3's experts)"},
    "moe_projected": {"label": "routed experts between two projections (ffn_latent_down / up)", "status": "new",
                      "where": ""},
    "moe_latent": {"label": "routed experts in a latent space (ffn_routed_up / down)", "status": "removed",
                   "where": "hy_v4_flash: src/hy4"},
    "dense_ffn": {"label": "dense SwiGLU feed-forward", "status": "moe",
                  "where": "src/gemma4 (DeepSeek's first layers); the Qwen4 engine has none"},
    "ffn?": {"label": "a feed-forward not recognised", "status": "new", "where": ""},
    # the rest
    "dense_beside_moe": {"label": "a dense feed-forward beside the experts, every layer", "status": "moe",
                         "where": "src/gemma4 (Gemma 4's path)"},
    "softcap": {"label": "logit soft-capping (tanh)", "status": "moe", "where": "src/gemma4 (the head)"},
    "shexp": {"label": "shared expert", "status": "mantissa",
              "where": "src/kernels/cuda/shared_expert.cu (as wide as the routed experts)"},
    "router_softmax": {"label": "softmax top-k router", "status": "mantissa", "where": "native_router.cu"},
    "router_sigmoid": {"label": "sigmoid router with a bias (exp_probs_b)", "status": "moe",
                       "where": "src/gemma4 and src/ik2"},
    "hc": {"label": "hyper-connections, qwen4exp's low-rank form", "status": "mantissa",
           "where": "src/kernels/cuda/fused_gr.cu, gr.cu"},
    "mhc": {"label": "mHC hyper-connections (hc_*_fn / base / scale)", "status": "removed",
            "where": "glm5-next, hy_v4_flash, DeepSeek-V4.1-Flash"},
    "ple": {"label": "per-layer n-gram table (PLE)", "status": "mantissa", "where": "src/kernels/cuda/ple.cu, src/ngram"},
    "engram": {"label": "Engram n-gram memory", "status": "removed", "where": "hy_v4_flash, DeepSeek-V4.1-Flash"},
    "loop": {"label": "looped layers", "status": "ik2", "where": "src/ik2"},
}
STATUS_TEXT = {"mantissa": "in the Qwen4 engine", "ik2": "in the Inkling engine", "moe": "in the MoE engine",
               "removed": "in a removed engine (git " + REMOVED + ")", "partial": "partly", "new": "nowhere yet"}

ENGINES = {"qwen4exp": "mantissa (src/program, the Qwen4 engine)",
           "inkling2": "mantissa-ik2 (src/ik2)", "inkling2_loop": "mantissa-ik2 (src/ik2)",
           "gemma4": "mantissa-gemma4 (src/gemma4, the MoE engine: Gemma 4's mixture-of-experts models)",
           "qwen3moe": "mantissa-gemma4 (src/gemma4, the MoE engine: checked on Qwen3-30B-A3B)",
           "deepseek2": "mantissa-gemma4 (src/gemma4, the MoE engine: checked on GLM-4.7-Flash)",
           "nemotron_h_moe": "mantissa-gemma4 (src/gemma4, the MoE engine: checked on Nemotron-Labs-Cascade-3-30B-A3B)"}
# the blocks the MoE engine (src/gemma4/gemma4_main.cu) composes a layer from, read from the ModelSpec: a mixture-of-
# experts model of another architecture made only of these runs there with --arch-untested
MOE_ENGINE_BLOCKS = {"gqa", "swa", "mla", "mamba2", "moe", "moe_gate_up", "moe_gateless", "shexp", "dense_ffn",
                     "dense_beside_moe", "softcap", "router_softmax", "router_sigmoid"}

# qwen4exp: the values the Qwen4 engine's kernels compile in (src/core/layout.cpp geometry_from_gguf refuses others)
QWEN4EXP_FIXED = (("attention.layer_norm_rms_epsilon", 1e-6, 1e-9), ("rope.freq_base", 1e7, 0.5),
                  ("rope.dimension_count", 64, 0), ("attention.indexer.top_k", 2048, 0))
# the fused kernels' instances (their *_supported(): the other sizes run a slower fallback)
FUSED_GR = ((2560, 320), (2048, 256))                 # fused_gr.cu: (n_embd, hc low rank)
ROUTER = ((512, 10), (256, 8))                        # native_router.cu: (experts, experts a token)
MTP_GROUPED = ((2048, 512),)                          # s2_expert_grouped.cu: (n_embd, n_ff), the MTP drafter

# the expert types the GPU's expert kernels take (native_mmvq_supported in src/kernels/cuda/native_mmvq.cu)
GPU_EXPERT_TYPES = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS", "Q2_0", "IQ2_XXS",
                    "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "IQ1_M"}
# native_mmvq's types since 2026-12-09 (Q2_K, IQ1_S, MXFP4: unsloth's UD-Q2_K_XL, UD-IQ1_S, MXFP4_MOE experts) - in the
# Gemma 4 engine, which calls it for every expert; the Qwen4 engine's grouped experts and its prompt path's dequantizers
# (iq_kernels.cu native_expert_grouped, dq_dispatch) take the same set since then too
NATIVE_MMVQ_TYPES = GPU_EXPERT_TYPES | {"Q2_K", "IQ1_S", "MXFP4"}
# the Qwen4 engine's grouped experts also take BF16 (Fmt<30>: unsloth's UD-Q8_K_XL keeps one layer's experts in it)
# and AgentionAI's trellis types (its Gyro GGUFs: iq_kernels.cu FmtTq, the experts' rows stored rotated)
QWEN4_EXPERT_TYPES = NATIVE_MMVQ_TYPES | {"BF16", "TQ2_T", "TQK4", "TQK5", "TQK6", "TQK7", "TQP5", "TQP6", "TQP7"}
# the Qwen4 engine's other weights it cannot do without, by the types it reads them in (a file of another publisher
# than unsloth may store them otherwise): the n-gram table (src/kernels/ngram.cpp ple_row_bytes), the output head
# (src/core/native_head.cpp: native_mmvq_supported) and the token embedding (src/kernels/cuda/iq_kernels.cu
# embed_supported: the i-quants, Q3_K ... Q6_K and the plain ones)
QWEN4_PLE_TYPES = {"IQ4_NL", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "F16", "BF16", "F32"}
QWEN4_HEAD_TYPES = NATIVE_MMVQ_TYPES
QWEN4_EMBED_TYPES = {"IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M", "Q2_0",
                     "Q3_K", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "MXFP4"}

# each engine's types: (the experts', the other weights') - a type outside them stops the engine at load
#   Gemma 4 (src/gemma4/gemma4_main.cu): experts on native_mmvq or plain F32/F16/BF16; another weight on native_mmvq, or
#     turned into F16 at load by dequant_row (its list), the token embedding always by dequant_row (it is read on the host)
#   Inkling (src/ik2): ik2_kernels.cu block_values for every weight, F32 / BF16 read on the host (host_f32)
GEMMA4_DEQUANT = {"F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "IQ4_NL", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                  "IQ4_XS"}
IK2_TYPES = {"Q8_0", "Q5_K", "Q6_K", "IQ3_XXS", "IQ4_XS", "NVFP4",
             # decode_value since 2026-12-09: every other type of unsloth's quants (tests/ik2_decode_types_test.cu)
             "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ1_S",
             "IQ1_M", "IQ4_NL", "MXFP4", "Q2_0", "F16", "BF16",
             "TQ2_T"}   # (AgentionAI's Gyro: its rows stored rotated)
ENGINE_TYPES = {
    "qwen4exp": (QWEN4_EXPERT_TYPES, None),
    "gemma4": (NATIVE_MMVQ_TYPES | {"F32", "F16", "BF16"}, NATIVE_MMVQ_TYPES | GEMMA4_DEQUANT),
    "inkling2": (IK2_TYPES, IK2_TYPES | {"F32", "BF16"}),
    "inkling2_loop": (IK2_TYPES, IK2_TYPES | {"F32", "BF16"}),
}

SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+?)(\.weight|\.bias)?$")
# what a card keeps for itself besides the dense weights and the KV cache: CUDA's context, graphs, workspaces and
# the desktop (the Qwen4 engine: ~3.3 GiB in all with its ~2.3 GiB of dense weights - mantissa.py QWEN4_ENGINE_VRAM_GIB)
CARD_OVERHEAD_GIB = 0.9
RESERVE_GIB = 1200 / 1024                             # the VRAM left free beside the expert cache (mantissa.py)
CARDS_GIB = (6, 8, 12, 16, 24)


# ------------------------------------------------------------------ reading the header
class RangeFile(io.RawIOBase):
    """A remote file read in ranged requests of `chunk` bytes: what GGUFFile reads of it is all that is fetched."""

    def __init__(self, url: str, chunk: int = 1 << 20, opener=None):
        self.url, self.chunk, self.pos = url, chunk, 0
        self.cache: dict[int, bytes] = {}
        self.fetched = 0
        self.opener = opener or urllib.request.urlopen

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={i * self.chunk}-{(i + 1) * self.chunk - 1}",
                                                            "User-Agent": "mantissa-gguf-inspect"})
            with self.opener(req) as r:
                data = r.read()
                if getattr(r, "status", 206) == 200 and len(data) > self.chunk:   # (a server that ignores Range)
                    data = data[i * self.chunk:(i + 1) * self.chunk]
            self.cache[i] = data
            self.fetched += len(data)
        return self.cache[i]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            raise ValueError("RangeFile reads a given size")
        out = bytearray()
        while n > 0:
            i, off = divmod(self.pos, self.chunk)
            b = self._block(i)[off:off + n]
            if not b:
                break
            out += b
            self.pos += len(b)
            n -= len(b)
        return bytes(out)


def hf_url(spec: str, revision: str) -> str:
    """hf:ORG/REPO/PATH.gguf -> its resolve URL."""
    parts = spec[3:].split("/", 2)
    if len(parts) < 3:
        raise SystemExit(f"{spec}: write hf:ORG/REPO/PATH.gguf")
    return f"https://huggingface.co/{parts[0]}/{parts[1]}/resolve/{revision}/{parts[2]}"


def shard_names(name: str) -> list[str]:
    """Every shard of the model `name` is one shard of (the first holds the metadata); [name] when not sharded."""
    m = SHARD_RE.search(name)
    if not m:
        return [name]
    n = int(m.group(2))
    return [name[:m.start()] + f"-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def open_model(spec: str, revision: str = "main", opener=None, chunk: int = 1 << 20) -> tuple[GGUFFile, list[GGUFFile], int]:
    """(first shard, every shard, bytes fetched over the network, `chunk` a request)."""
    remote = spec.startswith(("hf:", "https://"))
    base = hf_url(spec, revision) if spec.startswith("hf:") else spec
    files, fetched = [], 0
    for name in shard_names(base):
        if remote:
            rf = RangeFile(name, chunk, opener)
            files.append(GGUFFile(pathlib.Path(name.rsplit("/", 1)[-1]), fh=rf))
            fetched += rf.fetched
        else:
            p = pathlib.Path(name)
            if not p.exists():
                raise SystemExit(f"{p}: missing (shard of {pathlib.Path(spec).name})")
            files.append(GGUFFile(p))
    return files[0], files, fetched


# ------------------------------------------------------------------ what the tensors say
def strip(suffix: str) -> str:
    return re.sub(r"\.(weight|bias)$", "", suffix)


def has(s: set[str], *prefixes: str) -> bool:
    return all(any(t == p or t.startswith(p) for t in s) for p in prefixes)


def rest(s: set[str], *prefixes: str) -> set[str]:
    """The tensors besides the norms and the ones of `prefixes`."""
    return {t for t in s if "norm" not in t and not t.startswith(prefixes)}


def mixer_of(s: set[str]) -> str:
    if has(s, "ssm_f_a"):
        return "kda"
    if any(t.startswith("ssm_conv1d") for t in s) and any(t.startswith(x) for t in s
                                                         for x in ("ssm_beta", "ssm_ba", "ssm_alpha")):
        return "gdn"
    if has(s, "ssm_in", "ssm_conv1d", "ssm_norm"):       # (Mamba-1 has no norm)
        return "mamba2"
    if any(t.startswith("ssm_") for t in s):
        return "ssm"
    indexer = any(t.startswith("indexer") for t in s)
    if has(s, "attn_kv_a_mqa"):
        return "mla+indexer" if indexer else "mla"
    if any(t.startswith(x) for t in s for x in ("attn_rel", "attn_k_conv", "attn_r_clip")):
        return "inkling_attn"
    if has(s, "attn_q", "attn_k") or has(s, "attn_qkv"):
        if indexer:
            return "qsa" if has(s, "indexer.q_proj", "indexer.k_proj") else "gqa+indexer"
        return "gqa"
    if s and not rest(s, "ffn_", "exp_probs_b"):         # (Nemotron 3: a layer is a mixer or a feed-forward alone)
        return "none"
    return "mixer?"


def ffn_of(s: set[str], arch: str = "") -> str:
    if has(s, "ffn_gate_up_exps"):
        return "moe_gate_up"
    if has(s, "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        return "moe"
    if has(s, "ffn_routed_up"):
        return "moe_latent"
    if has(s, "ffn_up_exps", "ffn_down_exps") and arch.startswith("nemotron_h"):
        return "moe_projected" if has(s, "ffn_latent_down") or has(s, "ffn_latent_up") else "moe_gateless"
    if {"ffn_gate", "ffn_up", "ffn_down"} <= s:
        return "dense_ffn"
    if s and not rest(s, "attn_", "ssm_"):
        return "none"
    return "ffn?"


def extras_of(s: set[str], arch_meta: dict) -> list[str]:
    out = []
    if (has(s, "ffn_gate_up_exps") or has(s, "ffn_up_exps")) and {"ffn_up", "ffn_down"} <= s:
        out.append("dense_beside_moe")
    if has(s, "ffn_up_shexp") or has(s, "ffn_down_shexp"):
        out.append("shexp")
    if has(s, "ffn_gate_inp"):
        out.append("router_sigmoid" if has(s, "exp_probs_b") or arch_meta.get("expert_gating_func") == 2
                   else "router_softmax")
    if has(s, "hc_attn_up") or has(s, "hc_attn_down") or has(s, "attn_hyper_connection"):
        out.append("hc")
    elif has(s, "hc_attn_fn"):
        out.append("mhc")
    if has(s, "ple_"):
        out.append("ple")
    if any(t.startswith("engram") for t in s):
        out.append("engram")
    return out


def arch_meta(md: dict, arch: str) -> dict:
    p = arch + "."
    return {k[len(p):]: v for k, v in md.items() if k.startswith(p)}


def first_num(v):
    """A per-layer array's largest value (head_count_kv: 0 on the linear layers), or the number."""
    if isinstance(v, list):
        nums = [x for x in v if isinstance(x, (int, float))]
        return max(nums) if nums else None
    return v if isinstance(v, (int, float)) else None


def tensor_bytes(t) -> int:
    b = t.expected_bytes()
    return b if b is not None else 0


def inspect(first: GGUFFile, files: list[GGUFFile], context: int = 32768) -> dict:
    md = first.metadata
    arch = str(md.get("general.architecture", "?"))
    am = arch_meta(md, arch)
    tensors = [t for f in files for t in f.tensors]
    n_blocks = int(first_num(am.get("block_count")) or 0)
    nextn = int(first_num(am.get("nextn_predict_layers")) or 0)
    n_layers = n_blocks - nextn if n_blocks else 0

    per_layer: dict[int, set[str]] = defaultdict(set)
    bytes_by = Counter()
    expert_bytes_layer: dict[int, int] = Counter()
    unknown_types = Counter()
    for t in tensors:
        b = tensor_bytes(t)
        if t.expected_bytes() is None:
            unknown_types[t.type_name] += 1
        m = LAYER_RE.match(t.name)
        if m:
            il = int(m.group(1))
            per_layer[il].add(strip(m.group(2)))
            drafter = n_layers and il >= n_layers
            if "_exps" in t.name or "ffn_routed_" in t.name:
                bytes_by["drafter" if drafter else "experts"] += b
                if not drafter:
                    expert_bytes_layer[il] += b
            else:
                bytes_by["drafter" if drafter else "dense"] += b
        elif t.name.startswith(("token_embd", "per_layer_token_embd")) or "ngram" in t.name or "ple" in t.name:
            bytes_by["embeddings"] += b
        elif t.name.startswith(("mtp.", "nextn.")):
            bytes_by["drafter"] += b
        else:
            bytes_by["dense"] += b
    if not n_layers:
        n_layers = max(per_layer) + 1 if per_layer else 0

    # the layers, grouped by their blocks
    swa_pat = am.get("attention.sliding_window_pattern")
    window = int(first_num(am.get("attention.sliding_window")) or 0)
    def is_swa(il: int) -> bool:
        if not window:
            return False
        if isinstance(swa_pat, list) and il < len(swa_pat):
            return bool(swa_pat[il])
        if isinstance(swa_pat, int) and swa_pat > 0:   # (every n-th layer global, the others sliding)
            return il % swa_pat != swa_pat - 1
        return True
    kinds = []
    for il in range(n_layers):
        s = per_layer.get(il, set())
        m_ = mixer_of(s)
        if m_ == "gqa" and is_swa(il):
            m_ = "swa"
        kinds.append((m_, ffn_of(s, arch), tuple(extras_of(s, am))))
    groups: list[dict] = []          # one per kind of layer, in the order each first appears
    for il, k in enumerate(kinds):
        g = next((g for g in groups if g["kind"] == k), None)
        if g is None:
            groups.append({"kind": k, "layers": [il]})
        else:
            g["layers"].append(il)
    used_extra = {"loop"} if any(k.startswith("loop.") for k in am) else set()
    used = Counter()
    for m_, f_, ex in kinds:
        for b in (m_, f_, *ex):
            if b != "none":
                used[b] += 1
    for e in used_extra:
        used[e] += n_layers
    if first_num(am.get("final_logit_softcapping")) or first_num(am.get("attn_logit_softcapping")):
        used["softcap"] += 1

    blocks = [{"block": b, "layers": n, **BLOCKS.get(b, {"label": b, "status": "new", "where": ""})}
              for b, n in sorted(used.items(), key=lambda kv: (-kv[1], kv[0]))]
    by_status = Counter(b["status"] for b in blocks)

    # the drafter in the file
    drafter = None
    if nextn or any(t.name.startswith(("mtp.", "nextn.")) or ".nextn." in t.name for t in tensors):
        drafter = {"layers": nextn or None, "bytes": bytes_by["drafter"],
                   "note": "an MTP / NextN layer in the file: the drafter a new model would be wired to first"}

    # experts and the KV cache
    n_expert = int(first_num(am.get("expert_count")) or 0)
    k_used = int(first_num(am.get("expert_used_count")) or 0)
    moe_layers = [il for il in range(n_layers) if kinds[il][1].startswith("moe")]
    expert_avg = (bytes_by["experts"] / (n_expert * len(moe_layers))) if n_expert and moe_layers else 0.0
    # the KV cache: INT8 with an FP16 scale a 64 values (1.06 B a value); MLA's latent row in FP16; a sliding-window
    # layer holds its window at most; a layer without attn_v uses its keys as values (one row); a Mamba-2 layer holds one
    # FP32 state whatever the context
    hkv_meta = am.get("attention.head_count_kv")
    n_head = first_num(am.get("attention.head_count")) or 0
    key_len = first_num(am.get("attention.key_length")) or 0
    val_len = first_num(am.get("attention.value_length")) or key_len
    if not key_len and first_num(am.get("embedding_length")) and n_head:
        key_len = val_len = first_num(am["embedding_length"]) // n_head
    key_swa = first_num(am.get("attention.key_length_swa")) or key_len
    val_swa = first_num(am.get("attention.value_length_swa")) or key_swa
    kv_lora = first_num(am.get("attention.kv_lora_rank")) or 0
    rope_dim = first_num(am.get("rope.dimension_count")) or 0
    kv_tok, kv_ctx = 0, 0
    for il, (m_, _, _) in enumerate(kinds):
        if isinstance(hkv_meta, list) and il < len(hkv_meta):
            hkv = hkv_meta[il]
        else:
            hkv = first_num(hkv_meta) or n_head
        if m_ in ("mla", "mla+indexer"):
            row = int((kv_lora + rope_dim) * 2)
        elif m_ in ("gqa", "qsa", "gqa+indexer", "inkling_attn", "swa"):
            k_, v_ = (key_swa, val_swa) if m_ == "swa" else (key_len, val_len)
            if not has(per_layer.get(il, set()), "attn_v") and not has(per_layer.get(il, set()), "attn_qkv"):
                v_ = 0
            row = int(hkv * (k_ + v_) * 1.06)
        else:
            if m_ == "mamba2":
                kv_ctx += 4 * (first_num(am.get("ssm.inner_size")) or 0) * (first_num(am.get("ssm.state_size")) or 0)
            continue
        kv_tok += row
        kv_ctx += row * (min(context, window) if m_ == "swa" else context)

    dense_gpu = bytes_by["dense"]
    cards = []
    for v in CARDS_GIB:
        cache = v * GIB - CARD_OVERHEAD_GIB * GIB - RESERVE_GIB * GIB - dense_gpu - kv_ctx
        slots = int(cache // expert_avg) if expert_avg and cache > 0 else 0
        total = n_expert * len(moe_layers)
        cards.append({"vram_gib": v, "expert_slots": slots,
                      "share": round(min(1.0, slots / total), 3) if total else 0.0})

    report = {
        "file": str(first.path.name), "shards": len(files), "architecture": arch,
        "name": md.get("general.name"), "basename": md.get("general.basename"), "engine": ENGINES.get(arch),
        "layers": n_layers, "nextn_layers": nextn,
        "n_embd": first_num(am.get("embedding_length")), "experts": n_expert, "experts_a_token": k_used,
        "expert_width": first_num(am.get("expert_feed_forward_length")),
        "context_trained": first_num(am.get("context_length")),
        "groups": [{"layers": layer_span(g["layers"]), "count": len(g["layers"]), "mixer": g["kind"][0],
                    "ffn": g["kind"][1], "extras": list(g["kind"][2])} for g in groups],
        "blocks": blocks, "blocks_by_status": dict(by_status), "drafter": drafter,
        "bytes": {k: int(v) for k, v in bytes_by.items()},
        "expert_avg_bytes": int(expert_avg), "routed_bytes_a_token": int(expert_avg * k_used * len(moe_layers)),
        "kv_bytes_a_token": kv_tok, "context": context, "kv_bytes_at_context": kv_ctx, "cards": cards,
        "unknown_types": dict(unknown_types),
        # the tokenizer the server would read (strata_tokenizer: its model and pre-tokenizer) and whether the file
        # carries a chat template
        "tokenizer": {"model": md.get("tokenizer.ggml.model"), "pre": md.get("tokenizer.ggml.pre"),
                      "chat_template": bool(md.get("tokenizer.chat_template"))},
        "types": dict(Counter(t.type_name for t in tensors if "_exps.weight" in t.name)),
        "types_dense": dict(Counter(t.type_name for t in tensors
                                    if "_exps" not in t.name and len(t.shape) >= 2 and t.name.endswith(".weight"))),
    }
    exp_ok, dense_ok = ENGINE_TYPES.get(arch, (GPU_EXPERT_TYPES, None))
    report["types_without_gpu_kernel"] = sorted(set(report["types"]) - exp_ok)
    report["dense_types_unread"] = sorted(set(report["types_dense"]) - dense_ok) if dense_ok else []
    if arch == "gemma4":
        te = next((t.type_name for t in tensors if t.name == "token_embd.weight"), None)
        if te and te not in GEMMA4_DEQUANT and te not in report["dense_types_unread"]:
            report["dense_types_unread"].append(te)
    if arch == "gemma4" and not n_expert:
        report["engine"] = None                       # (mantissa-gemma4 runs the mixture-of-experts ones only)
    if arch == "gemma4" and first_num(am.get("embedding_length_per_layer_input")):
        report["engine"] = None                       # (per-layer embeddings, E2B / E4B: gemma4_main.cu refuses them)
    if arch == "nemotron_h_moe" and not {b["block"] for b in blocks} <= MOE_ENGINE_BLOCKS:
        report["engine"] = None                       # (its larger models' experts sit between two projections)
    if report["engine"] is None and n_expert and arch not in ENGINES and {b["block"] for b in blocks} <= MOE_ENGINE_BLOCKS:
        report["engine"] = ("mantissa-gemma4 --arch-untested (the MoE engine: every block is one it composes; " + str(arch) +
                            " not checked against llama.cpp yet: the server checks it at its first load, serve/arch_check.py)")
    if arch not in ENGINE_TYPES and report["engine"] and "MoE engine" in report["engine"]:
        # (the MoE engine reads every type Gemma 4's path reads)
        exp_ok, dense_ok = ENGINE_TYPES["gemma4"]
        report["types_without_gpu_kernel"] = sorted(set(report["types"]) - exp_ok)
        report["dense_types_unread"] = sorted(set(report["types_dense"]) - dense_ok)
    report["named_types"] = {t.name: t.type_name for t in tensors
                             if t.name in ("per_layer_token_embd.weight", "output.weight", "token_embd.weight")}
    # the shard that holds the n-gram table (the engine's --ple-gguf): unsloth's second, the only file of a one-file quant
    report["ple_file"] = next((f.path.name for f in files
                               if any(t.name == "per_layer_token_embd.weight" for t in f.tensors)), None)
    if arch == "qwen4exp":
        report["qwen4exp"] = qwen4exp_checks(md, am, per_layer, report)
    return report


def layer_span(ls: list[int]) -> str:
    out, i = [], 0
    while i < len(ls):
        j = i
        while j + 1 < len(ls) and ls[j + 1] == ls[j] + 1:
            j += 1
        out.append(str(ls[i]) if i == j else f"{ls[i]}-{ls[j]}")
        i = j + 1
    return ",".join(out)


def qwen4exp_checks(md: dict, am: dict, per_layer: dict, rep: dict) -> dict:
    """What src/core/layout.cpp refuses at load, and which fused kernels have an instance for these sizes."""
    refuse = []
    for key, want, tol in QWEN4EXP_FIXED:
        v = first_num(am.get(key))
        if v is not None and abs(v - want) > tol:
            refuse.append(f"{key} is {v}, the kernels are built for {want}")
    cr = am.get("attention.compress_ratios")
    if cr is not None and any(x not in (0, 4) for x in (cr if isinstance(cr, list) else [cr])):
        refuse.append("attention.compress_ratios holds a value other than 0 and 4")
    if any("ffn_gate_up_exps" in s for s in per_layer.get(0, set())):
        refuse.append("the experts' gate and up are one tensor (ffn_gate_up_exps)")
    for tensor, label, ok_types in (("per_layer_token_embd.weight", "the n-gram table", QWEN4_PLE_TYPES),
                                    ("output.weight", "the output head", QWEN4_HEAD_TYPES),
                                    ("token_embd.weight", "the token embedding", QWEN4_EMBED_TYPES)):
        t = (rep.get("named_types") or {}).get(tensor)
        if t is not None and t not in ok_types:
            refuse.append(f"{label} ({tensor}) is {t}: the engine reads it in " + ", ".join(sorted(ok_types)))
    shexp = first_num(am.get("expert_shared_feed_forward_length"))
    if shexp and rep["expert_width"] and shexp != rep["expert_width"]:
        refuse.append(f"the shared expert is {shexp} wide and the routed ones {rep['expert_width']}")
    hc_lr = first_num(am.get("hyper_connection.low_rank"))
    n_embd, n_ff = rep["n_embd"], rep["expert_width"]
    fast = {
        "fused_gr (hyper-connections)": (n_embd, hc_lr) in FUSED_GR,
        "native_router": (rep["experts"], rep["experts_a_token"]) in ROUTER,
        "s2_expert_grouped (MTP drafter)": (n_embd, n_ff) in MTP_GROUPED,
    }
    return {"refused": refuse, "fused_instances": fast}


# ------------------------------------------------------------------ the report
def gib(b: float) -> str:
    return f"{b / GIB:.2f} GiB"


def text(rep: dict) -> str:
    L = []
    say = L.append
    say(f"{rep['file']}  ({rep['shards']} shard{'s' if rep['shards'] > 1 else ''})")
    say(f"  architecture   {rep['architecture']}" + (f"  ({rep['name']})" if rep.get("name") else ""))
    say(f"  runs today on  {rep['engine'] or 'no Mantissa engine'}")
    say(f"  layers         {rep['layers']}" + (f" + {rep['nextn_layers']} MTP" if rep["nextn_layers"] else "")
        + f", {rep['n_embd']} wide, {rep['experts_a_token']} of {rep['experts']} experts a token"
        + (f", experts {rep['expert_width']} wide" if rep.get("expert_width") else ""))
    if rep.get("qwen4exp"):
        q = rep["qwen4exp"]
        say("  Qwen4 engine   " + ("loads it" if not q["refused"] else "REFUSES it at load:"))
        for r in q["refused"]:
            say(f"                 - {r}")
        for k, ok in q["fused_instances"].items():
            say(f"                 {k}: {'fused instance' if ok else 'no instance, the slower fallback'}")
    say("")
    say("  Layers")
    for g in rep["groups"]:
        ex = (" + " + ", ".join(g["extras"])) if g["extras"] else ""
        say(f"    ({g['count']:>3})  {g['mixer']} | {g['ffn']}{ex}")
        say(f"           layers {g['layers']}")
    say("")
    say("  Blocks                                                              layers  where")
    for b in rep["blocks"]:
        say(f"    {b['block']:<15} {b['label'][:50]:<50} {b['layers']:>4}  {STATUS_TEXT[b['status']]}")
        if b["where"]:
            say(f"    {'':<15} {b['where']}")
    st = rep["blocks_by_status"]
    say("    -> " + ", ".join(f"{n} {STATUS_TEXT[s]}" for s, n in sorted(st.items())))
    say("")
    d = rep["drafter"]
    say("  Drafter        " + (f"MTP / NextN in the file ({gib(d['bytes'])})" if d else
                               "none in this file (a model's MTP may be published as a file of its own: "
                               "inspect that one too); without one, only the generic suffix drafter (repeated text)"))
    by = rep["bytes"]
    say(f"  Routed experts {gib(by.get('experts', 0))} ({rep['expert_avg_bytes'] / 2**20:.2f} MiB an expert, "
        f"{gib(rep['routed_bytes_a_token'])} routed a token)  types: "
        + ", ".join(f"{k} {v}" for k, v in sorted(rep["types"].items(), key=lambda kv: -kv[1])))
    if rep["types_without_gpu_kernel"]:
        say("                 no GPU expert kernel for " + ", ".join(rep["types_without_gpu_kernel"])
            + " (native_mmvq.cu): those experts cannot be computed from the VRAM cache yet")
    say(f"  Dense weights  {gib(by.get('dense', 0))}   embeddings and tables {gib(by.get('embeddings', 0))}")
    say(f"  KV cache       {rep['kv_bytes_a_token']:,} B a token, {gib(rep['kv_bytes_at_context'])} at "
        f"{rep['context']:,} tokens (INT8; MLA's latent rows FP16)")
    say("  Experts in VRAM, estimated (the dense weights, that KV cache, "
        f"{CARD_OVERHEAD_GIB} GiB for CUDA and {RESERVE_GIB:.2f} GiB of reserve first):")
    say("    " + "   ".join(f"{c['vram_gib']} GB: {c['expert_slots']:,} ({c['share']:.0%})" for c in rep["cards"]))
    if rep["unknown_types"]:
        say("  Types the reader cannot size: " + ", ".join(f"{k} ({v})" for k, v in rep["unknown_types"].items()))
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="a GGUF file (any shard), hf:ORG/REPO/PATH.gguf or an https URL")
    ap.add_argument("--revision", default="main", help="the Hugging Face revision for hf: (default main)")
    ap.add_argument("--context", type=int, default=32768, help="the context the KV cache is sized for")
    ap.add_argument("--json", action="store_true", help="the report as JSON")
    a = ap.parse_args(argv)
    first, files, fetched = open_model(a.model, a.revision)
    rep = inspect(first, files, a.context)
    if fetched:
        rep["fetched_bytes"] = fetched
    print(json.dumps(rep, indent=1) if a.json else text(rep))
    if fetched and not a.json:
        print(f"  (read {fetched / 2**20:.1f} MiB of headers over the network)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
