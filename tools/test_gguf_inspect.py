"""tools/gguf_inspect.py on header-only GGUFs written here (metadata and tensor list, no weights): a small qwen4exp, a
DeepSeek-shaped MLA model, a Mixtral-shaped GQA model, an Inkling-shaped one, a sharded file and a remote read.
No GPU, network or model downloads.

    python -m unittest tools.test_gguf_inspect
"""
from __future__ import annotations

import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_inspect as GI  # noqa: E402

TYPE = {"F32": 0, "Q4_0": 2, "F16": 1, "Q8_0": 8, "Q4_K": 12, "Q6_K": 14, "IQ4_XS": 23, "BF16": 30}


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _v(v) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<I?", 7, v)
    if isinstance(v, int):
        return struct.pack("<IQ", 10, v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + _s(v)
    if isinstance(v, list):
        return struct.pack("<IIQ", 9, 10, len(v)) + b"".join(struct.pack("<Q", x) for x in v)
    raise TypeError(v)


def header(meta: dict, tensors: list[tuple[str, list[int], str]]) -> bytes:
    out = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(meta))
    for k, v in meta.items():
        out += _s(k) + _v(v)
    off = 0
    for name, shape, typ in tensors:
        out += _s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        out += struct.pack("<IQ", TYPE[typ], off)
        off += 1 << 20
    return out


def qwen4exp(n_layers=4, n_embd=2048, n_ff=512, ne=256, k=8, nextn=1, eps=1e-6):
    a = "qwen4exp."
    meta = {"general.architecture": "qwen4exp", "general.name": "tiny qwen4exp", a + "block_count": n_layers + nextn,
            a + "nextn_predict_layers": nextn, a + "embedding_length": n_embd, a + "attention.head_count": 16,
            a + "attention.head_count_kv": [0, 0, 0, 2] * (n_layers // 4) + [2] * nextn,
            a + "attention.key_length": 256, a + "expert_count": ne, a + "expert_used_count": k,
            a + "expert_feed_forward_length": n_ff, a + "expert_shared_feed_forward_length": n_ff,
            a + "hyper_connection.count": 4, a + "hyper_connection.low_rank": 256, a + "full_attention_interval": 4,
            a + "attention.layer_norm_rms_epsilon": eps, a + "rope.freq_base": 1e7, a + "rope.dimension_count": 64}
    t = [("token_embd.weight", [n_embd, 1000], "Q4_K"), ("output.weight", [n_embd, 1000], "Q6_K")]
    for il in range(n_layers + nextn):
        p = f"blk.{il}."
        if il % 4 == 3 or il >= n_layers:
            t += [(p + "attn_q.weight", [n_embd, 4096], "Q4_K"), (p + "attn_k.weight", [n_embd, 512], "Q4_K"),
                  (p + "attn_v.weight", [n_embd, 512], "Q4_K"), (p + "attn_output.weight", [4096, n_embd], "Q4_K"),
                  (p + "indexer.q_proj.weight", [n_embd, 512], "BF16"), (p + "indexer.k_proj.weight", [n_embd, 128], "BF16")]
        else:
            t += [(p + "attn_qkv.weight", [n_embd, 8192], "Q4_K"), (p + "ssm_conv1d.weight", [4, 8192], "F32"),
                  (p + "ssm_alpha.weight", [n_embd, 32], "BF16"), (p + "ssm_beta.weight", [n_embd, 32], "BF16"),
                  (p + "ssm_a", [32], "F32"), (p + "ssm_out.weight", [4096, n_embd], "Q4_K")]
        t += [(p + "ffn_gate_inp.weight", [n_embd, ne], "F32"),
              (p + "ffn_gate_exps.weight", [n_embd, n_ff, ne], "IQ4_XS"),
              (p + "ffn_up_exps.weight", [n_embd, n_ff, ne], "IQ4_XS"),
              (p + "ffn_down_exps.weight", [n_ff, n_embd, ne], "Q4_K"),
              (p + "ffn_up_shexp.weight", [n_embd, n_ff], "Q8_0"), (p + "ffn_down_shexp.weight", [n_ff, n_embd], "Q8_0"),
              (p + "hc_attn_up.weight", [256, n_embd], "BF16"), (p + "hc_attn_down.weight", [n_embd, 256], "BF16")]
    return meta, t


def deepseek_like(n_layers=4, n_embd=2048, ne=64, k=6):
    a = "deepseek4."
    meta = {"general.architecture": "deepseek4", a + "block_count": n_layers + 1, a + "nextn_predict_layers": 1,
            a + "embedding_length": n_embd, a + "attention.head_count": 16, a + "attention.kv_lora_rank": 512,
            a + "rope.dimension_count": 64, a + "expert_count": ne, a + "expert_used_count": k,
            a + "expert_feed_forward_length": 1024, a + "expert_gating_func": 2}
    t = [("token_embd.weight", [n_embd, 1000], "Q4_K")]
    for il in range(n_layers + 1):
        p = f"blk.{il}."
        t += [(p + "attn_q_a.weight", [n_embd, 1024], "Q4_K"), (p + "attn_q_b.weight", [1024, 3072], "Q4_K"),
              (p + "attn_kv_a_mqa.weight", [n_embd, 576], "Q4_K"), (p + "attn_k_b.weight", [128, 512, 16], "Q4_K"),
              (p + "attn_v_b.weight", [512, 128, 16], "Q4_K"), (p + "attn_output.weight", [2048, n_embd], "Q4_K")]
        if il == 0:
            t += [(p + "ffn_gate.weight", [n_embd, 8192], "Q4_K"), (p + "ffn_up.weight", [n_embd, 8192], "Q4_K"),
                  (p + "ffn_down.weight", [8192, n_embd], "Q4_K")]
        else:
            t += [(p + "ffn_gate_inp.weight", [n_embd, ne], "F32"), (p + "exp_probs_b.bias", [ne], "F32"),
                  (p + "ffn_gate_exps.weight", [n_embd, 1024, ne], "Q4_K"),
                  (p + "ffn_up_exps.weight", [n_embd, 1024, ne], "Q4_K"),
                  (p + "ffn_down_exps.weight", [1024, n_embd, ne], "Q6_K"),
                  (p + "ffn_up_shexp.weight", [n_embd, 1024], "Q8_0")]
    return meta, t


def mixtral_like(n_layers=3, n_embd=1024, ne=8, k=2):
    a = "llama."
    meta = {"general.architecture": "llama", a + "block_count": n_layers, a + "embedding_length": n_embd,
            a + "attention.head_count": 8, a + "attention.head_count_kv": 2, a + "expert_count": ne,
            a + "expert_used_count": k}
    t = [("token_embd.weight", [n_embd, 1000], "Q4_K")]
    for il in range(n_layers):
        p = f"blk.{il}."
        t += [(p + "attn_q.weight", [n_embd, n_embd], "Q4_K"), (p + "attn_k.weight", [n_embd, 256], "Q4_K"),
              (p + "attn_v.weight", [n_embd, 256], "Q4_K"), (p + "attn_output.weight", [n_embd, n_embd], "Q4_K"),
              (p + "ffn_gate_inp.weight", [n_embd, ne], "F32"),
              (p + "ffn_gate_exps.weight", [n_embd, 2048, ne], "Q4_K"),
              (p + "ffn_up_exps.weight", [n_embd, 2048, ne], "Q4_K"),
              (p + "ffn_down_exps.weight", [2048, n_embd, ne], "Q4_K")]
    return meta, t


def nemotron_like(latent=False):
    a, n_embd = "nemotron_h_moe.", 2688
    meta = {"general.architecture": "nemotron_h_moe", a + "block_count": 5, a + "embedding_length": n_embd,
            a + "attention.head_count": 32, a + "attention.head_count_kv": [0, 0, 2, 0, 0],
            a + "attention.key_length": 128, a + "attention.value_length": 128, a + "ssm.inner_size": 4096,
            a + "ssm.state_size": 128, a + "expert_count": 128, a + "expert_used_count": 6,
            a + "expert_feed_forward_length": 1856}
    t = []
    for il in range(5):
        p = f"blk.{il}."
        t.append((p + "attn_norm.weight", [n_embd], "F32"))
        if il == 0:
            t += [(p + "ssm_in.weight", [n_embd, 10304], "Q4_0"), (p + "ssm_conv1d.weight", [4, 6144], "F32"),
                  (p + "ssm_conv1d.bias", [6144], "F32"), (p + "ssm_dt.bias", [64], "F32"), (p + "ssm_a", [1, 64], "F32"),
                  (p + "ssm_d", [1, 64], "F32"), (p + "ssm_norm.weight", [512, 8], "F32"),
                  (p + "ssm_out.weight", [4096, n_embd], "Q4_0")]
        elif il == 2:
            t += [(p + "attn_q.weight", [n_embd, 4096], "Q8_0"), (p + "attn_k.weight", [n_embd, 256], "Q8_0"),
                  (p + "attn_v.weight", [n_embd, 256], "Q8_0"), (p + "attn_output.weight", [4096, n_embd], "Q4_0")]
        else:
            t += [(p + "ffn_gate_inp.weight", [n_embd, 128], "F32"), (p + "exp_probs_b.bias", [128], "F32"),
                  (p + "ffn_up_exps.weight", [n_embd, 1856, 128], "Q4_0"),
                  (p + "ffn_down_exps.weight", [1856, n_embd, 128], "Q4_0"),
                  (p + "ffn_up_shexp.weight", [n_embd, 3712], "Q8_0"), (p + "ffn_down_shexp.weight", [3712, n_embd], "Q8_0")]
            if latent:
                t.append((p + "ffn_latent_down.weight", [n_embd, 1024], "Q8_0"))
    return meta, t


def write(dirpath: Path, name: str, meta: dict, tensors) -> Path:
    p = dirpath / name
    p.write_bytes(header(meta, tensors))
    return p


class Inspect(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_on(self, meta, tensors, name="m.gguf", **kw):
        first, files, _ = GI.open_model(str(write(self.dir, name, meta, tensors)))
        return GI.inspect(first, files, **kw)

    def test_qwen4exp_runs_on_the_qwen4_engine(self):
        rep = self.run_on(*qwen4exp())
        self.assertTrue(rep["engine"].startswith("mantissa (src/program"))
        self.assertEqual(rep["layers"], 4)
        self.assertEqual([(g["layers"], g["mixer"]) for g in rep["groups"]], [("0-2", "gdn"), ("3", "qsa")])
        self.assertEqual(rep["groups"][0]["ffn"], "moe")
        self.assertIn("hc", rep["groups"][0]["extras"])
        self.assertEqual(rep["qwen4exp"]["refused"], [])
        self.assertTrue(all(rep["qwen4exp"]["fused_instances"].values()))
        self.assertEqual(set(rep["blocks_by_status"]), {"mantissa"})
        self.assertIsNotNone(rep["drafter"])
        # the MTP layer's experts are the drafter's bytes, not the model's
        self.assertGreater(rep["bytes"]["drafter"], 0)
        per_layer = (2 * 2048 * 512 // 256 * 136 + 512 * 2048 // 256 * 144) * 256
        self.assertEqual(rep["bytes"]["experts"], 4 * per_layer)
        self.assertEqual(rep["expert_avg_bytes"], per_layer // 256)

    def test_layers_of_one_kind_are_grouped_wherever_they_are(self):
        rep = self.run_on(*qwen4exp(n_layers=8))
        self.assertEqual([(g["layers"], g["mixer"]) for g in rep["groups"]], [("0-2,4-6", "gdn"), ("3,7", "qsa")])

    def test_qwen4exp_with_other_constants_is_refused_and_other_sizes_run_slower(self):
        rep = self.run_on(*qwen4exp(n_embd=3072, ne=128, k=4, eps=1e-5))
        q = rep["qwen4exp"]
        self.assertEqual(len(q["refused"]), 1)
        self.assertIn("rms_epsilon", q["refused"][0])
        self.assertFalse(any(q["fused_instances"].values()))

    def test_deepseek_shaped_model_of_another_name_goes_to_the_moe_engine_untested(self):
        rep = self.run_on(*deepseek_like())
        self.assertIn("MoE engine", rep["engine"])
        self.assertIn("--arch-untested", rep["engine"])
        self.assertEqual([(g["layers"], g["mixer"], g["ffn"]) for g in rep["groups"]],
                         [("0", "mla", "dense_ffn"), ("1-3", "mla", "moe")])
        st = {b["block"]: b["status"] for b in rep["blocks"]}
        self.assertEqual(st["mla"], "moe")
        self.assertEqual(st["moe"], "mantissa")
        self.assertEqual(st["router_sigmoid"], "moe")
        self.assertEqual(rep["types_without_gpu_kernel"], [])
        self.assertEqual(rep["kv_bytes_a_token"], 4 * (512 + 64) * 2)
        self.assertEqual(rep["drafter"]["layers"], 1)

    def test_nemotron_shaped_model_has_layers_of_one_part_on_the_moe_engine(self):
        rep = self.run_on(*nemotron_like(), context=1000)
        self.assertIn("mantissa-gemma4", rep["engine"])
        self.assertNotIn("--arch-untested", rep["engine"])
        self.assertEqual([(g["layers"], g["mixer"], g["ffn"]) for g in rep["groups"]],
                         [("0", "mamba2", "none"), ("1,3-4", "none", "moe_gateless"), ("2", "gqa", "none")])
        self.assertNotIn("none", {b["block"] for b in rep["blocks"]})
        self.assertEqual(rep["expert_avg_bytes"], 2 * 2688 * 1856 // 32 * 18)
        self.assertEqual(rep["routed_bytes_a_token"], 3 * 6 * rep["expert_avg_bytes"])
        # the attention layer's rows, and the state of the Mamba-2 one
        self.assertEqual(rep["kv_bytes_at_context"], rep["kv_bytes_a_token"] * 1000 + 4096 * 128 * 4)

    def test_experts_between_two_projections_have_no_engine(self):
        rep = self.run_on(*nemotron_like(latent=True))
        self.assertIsNone(rep["engine"])
        self.assertIn("moe_projected", {b["block"] for b in rep["blocks"] if b["status"] == "new"})

    def test_mixtral_shaped_model_uses_plain_attention_and_no_drafter(self):
        rep = self.run_on(*mixtral_like(), context=1000)
        self.assertEqual({g["mixer"] for g in rep["groups"]}, {"gqa"})
        self.assertEqual({b["block"]: b["status"] for b in rep["blocks"]}["gqa"], "moe")
        self.assertIsNone(rep["drafter"])
        self.assertEqual(rep["kv_bytes_a_token"], 3 * int(2 * (128 + 128) * 1.06))
        self.assertEqual(rep["kv_bytes_at_context"], rep["kv_bytes_a_token"] * 1000)
        # a small model: every expert fits on the bigger cards, the share never past 1
        self.assertEqual(rep["cards"][-1]["share"], 1.0)
        self.assertLessEqual(rep["cards"][0]["expert_slots"], rep["cards"][-1]["expert_slots"])

    def test_gemma4_shaped_model_sliding_layers_and_a_dense_ffn_beside_the_experts(self):
        a = "gemma4."
        meta = {"general.architecture": "gemma4", a + "block_count": 6, a + "embedding_length": 1024,
                a + "attention.head_count": 16, a + "attention.head_count_kv": [8, 8, 2, 8, 8, 2],
                a + "attention.key_length": 512, a + "attention.key_length_swa": 256,
                a + "attention.sliding_window": 1024, a + "attention.sliding_window_pattern": 3,
                a + "expert_count": 16, a + "expert_used_count": 4, a + "final_logit_softcapping": 30.0}
        t = []
        for il in range(6):
            p = f"blk.{il}."
            t += [(p + "attn_q.weight", [1024, 4096], "Q8_0"), (p + "attn_k.weight", [1024, 2048], "Q8_0"),
                  (p + "ffn_gate.weight", [1024, 2048], "Q8_0"), (p + "ffn_up.weight", [1024, 2048], "Q8_0"),
                  (p + "ffn_down.weight", [2048, 1024], "Q8_0"), (p + "ffn_gate_inp.weight", [1024, 16], "F32"),
                  (p + "ffn_gate_up_exps.weight", [1024, 1024, 16], "Q4_K"),
                  (p + "ffn_down_exps.weight", [512, 1024, 16], "Q4_K"), (p + "ffn_down_exps.scale", [16], "F32")]
            if il % 3 != 2:
                t.append((p + "attn_v.weight", [1024, 2048], "Q8_0"))
        rep = self.run_on(meta, t, context=4096)
        self.assertEqual([(g["layers"], g["mixer"]) for g in rep["groups"]], [("0-1,3-4", "swa"), ("2,5", "gqa")])
        self.assertIn("dense_beside_moe", rep["groups"][0]["extras"])
        st = {b["block"]: b["status"] for b in rep["blocks"]}
        self.assertEqual((st["dense_beside_moe"], st["softcap"], st["moe_gate_up"]), ("moe", "moe", "moe"))
        swa_row, glob_row = int(8 * 512 * 1.06), int(2 * 512 * 1.06)       # the global layers: keys only
        self.assertEqual(rep["kv_bytes_a_token"], 4 * swa_row + 2 * glob_row)
        self.assertEqual(rep["kv_bytes_at_context"], 4 * swa_row * 1024 + 2 * glob_row * 4096)
        self.assertEqual(rep["types"], {"Q4_K": 12})
        self.assertEqual(rep["types_without_gpu_kernel"], [])

    def test_inkling_shape_goes_to_the_inkling_engine(self):
        meta = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 1,
                "inkling2_loop.loop.count": 2, "inkling2_loop.expert_count": 4, "inkling2_loop.expert_used_count": 2}
        t = [("blk.0.attn_q.weight", [64, 64], "F16"), ("blk.0.attn_k.weight", [64, 64], "F16"),
             ("blk.0.attn_v.weight", [64, 64], "F16"), ("blk.0.attn_rel.weight", [64, 8], "F16"),
             ("blk.0.ffn_gate_up_exps.weight", [64, 256, 4], "Q8_0"), ("blk.0.ffn_down_exps.weight", [128, 64, 4], "Q8_0")]
        rep = self.run_on(meta, t)
        self.assertIn("mantissa-ik2", rep["engine"])
        st = {b["block"]: b["status"] for b in rep["blocks"]}
        self.assertEqual(st["inkling_attn"], "ik2")
        self.assertEqual(st["moe_gate_up"], "moe")
        self.assertEqual(st["loop"], "ik2")

    def test_shards_are_read_together_from_any_one(self):
        meta, t = mixtral_like()
        half = len(t) // 2
        write(self.dir, "m-00001-of-00002.gguf", {**meta, "split.count": 2}, t[:half])
        second = write(self.dir, "m-00002-of-00002.gguf", {"split.count": 2}, t[half:])
        first, files, _ = GI.open_model(str(second))
        self.assertEqual(len(files), 2)
        rep = GI.inspect(first, files)
        self.assertEqual(rep["layers"], 3)
        self.assertEqual(rep["architecture"], "llama")

    def test_a_remote_file_is_read_in_ranges_up_to_its_header(self):
        meta, t = mixtral_like()
        blob = header(meta, t) + b"\0" * (5 << 20)      # weights the reader must never ask for
        asked = []

        class Resp(io.BytesIO):
            status = 206

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def opener(req):
            lo, hi = map(int, req.get_header("Range")[6:].split("-"))
            asked.append((lo, hi))
            return Resp(blob[lo:hi + 1])

        first, _files, fetched = GI.open_model("hf:org/repo/m.gguf", "abc", opener=opener)
        self.assertEqual(first.metadata["general.architecture"], "llama")
        self.assertEqual(asked, [(0, (1 << 20) - 1)])
        self.assertEqual(fetched, 1 << 20)
        self.assertEqual(GI.hf_url("hf:org/repo/dir/m.gguf", "abc"),
                         "https://huggingface.co/org/repo/resolve/abc/dir/m.gguf")

    def test_text_report_names_every_block(self):
        rep = self.run_on(*deepseek_like())
        out = GI.text(rep)
        for b in rep["blocks"]:
            self.assertIn(b["block"], out)
        self.assertIn("MoE engine", out)

    def test_a_dense_model_has_no_engine(self):
        meta = {"general.architecture": "llama", "llama.block_count": 2, "llama.embedding_length": 64,
                "llama.attention.head_count": 4, "llama.attention.head_count_kv": 2}
        t = []
        for il in range(2):
            p = f"blk.{il}."
            t += [(p + "attn_q.weight", [64, 64], "F16"), (p + "attn_k.weight", [64, 32], "F16"),
                  (p + "attn_v.weight", [64, 32], "F16"), (p + "attn_output.weight", [64, 64], "F16"),
                  (p + "ffn_gate.weight", [64, 128], "F16"), (p + "ffn_up.weight", [64, 128], "F16"),
                  (p + "ffn_down.weight", [128, 64], "F16")]
        rep = self.run_on(meta, t)
        self.assertIsNone(rep["engine"])
        self.assertIn("no Mantissa engine", GI.text(rep))


if __name__ == "__main__":
    unittest.main()
