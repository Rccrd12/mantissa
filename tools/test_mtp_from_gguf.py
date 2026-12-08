"""tools/mtp_from_gguf.py on two small qwen4exp GGUFs with the same NextN block (2 experts, not 256): one shaped as a
model's shard 1 (its metadata whole, the block at blk.<block_count - 1>), one as a standalone MTP GGUF (llama.cpp's
convert_hf_to_gguf.py --mtp, unsloth's MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf: the block under its own number, sizes left
out of the metadata, the [down | inject] pairs merged).  The drafter's files must come out the same from both.  Needs
llama.cpp's gguf-py (tools/_paths.py); no GPU, network or model downloads.

    python -m unittest tools.test_mtp_from_gguf
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from _paths import gguf_py
    sys.path.insert(0, gguf_py())
    import gguf
except (ImportError, SystemExit):          # (gguf_py() exits when llama.cpp's gguf-py is not there)
    gguf = None

H, FF, NE, HC = 2048, 512, 2, 4            # (the drafter's kernel is 2048 x 512; the experts' count is free)
B = 40                                     # (Qwen4-35B-A3B's NextN block)


def block(rng) -> dict:
    """The NextN block's tensors (numpy shapes: rows, cols), small where the tool does not care."""
    f = lambda *s: (rng.standard_normal(s) * 0.05).astype(np.float16)   # noqa: E731
    t = {"nextn.eh_proj.weight": f(H, 2 * H), "nextn.enorm.weight": f(H), "nextn.hnorm.weight": f(H),
         "attn_q.weight": f(64, H), "attn_k.weight": f(32, H), "attn_v.weight": f(32, H),
         "attn_output.weight": f(H, 64), "attn_q_norm.weight": f(32), "attn_k_norm.weight": f(32),
         "nextn.hc_head_norm.weight": f(H), "nextn.hc_head_down.weight": f(HC, H), "nextn.hc_head_up.weight": f(HC, H),
         "ffn_gate_inp.weight": f(NE, H), "ffn_gate_shexp.weight": f(64, H), "ffn_up_shexp.weight": f(64, H),
         "ffn_down_shexp.weight": f(H, 64), "ffn_gate_inp_shexp.weight": f(H),
         "ffn_gate_exps.weight": f(NE, FF, H), "ffn_up_exps.weight": f(NE, FF, H), "ffn_down_exps.weight": f(NE, H, FF)}
    for k in ("attn", "ffn"):
        t |= {f"hc_{k}_norm.weight": f(H), f"hc_{k}_down.weight": f(HC * 2, H), f"hc_{k}_up.weight": f(HC, H),
              f"hc_{k}_inject.weight": f(HC, H)}
    return t


def write(path: Path, tensors: dict, n: int, meta: bool, merged: bool) -> None:
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    if meta:
        w.add_uint32("qwen4exp.block_count", n + 1)
        w.add_uint32("qwen4exp.embedding_length", H)
        w.add_uint32("qwen4exp.expert_feed_forward_length", FF)
        w.add_uint32("qwen4exp.expert_count", NE)
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    w.add_tensor("token_embd.weight", np.zeros((8, H), dtype=np.float16))
    for name, x in tensors.items():
        if merged and name.startswith("hc_") and name.endswith(("_down.weight", "_inject.weight")):
            if name.endswith("_down.weight"):      # (llama.cpp's newer converter: [down | inject], the inject last)
                inj = tensors[name.replace("_down.weight", "_inject.weight")]
                w.add_tensor(f"blk.{n}.{name.replace('_down.weight', '_down_inject.weight')}",
                             np.concatenate([x, inj], axis=0))
            continue
        w.add_tensor(f"blk.{n}.{name}", x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@unittest.skipIf(gguf is None, "llama.cpp's gguf-py is not here (tools/_paths.py)")
class MtpFromGgufTests(unittest.TestCase):
    def test_a_standalone_mtp_gguf_builds_the_same_drafter(self):
        t = block(np.random.default_rng(7))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write(tmp / "shard1.gguf", t, B, meta=True, merged=False)
            write(tmp / "mtp.gguf", t, B, meta=False, merged=True)
            outs = []
            for name in ("shard1", "mtp"):
                out = tmp / f"out-{name}"
                r = subprocess.run([sys.executable, str(HERE / "mtp_from_gguf.py"), "--gguf", str(tmp / f"{name}.gguf"),
                                    "--out", str(out)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(f"blk.{B}", r.stdout)
                outs.append(out)
            for f in ("experts.bin", "dense.bin", "dense.txt"):
                self.assertEqual((outs[0] / f).read_bytes(), (outs[1] / f).read_bytes(), f)
            self.assertEqual((outs[0] / "experts.bin").stat().st_size, NE * 3 * (H * FF * 18 // 64))

    def test_a_gguf_without_a_nextn_block_is_refused(self):
        t = {k: v for k, v in block(np.random.default_rng(1)).items() if not k.startswith("nextn.eh_proj")}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.gguf"
            write(p, t, B, meta=True, merged=False)
            r = subprocess.run([sys.executable, str(HERE / "mtp_from_gguf.py"), "--gguf", str(p), "--out",
                                str(Path(tmp) / "out")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
