"""tools/llama_drafter.py: which files are a model's drafter, by their names and headers, on this PC, in its repository
and in llama_drafters.json.  Small GGUF headers and a Hugging Face faked here: no model, no network.

    python -m unittest tools.test_llama_drafter
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import engine_choice as EC  # noqa: E402
import llama_drafter as LD  # noqa: E402
from tools.test_hf_quant import REPO, SHA, FakeHub  # noqa: E402


def gguf(arch: str, tensors=(), words=8, name="", **kv) -> bytes:
    """A GGUF's header: its architecture, numbers (or lists of them), its name, `words` tokens and its tensors' names."""
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()

    def number(v):
        return struct.pack("<IIQ", 9, 5, len(v)) + b"".join(struct.pack("<i", x) for x in v) if isinstance(v, list) else \
            struct.pack("<II", 4, v)
    out = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kv) + 3)
    out += text("general.architecture") + struct.pack("<I", 8) + text(arch)
    out += text("general.name") + struct.pack("<I", 8) + text(name)
    out += text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, words) + b"".join(text(f"t{i}") for i in range(words))
    for k, v in kv.items():
        out += text(f"{arch}.{k}") + number(v)
    for i, t in enumerate(tensors):
        out += text(t) + struct.pack("<IQQIQ", 2, 256, 1, 12, i * 1024)
    return out + b"\0" * 64


MODEL = gguf("qwen35", ["blk.0.ffn_down.weight"], name="Qwen3.5-9B-Tuned", embedding_length=4096, block_count=32)
DFLASH = gguf("dflash", ["blk.0.ffn_down.weight"], embedding_length=4096, block_count=5, target_layers=[1, 15, 29])
OTHER_SIZE = gguf("dflash", ["blk.0.ffn_down.weight"], embedding_length=2560, block_count=5, target_layers=[1, 15, 29])
MTP = gguf("qwen35", ["blk.32.nextn.eh_proj.weight"], embedding_length=4096, block_count=33, nextn_predict_layers=1)
WHOLE = 10 * len(MODEL)                                # (a header alone: as large as the model it stands for)


def read(b: bytes, d: Path) -> tuple:
    f = d / "x.gguf"
    f.write_bytes(b)
    return LD._read(LD.GI.open_model(str(f))[1])


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.model = read(MODEL, self.d)[0]
        (self.d / "x.gguf").unlink()


class Fits(Case):
    def fits(self, b, model=None):
        return LD.fits(read(b, self.d), model or self.model)

    def test_a_drafter_of_the_model(self):
        self.assertEqual((self.fits(DFLASH), self.fits(MTP)), (EC.DFLASH, EC.MTP))

    def test_another_models(self):
        for b in (OTHER_SIZE, MODEL, gguf("dflash", embedding_length=4096, target_layers=[33]),
                  gguf("dflash", words=9, embedding_length=4096, target_layers=[3]),
                  gguf("qwen35", ["blk.0.x.weight", "blk.32.nextn.x.weight"], embedding_length=4096, nextn_predict_layers=1),
                  gguf("gemma4-assistant", embedding_length_out=4096), gguf("clip")):
            self.assertIsNone(self.fits(b))

    def test_layers_run_more_than_once(self):
        loops = read(gguf("nanbeige", embedding_length=4096, block_count=22, num_loops=2), self.d)[0]
        self.assertEqual(self.fits(DFLASH, loops), EC.DFLASH)
        self.assertIsNone(self.fits(DFLASH, {**loops, "nanbeige.num_loops": 1}))

    def test_gemma_4s(self):
        model = read(gguf("gemma4", embedding_length=2560), self.d)[0]
        self.assertEqual(self.fits(gguf("gemma4-assistant", embedding_length=256, embedding_length_out=2560), model), EC.MTP)
        self.assertIsNone(self.fits(gguf("gemma4-assistant", embedding_length=256, embedding_length_out=3840), model))


class Found(Case):
    def test_by_name(self):
        files = [{"path": p, "size": n} for p, n in (
            ("Qwen3.5-9B-MTP-Q4_K_M.gguf", 100), ("mtp-x-BF16.gguf", 9), ("MTP/x-Q8_0.gguf", 5), ("x-DFlash2-Q4_K_M.gguf", 4),
            ("mmproj-mtp.gguf", 2), ("x-Q2_K.gguf", 40), ("prompts.gguf", 1))]
        self.assertEqual([f["path"] for f in LD.named(files, 100)], ["x-DFlash2-Q4_K_M.gguf", "MTP/x-Q8_0.gguf", "mtp-x-BF16.gguf"])

    def test_in_a_folder(self):
        for n, b in (("m-Q4_K_M.gguf", MODEL), ("other-dflash-Q4_0.gguf", OTHER_SIZE), ("cut-dflash-Q4_0.gguf", b"GGUF"),
                     ("notes/m-dflash.gguf", DFLASH), ("dflash/m-dflash-Q8_0.gguf", DFLASH)):
            (self.d / n).parent.mkdir(exist_ok=True)
            (self.d / n).write_bytes(b)
        self.assertEqual(LD.in_folder(self.d, self.model, WHOLE), self.d / "dflash" / "m-dflash-Q8_0.gguf")
        self.assertIsNone(LD.in_folder(self.d / "notes" / "gone", self.model, WHOLE))
        self.assertEqual(LD.whole(self.d / "m-Q4_K_M.gguf"), len(MODEL))

    def test_in_the_models_repository(self):
        hub = FakeHub({"other-dflash-Q4_0.gguf": OTHER_SIZE, "m-dflash-Q8_0.gguf": DFLASH, "m-Q4_K_M.gguf": MODEL})
        tree = [{"path": p, "size": len(b), "sha256": "ab"} for p, b in hub.blobs.items()]
        at = LD.in_repo(REPO, SHA, tree, self.model, WHOLE, hub)
        self.assertEqual(at, {"repo": REPO, "revision": SHA, "path": "m-dflash-Q8_0.gguf", "size": len(DFLASH), "sha256": "ab"})
        self.assertIsNone(LD.in_repo(REPO, SHA, tree[:1], self.model, WHOLE, hub))

    def test_known_by_the_models_name(self):
        """A model made from another has its drafter; one with that name and another size does not."""
        table = self.d / "t.json"
        table.write_text(json.dumps({"Qwen3.5-9B": [REPO, SHA, "d.gguf", 7, "cd"]}))
        with mock.patch.object(LD, "KNOWN", table):
            self.assertEqual(LD.known(self.model, "anything.gguf", FakeHub({"d.gguf": DFLASH}))["path"], "d.gguf")
            self.assertIsNone(LD.known(self.model, "anything.gguf", FakeHub({"d.gguf": OTHER_SIZE})))
            self.assertIsNone(LD.known({**self.model, "general.name": "Mine"}, "mine.gguf", FakeHub({})))


class Table(unittest.TestCase):
    def test_every_entry_is_pinned(self):
        table = json.loads(LD.KNOWN.read_text(encoding="utf-8"))
        self.assertTrue(table)
        for name, (repo, revision, path, size, sha256) in table.items():
            self.assertRegex(repo, r"^[\w.-]+/[\w.-]+$", name)
            self.assertRegex(revision, r"^[0-9a-f]{40}$", name)
            self.assertRegex(sha256, r"^[0-9a-f]{64}$", name)
            self.assertTrue(path.endswith(".gguf") and 0 < size < 3e9, name)

    def test_the_more_precise_name_comes_first(self):
        """DeepSeek-R1-0528-Qwen3-8B is not Qwen3-8B: a name inside another's would answer for it."""
        names = [LD.hf_quant._plain_name(n) for n in json.loads(LD.KNOWN.read_text(encoding="utf-8"))]
        for i, a in enumerate(names):
            self.assertFalse([b for b in names[i + 1:] if a in b], a)


if __name__ == "__main__":
    unittest.main()
