"""tools/model_add.py: what was typed, and the verdict on header-only GGUFs written here (test_gguf_inspect's) - a
Qwen3-MoE-shaped file goes to the MoE engine; what Mantissa's own engines do not run, or were not checked on - a dense
model, another architecture, another tokenizer - to llama.cpp, and what neither runs is refused saying why; a repository read through a fake Hugging Face.  No network.

    python -m unittest tools.test_model_add
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_add as MA  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
import strata_tokenizer as ST  # noqa: E402
from test_gguf_inspect import deepseek_like, header, mixtral_like, qwen4exp  # noqa: E402


def with_tokenizer(meta: dict, model="gpt2", pre="qwen2", template=True) -> dict:
    out = dict(meta, **{"tokenizer.ggml.model": model, "tokenizer.ggml.pre": pre})
    if template:
        out["tokenizer.chat_template"] = "{% for m in messages %}{{ m.content }}{% endfor %}"
    return out


def qwen3moe(n_layers=3, n_embd=1024, ne=16, k=4):
    meta, t = mixtral_like(n_layers, n_embd, ne, k)
    meta = {k_.replace("llama.", "qwen3moe."): v for k_, v in meta.items()}
    meta["general.architecture"] = "qwen3moe"
    meta["general.name"] = "Qwen3 30B A3B Instruct 2507"
    return with_tokenizer(meta), t


def dense(n_layers=2, n_embd=512):
    a = "llama."
    meta = with_tokenizer({"general.architecture": "llama", a + "block_count": n_layers, a + "embedding_length": n_embd,
                           a + "attention.head_count": 8}, pre="llama-bpe")
    t = [("token_embd.weight", [n_embd, 1000], "Q4_K")]
    for il in range(n_layers):
        p = f"blk.{il}."
        t += [(p + "attn_q.weight", [n_embd, n_embd], "Q4_K"), (p + "attn_k.weight", [n_embd, 128], "Q4_K"),
              (p + "attn_v.weight", [n_embd, 128], "Q4_K"), (p + "attn_output.weight", [n_embd, n_embd], "Q4_K"),
              (p + "ffn_gate.weight", [n_embd, 2048], "Q4_K"), (p + "ffn_up.weight", [n_embd, 2048], "Q4_K"),
              (p + "ffn_down.weight", [2048, n_embd], "Q4_K")]
    return meta, t


def whole(p: Path, meta, tensors) -> Path:
    """A GGUF as long as its header says (a sparse file: its weights are never read)."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(header(meta, tensors))
    size = GGUFFile(p).whole_size()
    with open(p, "r+b") as f:
        f.truncate(max(size, p.stat().st_size))
    return p


class Parse(unittest.TestCase):
    def test_repositories_in_every_form(self):
        self.assertEqual(MA.parse("unsloth/Qwen3-30B-A3B-GGUF"),
                         {"kind": "repo", "repo": "unsloth/Qwen3-30B-A3B-GGUF", "quant": None, "file": None})
        self.assertEqual(MA.parse("  unsloth/Qwen3-30B-A3B-GGUF:UD-Q4_K_XL ")["quant"], "UD-Q4_K_XL")
        self.assertEqual(MA.parse("hf:org/name")["repo"], "org/name")
        self.assertEqual(MA.parse("https://huggingface.co/org/Some-Model-GGUF")["repo"], "org/Some-Model-GGUF")
        got = MA.parse("https://huggingface.co/org/M-GGUF/blob/main/M-Q4_K_M.gguf")
        self.assertEqual((got["repo"], got["quant"], got["file"]), ("org/M-GGUF", "Q4_K_M", "M-Q4_K_M.gguf"))
        self.assertEqual(MA.parse("https://huggingface.co/unsloth/X-GGUF/tree/main/UD-Q4_K_XL")["quant"], "UD-Q4_K_XL")

    def test_a_file_on_this_pc(self):
        self.assertEqual(MA.parse("/models/x.gguf")["kind"], "file")
        self.assertEqual(MA.parse(r"C:\models\x.gguf")["kind"], "file")
        self.assertEqual(MA.parse("~/x.gguf")["kind"], "file")

    def test_a_folder_on_this_pc(self):
        for path in ("/models/mine", r"C:\models\mine", "C:/models", "~/models", ".\\models", r"\\nas\models"):
            self.assertEqual(MA.parse(path)["kind"], "folder", path)
        self.assertEqual(MA.parse("models/mine")["kind"], "repo")               # (ORG/NAME: as it always was)

    def test_anything_else_is_refused(self):
        for bad in ("", "   ", "just words", "a/b/c/d"):
            with self.assertRaises(ValueError):
                MA.parse(bad)


class Verdict(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def file(self, meta, tensors, name="m.gguf") -> str:
        return str(whole(self.dir / name, meta, tensors))

    def test_qwen3moe_goes_to_the_moe_engine_checked(self):
        v = MA.look(self.file(*qwen3moe()))
        self.assertTrue(v["ok"], v["problems"])
        self.assertEqual((v["family"], v["untested"], v["engine"]), ("moe", False, "MoE engine"))
        self.assertEqual(v["name"], "Qwen3 30B A3B Instruct 2507")
        self.assertIn(MA.NOT_MEASURED, v["warnings"])
        self.assertNotIn(MA.UNTESTED, v["warnings"])
        self.assertEqual(v["notes"], [MA.MOE_LIMITS])
        self.assertEqual(v["source"], str(self.dir / "m.gguf"))

    def goes_to_llama(self, v):
        self.assertTrue(v["ok"], v["problems"])
        self.assertEqual((v["family"], v["engine"], v["untested"], v["warnings"]), ("llama", "llama.cpp", False, [MA.NOT_MEASURED]))
        self.assertIn(MA.LLAMA_LIMITS, v["notes"])

    def test_an_architecture_the_moe_engine_was_not_checked_on_goes_to_llama_cpp(self):
        meta, t = deepseek_like()
        self.goes_to_llama(MA.look(self.file(with_tokenizer(meta, pre="deepseek-v3"), t)))
        with patch.object(MA.llamacpp, "ARCHS", frozenset()):                     # (llama.cpp has not got it either)
            v = MA.look(self.file(with_tokenizer(meta, pre="deepseek-v3"), t))
        self.assertEqual((v["ok"], v["family"], v["untested"]), (True, "moe", True))
        self.assertIn(MA.UNTESTED, v["warnings"])

    def test_flint_stays_on_the_moe_engine(self):
        meta, t = qwen3moe()
        meta = {k.replace("qwen3moe.", "flint."): v for k, v in meta.items()}
        v = MA.look(self.file(dict(meta, **{"general.architecture": "flint", "tokenizer.ggml.pre": "flint"}), t))
        self.assertEqual((v["ok"], v["family"], v["untested"]), (True, "moe", True), v["problems"])

    def test_a_tokenizer_mantissa_does_not_read_goes_to_llama_cpp(self):
        meta, t = qwen3moe()
        self.goes_to_llama(MA.look(self.file(dict(meta, **{"tokenizer.ggml.pre": "llama-bpe"}), t)))
        self.goes_to_llama(MA.look(self.file(dict(meta, **{"tokenizer.ggml.model": "llama"}), t)))
        with patch.object(MA.llamacpp, "ARCHS", frozenset()):
            v = MA.look(self.file(dict(meta, **{"tokenizer.ggml.pre": "llama-bpe"}), t))
            self.assertFalse(v["ok"])
            self.assertTrue(any("llama-bpe" in p for p in v["problems"]), v["problems"])
            v = MA.look(self.file(dict(meta, **{"tokenizer.ggml.model": "llama"}), t))
            self.assertTrue(any("kind Mantissa does not read" in p for p in v["problems"]), v["problems"])

    def test_no_chat_template_is_refused(self):
        meta, t = qwen3moe()
        meta.pop("tokenizer.chat_template")
        v = MA.look(self.file(meta, t))
        self.assertIn("it has no chat template", v["problems"])

    def test_a_dense_model_goes_to_llama_cpp(self):
        meta, t = dense()
        with patch.object(MA.llamacpp, "installed", return_value=None):
            v = MA.look(self.file(meta, t))
        self.goes_to_llama(v)
        self.assertIn(MA.LLAMA_DOWNLOAD, v["notes"])
        with patch.object(MA.llamacpp, "installed", return_value={"tag": "b1"}):
            self.assertNotIn(MA.LLAMA_DOWNLOAD, MA.look(self.file(meta, t))["notes"])

    def test_what_neither_runs_is_refused_saying_why(self):
        meta, t = dense()
        v = MA.look(self.file(dict(meta, **{"general.architecture": "newthing"}), t))
        self.assertEqual((v["ok"], v["family"]), (False, None))
        self.assertIn("neither Mantissa nor llama.cpp runs the architecture newthing", v["problems"])
        meta.pop("tokenizer.chat_template")
        self.assertIn("it has no chat template", MA.look(self.file(meta, t))["problems"])

    def test_qwen4exp_goes_to_its_own_setup(self):
        meta, t = qwen4exp(n_layers=40)
        v = MA.look(self.file(with_tokenizer(meta, pre="qwen4"), t))
        self.assertEqual((v["family"], v["name"], v["engine"]), ("qwen", "Qwen4-35B-A3B", "Qwen4 engine"))

    def test_another_qwen4exp_keeps_its_own_name(self):
        # Qwen3.8-Flash-Next: the same architecture and setup, 48 layers of 512 experts - not Qwen4-35B-A3B
        meta, t = qwen4exp(n_layers=48, n_embd=2560, n_ff=640, ne=512)
        v = MA.look(self.file(with_tokenizer(meta, pre="qwen4"), t))
        self.assertEqual((v["family"], v["name"], v["engine"]), ("qwen", "tiny qwen4exp", "Qwen4 engine"))
        repo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
        self.assertEqual(MA.shown_name("qwen", {"layers": 48, "experts": 512}, repo), "Qwen3.8-Flash-Next-GSQ-RCO")
        self.assertEqual(MA.shown_name("qwen", {"layers": 48, "experts": 512, "basename": "Qwen3.8-Flash-Next"}, repo),
                         "Qwen3.8-Flash-Next")                  # (its header's base name, as its own model)

    def test_every_pre_the_route_takes_is_one_the_tokenizer_reads(self):
        for pre in ("qwen2", "glm4", "deepseek-v3", "flint", "qwen35"):
            self.assertIsNone(MA.tokenizer_problem({"tokenizer": {"model": "gpt2", "pre": pre}}))
            self.assertIn(pre, ST.KNOWN_PRE)


def cut(p: Path, keep=0.5) -> Path:
    """A download that stopped halfway."""
    with open(p, "r+b") as f:
        f.truncate(int(p.stat().st_size * keep))
    return p


class Folder(unittest.TestCase):
    """A folder on this PC: every model in it, once, with what stops the ones that can't run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()

    def rows(self, where=None) -> dict:
        got = MA.look(str(where or self.dir))
        self.assertEqual((got["kind"], got["partial"]), ("folder", False))
        return {r["name"]: r for r in got["files"]}

    def test_every_model_with_its_engine(self):
        whole(self.dir / "Qwen3-30B-Q4_K_M.gguf", *qwen3moe())
        whole(self.dir / "deep" / "er" / "dense.gguf", *dense())
        rows = self.rows()
        self.assertEqual({n: (r["ok"], r["family"], r["where"]) for n, r in rows.items()},
                         {"Qwen3-30B-Q4_K_M": (True, "moe", ""), "dense": (True, "llama", "deep/er")})
        # (what a row gives is what look() takes: the same verdict as the file typed)
        v = MA.look(rows["Qwen3-30B-Q4_K_M"]["path"])
        self.assertEqual((v["ok"], v["family"], v["warnings"]), (True, "moe", [MA.NOT_MEASURED]))

    def test_a_split_model_is_one_and_a_missing_shard_is_named(self):
        meta, t = dense()
        for i in (1, 2):
            whole(self.dir / f"big-0000{i}-of-00002.gguf", meta, t[(i - 1) * 8:i * 8])
        for i in (1, 3):
            whole(self.dir / f"lost-0000{i}-of-00003.gguf", meta, t)
        whole(self.dir / "tail-00002-of-00002.gguf", meta, t)                     # (its first shard is the lost one)
        rows = self.rows()
        gone = lambda n: f"{n} is missing, so put it in the same folder or download the model again"   # noqa: E731
        self.assertEqual({n: (r["files"], r["ok"], r["problems"]) for n, r in rows.items()},
                         {"big": (2, True, []), "lost": (3, False, [gone("lost-00002-of-00003.gguf")]),
                          "tail": (2, False, [gone("tail-00001-of-00002.gguf")])})
        with self.assertRaises(ValueError) as e:                                  # (typed on its own: no whole path)
            MA.look(str(self.dir / "lost-00001-of-00003.gguf"))
        self.assertEqual(str(e.exception), gone("lost-00002-of-00003.gguf") + ".")
        self.assertEqual(list(rows)[0], "big")                                    # (what runs comes first)

    def test_files_that_go_with_a_model_are_left_out(self):
        whole(self.dir / "dense.gguf", *dense())
        clip = {"general.architecture": "clip"}
        whole(self.dir / "mistral5-nano-mmproj-F16.gguf", clip, [("v.patch_embd.weight", [64, 64], "F32")])
        whole(self.dir / "encoder.gguf", clip, [("v.patch_embd.weight", [64, 64], "F32")])   # (by its header alone)
        whole(self.dir / "mistral5-nano-vocab.gguf", dense()[0], [])
        whole(self.dir / "table.gguf", dense()[0], [("per_layer_token_embd.weight", [64, 64], "F32")])
        whole(self.dir / "layer.gguf", dense()[0], [("blk.40.attn_q.weight", [64, 64], "F32")])
        whole(self.dir / "MTP" / "drafter.gguf", *dense())
        self.assertEqual(list(self.rows()), ["dense"])
        v = MA.look(str(self.dir / "encoder.gguf"))                                # (typed: the file is named, no model)
        self.assertEqual((v["ok"], v["file_name"], v["problems"]),
                         (False, "encoder.gguf", ["it is an image encoder, not a model"]))

    def test_an_image_encoder_is_its_own_models(self):
        """The mmproj of another model beside a file doesn't make it read images: the pictures' width, then the name."""
        meta, t = dense()
        eye = lambda name, wide: (dict({"general.architecture": "clip", "general.type": "mmproj",   # noqa: E731
                                        "clip.vision.projection_dim": wide}, **({"general.name": name} if name else {})),
                                  [("v.patch_embd.weight", [64, 64], "F32")])
        beside = MA.hf_quant.projector_beside
        a = whole(self.dir / "Mine-8B-Q4_K_M.gguf", dict(meta, **{"general.name": "Mine 8B",
                                                                  "llama.embedding_length": 512}), t)
        self.assertIsNone(beside(a))
        its = whole(self.dir / "mmproj-F16.gguf", *eye("", 1024))
        self.assertIsNone(beside(a))                                               # (another width: refused when it starts)
        whole(its, *eye("", 512))
        self.assertEqual(beside(a), its)                                           # (alone in the folder with it)
        self.assertIn(MA.LLAMA_IMAGES, MA.look(str(a))["notes"])
        b = whole(self.dir / "Other-8B-Q4_K_M.gguf", dict(meta, **{"general.name": "Other 8B"}), t)
        self.assertEqual((beside(a), beside(b)), (None, None))                     # (whose is it?  neither's)
        named = whole(self.dir / "mmproj-Mine-8B-BF16.gguf", *eye("Mine 8B", 512))
        self.assertEqual((beside(a), beside(b)), (named, None))
        self.assertIn(MA.LLAMA_LIMITS, MA.look(str(b))["notes"])

    def test_why_one_does_not_run(self):
        meta, t = dense()
        cut(whole(self.dir / "half.gguf", meta, t))
        whole(self.dir / "new.gguf", dict(meta, **{"general.architecture": "newthing"}), t)
        whole(self.dir / "nano.gguf", dict(meta, **{"general.architecture": "nemochonk"}), t)
        (self.dir / "page.gguf").write_bytes(b"<html>not a model</html>" * 9)
        why = {n: r["problems"] for n, r in self.rows().items()}
        self.assertRegex(why["half"][0], r"^it is incomplete, \d+\.\d GB of \d+\.\d$")
        self.assertEqual(why["new"], ["neither Mantissa nor llama.cpp runs the architecture newthing"])
        self.assertEqual(why["nano"], ["Mantissa runs Mistral 5 Nano only in the files its Models page lists"])
        self.assertEqual(why["page"], ["it is damaged, or not a GGUF Mantissa can read"])
        # the file typed on its own says the same
        v = MA.look(str(self.dir / "half.gguf"))
        self.assertEqual((v["ok"], v["problems"], v["warnings"]), (False, why["half"], []))

    def test_a_mistral_5_nano_of_the_list_runs(self):
        mantissa = MA.setup_module()
        meta, t = dense()
        name = "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
        p = whole(self.dir / name.replace(".gguf", " (1).gguf"), dict(meta, **{"general.architecture": "nemochonk"}), t)
        with patch.dict(mantissa.MISTRAL5_QUANTS, {"UD-IQ2_XXS": (name, p.stat().st_size / 1e9, "")}):
            v = MA.look(str(p))
        self.assertEqual((v["ok"], v["family"], v["listed"], v["name"], v["warnings"], v["notes"]),
                         (True, "mistral5", "UD-IQ2_XXS", "Mistral 5 Nano", [], [MA.LISTED_NOTE]))

    def test_no_model_there(self):
        with self.assertRaisesRegex(ValueError, "^No GGUF file in "):
            self.rows()
        whole(self.dir / "mmproj-F16.gguf", {"general.architecture": "clip"}, [("v.a", [64, 64], "F32")])
        with self.assertRaisesRegex(ValueError, "only files that go with one"):
            self.rows()
        with self.assertRaisesRegex(ValueError, "^No such folder"):
            MA.look(str(self.dir / "nowhere"))
        (self.dir / "notes.txt").write_text("x")
        with self.assertRaisesRegex(ValueError, "notes.txt is not a .gguf file"):
            MA.look(str(self.dir / "notes.txt"))

    def test_the_same_file_under_two_names_is_listed_once(self):
        import os
        a = whole(self.dir / "a.gguf", *dense())
        try:
            os.link(a, self.dir / "b.gguf")
        except OSError:
            self.skipTest("no hard links here")
        self.assertEqual(list(self.rows()), ["a"])

    def test_hugging_faces_cache_keeps_the_names(self):
        blobs, snap = self.dir / "blobs", self.dir / "snapshots" / "abc"
        snap.mkdir(parents=True)
        meta, t = dense()
        for i in (1, 2):
            whole(blobs / f"sha{i}", meta, t[(i - 1) * 8:i * 8])
            try:
                (snap / f"big-0000{i}-of-00002.gguf").symlink_to(blobs / f"sha{i}")
            except OSError:
                self.skipTest("no links here")
        v = MA.look(str(snap / "big-00001-of-00002.gguf"))
        self.assertEqual((v["ok"], v["files"], v["path"]), (True, 2, str(snap / "big-00001-of-00002.gguf")))

    def test_its_limits(self):
        for i in range(5):
            whole(self.dir / f"m{i}.gguf", *dense())
        with patch.object(MA, "FOLDER_MODELS", 3):
            got = MA.look(str(self.dir))
        self.assertEqual((len(got["files"]), got["partial"]), (3, True))
        with patch.object(MA, "FOLDER_READ_S", 0.0):                              # (listed, its header read when picked)
            self.assertEqual({r["ok"] for r in MA.look(str(self.dir))["files"]}, {None})

    def test_another_device_can_not_list_a_folder(self):
        whole(self.dir / "dense.gguf", *dense())
        for path in (self.dir, self.dir / "nowhere"):                             # (nor learn which ones are there)
            with self.assertRaises(ValueError) as e:
                MA.look(str(path), folders=False)
            self.assertEqual(str(e.exception), MA.FOLDER_HERE)
        self.assertTrue(MA.look(str(self.dir / "dense.gguf"), folders=False)["ok"])


class PreTokenizers(unittest.TestCase):
    """The byte-level pre-tokenizers added for other models, as llama.cpp's src/llama-vocab.cpp writes them: the splits
    below were checked against Hugging Face tokenizers' Sequence of Splits (isolated) over the same regexes."""

    def split(self, pre, text):
        b2u = ST.bytes_to_unicode()
        return ST.Tokenizer([b2u[i] for i in range(256)], [], [1] * 256, pre=pre)._split(text)

    def test_flint_cuts_words_at_case_changes_and_numbers_in_threes(self):
        self.assertEqual(self.split("flint", "camelCaseWords and HTTPServer"),
                         ["camel", "Case", "Words", " and", " HTTPServer"])
        self.assertEqual(self.split("flint", "Hello, World! It's 12345 apples."),
                         ["Hello", ",", " World", "!", " It's", " ", "123", "45", " apples", "."])
        self.assertEqual(self.split("flint", "你好世界 カタカナ"), ["你好世界", " ", "カタカナ"])
        self.assertEqual(len(ST.pre_patterns("flint")), 3)

    def test_glm4_and_deepseek3(self):
        self.assertEqual(self.split("glm4", "abc 12345"), ["abc", " ", "123", "45"])
        self.assertEqual(self.split("deepseek-v3", "x=12345;你好"), ["x", "=", "123", "45", ";", "你好"])


class FakeHF:
    """huggingface.co's API for one repository: its commit, its file tree, its card; the files' headers by range."""

    def __init__(self, repo: str, files: dict, gated=False):
        self.repo, self.files, self.gated = repo, files, gated

    def __call__(self, req):
        url = req.full_url
        if url.endswith(f"/api/models/{self.repo}"):
            return self._json({"id": self.repo, "gated": self.gated})
        if "/revision/" in url:
            return self._json({"sha": "abc123"})
        if "/tree/" in url:
            return self._json([{"type": "file", "path": n, "size": len(b) * 1000,
                                "lfs": {"oid": "0" * 64, "size": len(b) * 1000}} for n, b in self.files.items()])
        name = url.rsplit("/", 1)[-1]
        if name in self.files:
            lo, hi = map(int, req.headers["Range"].split("=")[1].split("-"))
            return _Resp(self.files[name][lo:hi + 1], 206)
        raise urllib.error.HTTPError(url, 404, "not found", {}, None)

    @staticmethod
    def _json(v):
        return _Resp(json.dumps(v).encode(), 200)


class _Resp(io.BytesIO):
    def __init__(self, body, status):
        super().__init__(body)
        self.status = status
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Repository(unittest.TestCase):
    def setUp(self):
        meta, t = qwen3moe()
        self.hf = FakeHF("someone/Qwen3-30B-A3B-Instruct-2507-GGUF", {
            "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf": header(meta, t),
            "Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf": header(meta, t) + b"\0" * 400,
            "mmproj-F16.gguf": b"x"})

    def test_a_repository_lists_its_quants_smallest_first(self):
        v = MA.look("someone/Qwen3-30B-A3B-Instruct-2507-GGUF", opener=self.hf)
        self.assertEqual(v["kind"], "repo")
        self.assertEqual([q["quant"] for q in v["quants"]], ["Q4_K_M", "Q8_0"])

    def test_one_quant_is_looked_at(self):
        v = MA.look("someone/Qwen3-30B-A3B-Instruct-2507-GGUF:q4_k_m", opener=self.hf)
        self.assertTrue(v["ok"], v["problems"])
        self.assertEqual((v["family"], v["quant"], v["source"]),
                         ("moe", "Q4_K_M", "someone/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M"))
        self.assertEqual(v["name"], "Qwen3-30B-A3B-Instruct-2507")

    def test_a_model_on_llama_cpp_says_whether_it_reads_images(self):
        name, (meta, t) = "Llama-9-8B-Q4_K_M.gguf", dense()
        for files, note in (({}, MA.LLAMA_LIMITS), ({"mmproj-BF16.gguf": b"x", "mmproj-F16.gguf": b"x"}, MA.LLAMA_IMAGES)):
            v = MA.look("someone/Llama-9-8B-GGUF:Q4_K_M", opener=FakeHF("someone/Llama-9-8B-GGUF", {
                name: header(meta, t), **files}))
            self.assertEqual((v["family"], [n for n in v["notes"] if n in (MA.LLAMA_LIMITS, MA.LLAMA_IMAGES)]),
                             ("llama", [note]))

    def test_the_image_encoder_of_a_repository(self):
        P = MA.hf_quant.projector
        self.assertEqual(P(["mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf", "m-F16.gguf"]), "mmproj-F16.gguf")
        self.assertEqual(P(["mmproj-F32.gguf", "mmproj-BF16.gguf"]), "mmproj-BF16.gguf")
        self.assertEqual(P(["other/mmproj-F16.gguf", "Q4/mmproj-Q8_0.gguf"], "Q4/m.gguf"), "Q4/mmproj-Q8_0.gguf")
        self.assertIsNone(P(["m-F16.gguf"]))

    def test_an_expired_token_is_left_out(self):
        H, sent = MA.hf_quant, []

        def hub(private):
            def answer(req, timeout=None):
                sent.append(req.get_header("Authorization"))
                if sent[-1] or private:
                    raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))
                return self.hf(req)
            return answer
        with patch.dict("os.environ", {"HF_TOKEN": "old"}), patch.object(H, "REFUSED", None):
            with patch.object(H.urllib.request, "urlopen", hub(False)):
                v = MA.look("someone/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M")
            self.assertTrue(v["ok"], v["problems"])
            self.assertEqual([a for a in sent if a], ["Bearer old"])                  # (tried once, then left out)
            with patch.object(H.urllib.request, "urlopen", hub(True)), self.assertRaises(ValueError) as e:
                MA.look("someone/private-GGUF:Q4_K_M")
            self.assertIn("refused your token", str(e.exception))

    def test_a_quant_it_does_not_have(self):
        with self.assertRaises(ValueError) as e:
            MA.look("someone/Qwen3-30B-A3B-Instruct-2507-GGUF:IQ1_S", opener=self.hf)
        self.assertIn("Q4_K_M", str(e.exception))

    def test_a_repository_not_there(self):
        with self.assertRaises(ValueError) as e:
            MA.look("nobody/nothing", opener=FakeHF("x/y", {}))
        self.assertIn("not found", str(e.exception))

    def test_what_hugging_face_answers_is_not_no_connection(self):
        def says(code):
            def answer(req):
                raise urllib.error.HTTPError(req.full_url, code, "", {}, None) if code else urllib.error.URLError("no route")
            return answer
        for code, text in ((429, "Hugging Face is busy. Try again in a minute."),
                           (503, "Hugging Face answered with error 503. Try again later.")):
            with self.assertRaises(ValueError) as e:
                MA.look("someone/x-GGUF", opener=says(code))
            self.assertEqual(str(e.exception), text)
        with self.assertRaises(OSError):                                          # (no answer: the page says so)
            MA.look("someone/x-GGUF", opener=says(None))

    def test_a_quant_of_the_setups_list(self):
        """ISTA-DASLab's GSQ-RCO IQ3_XXS, by its repository's address: the listed model - its second file read where the
        list says it is -, in either version it was published in; another file there is anyone's."""
        repo, name = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        man = json.loads((MA.Q.QWEN4_MANIFESTS / MA.Q.qwen4_manifest_name("qwen4-35b-gsq-iq3_xxs")).read_text(encoding="utf-8"))
        meta, t = qwen4exp()
        body, asked = header(with_tokenizer(meta), t), []

        def answer(req):
            asked.append(req.full_url)
            if "/tree/" in req.full_url:
                return FakeHF._json([{"type": "file", "path": name, "size": 15537914144, "lfs": {"oid": sha, "size": 15537914144}}])
            if "/resolve/" in req.full_url and repo not in req.full_url:
                return _Resp(header({"general.architecture": "qwen4exp"}, []).ljust(1 << 20, b"\0"), 206)
            return FakeHF(repo, {name: body})(req)
        for sha in (man["files"][name][1], *man["also_sha256"][name]):
            v = MA.look(f"{repo}:IQ3_XXS", opener=answer)
            self.assertEqual((v["ok"], v["family"], v["listed"], v["files"], v["warnings"]),
                             (True, "qwen", "qwen4-35b-gsq-iq3_xxs", 2, []), v["problems"])
        self.assertTrue(any("/unsloth/Qwen4-35B-A3B-GGUF/resolve/" in u for u in asked))
        sha = "0" * 64
        with self.assertRaisesRegex(ValueError, "doesn't have the whole IQ3_XXS: .*-00002-of-00002.gguf is missing"):
            MA.look(f"{repo}:IQ3_XXS", opener=answer)


if __name__ == "__main__":
    unittest.main()
