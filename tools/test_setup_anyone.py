"""Anyone else's Gemma 4 26B-A4B and Inkling 2 Mini files (mantissa.py any_repo, any_local): a fine-tune's or someone's
own quant from another Hugging Face repository (--gemma4-repo, --inkling-repo), or a GGUF on this PC (--gemma4-gguf,
--inkling-gguf) - its header checked first, its files in a folder of their own, the config keeping where they came
from, a setup again checking them again.  No network: the repository is tools/hf_quant.py faked, the GGUF on this PC a
header written here.

    python -m unittest tools.test_setup_anyone
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa  # noqa: E402
import mantissa_quants as Q  # noqa: E402
import hf_quant as H  # noqa: E402
from test_gguf_inspect import TYPE, header, qwen4exp  # noqa: E402

ABL = "someone/gemma-4-26B-A4B-it-abliterated-GGUF"
INK = "someone/Inkling-2-Mini-Uncensored-GGUF"
GPU = {"index": 0, "name": "RTX 4060", "vram_gb": 8.0, "arch": "89"}
TYPE.update({"Q4_K": 12, "Q8_0": 8, "F32": 0, "F16": 1})


def args(**kw):
    base = dict(model=None, qwen_quant=None, family=None, yes=False, context=None, models_dir=None, model_dir=None,
                no_search=True, download_model=False, port=None, host=None, api_key=None, env=[], gemma4_quant=None,
                inkling_quant=None, no_vision=True)
    return types.SimpleNamespace(**{**base, **kw})


def gemma4_file(arch="gemma4", per_layer=False):
    """A small Gemma 4 mixture-of-experts GGUF's header (the shapes test_gguf_inspect's)."""
    a = f"{arch}."
    meta = {"general.architecture": arch, a + "block_count": 2, a + "embedding_length": 1024,
            a + "attention.head_count": 16, a + "attention.head_count_kv": 8, a + "attention.key_length": 256,
            a + "expert_count": 16, a + "expert_used_count": 4}
    if per_layer:
        meta[a + "embedding_length_per_layer_input"] = 256
    t = []
    for il in range(2):
        p = f"blk.{il}."
        t += [(p + "attn_q.weight", [1024, 4096], "Q8_0"), (p + "attn_k.weight", [1024, 2048], "Q8_0"),
              (p + "attn_v.weight", [1024, 2048], "Q8_0"), (p + "ffn_gate_inp.weight", [1024, 16], "F32"),
              (p + "ffn_gate_up_exps.weight", [1024, 1024, 16], "Q4_K"),
              (p + "ffn_down_exps.weight", [512, 1024, 16], "Q4_K")]
    return header(meta, t)


def fake_hf(repo_files: dict, arch="gemma4", ok=True, gated=False, token=None, split=False):
    """tools/hf_quant.py as Hugging Face would answer for someone's repository: {quant: bytes}, one file a quant."""
    hf = types.ModuleType("hf_quant")
    stem = lambda repo: repo.split("/", 1)[1].removesuffix("-GGUF")   # noqa: E731
    hf.commit = lambda repo, revision="main", opener=None: "beef"
    hf.tree = lambda repo, sha, opener=None: [{"path": f"{stem(repo)}-{q}.gguf", "size": b, "sha256": "ab" * 32}
                                              for q, b in repo_files.items()]
    hf.quants = lambda tree, repo=None: {H.quant_of(f["path"]): [f] for f in tree}

    def manifest(repo, quant, revision="main", opener=None, look=True):
        files = {f"{stem(repo)}-{quant}.gguf": [repo_files[quant], "cd" * 32]}
        if split:
            files = {f"{quant}-0000{i}-of-00002.gguf": [10**9 * i, "ef" * 32] for i in (1, 2)}
        return {"repo": repo, "revision": "beef", "folder": quant if split else "", "files": files,
                "check": {"ok": ok, "problems": [] if ok else ["no GPU expert kernel for TQ1_0"],
                          "architecture": arch, "types": {"Q4_K": 60}}}
    hf.manifest = manifest
    hf.check_local = H.check_local
    hf.gated = lambda repo, opener=None: gated
    hf.token = lambda: token
    return hf


def quiet():
    return patch.multiple(mantissa, say=lambda *a, **k: None, ok=lambda *a, **k: None, warn=lambda *a, **k: None)


def clear():
    for t in (mantissa.GEMMA4_FOUND, mantissa._gemma4_forms, mantissa.GEMMA4_PARTS, mantissa.INKLING_FOUND,
              mantissa._inkling_forms, mantissa.ANY_SOURCES):
        t.clear()


class Names(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(Q.source_of("UD-Q4_K_XL"), ("unsloth", "UD-Q4_K_XL"))
        self.assertEqual(Q.source_of(f"{ABL}:Q4_K_M"), ("repo", ABL, "Q4_K_M"))
        self.assertEqual(Q.source_of(r"C:\models\mine.gguf"), ("local", r"C:\models\mine.gguf"))
        self.assertEqual(Q.source_of("/m/My-Q4.GGUF"), ("local", "/m/My-Q4.GGUF"))
        self.assertEqual(Q.source_of("not:a-repo"), ("unsloth", "not:a-repo"))

    def test_shown(self):
        self.assertEqual(Q.shown("gemma4", f"{ABL}:Q4_K_M"), "Gemma-4-26B-A4B · someone abliterated Q4_K_M")
        self.assertEqual(Q.shown("gemma4", "/m/mine.gguf"), "Gemma-4-26B-A4B · mine")
        self.assertEqual(Q.shown("gemma4", r"C:\m\gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"), "Gemma-4-26B-A4B · UD-Q4_K_XL")
        self.assertEqual(Q.shown("gemma4", "UD-Q4_K_XL"), "Gemma-4-26B-A4B · unsloth UD-Q4_K_XL")   # (as before)
        self.assertEqual(Q.repo_model(INK), "Uncensored")
        self.assertEqual(Q.config_label({"model_name": "inkling-2-mini", "installer": {"family": "ik2",
                                                                                      "quant": f"{INK}:Q4_K_M"}}),
                         "Inkling-2-Mini · someone Uncensored Q4_K_M")


class Flags(unittest.TestCase):
    def parse(self, *argv):
        ap = argparse.ArgumentParser()
        for f in ("--gemma4-repo", "--gemma4-gguf", "--gemma4-quant", "--inkling-repo", "--inkling-gguf",
                  "--inkling-quant", "--qwen-quant", "--qwen-repo", "--qwen-gguf"):
            ap.add_argument(f)
        a = ap.parse_args(list(argv))
        a.family, a.setup = None, False
        ap.error = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        mantissa.any_option_args(a, ap)
        return a

    def test_a_repo_and_its_quant(self):
        a = self.parse("--gemma4-repo", f"https://huggingface.co/{ABL}", "--gemma4-quant", "Q4_K_M")
        self.assertEqual((a.family, a.setup, a.gemma4_quant), ("gemma4", True, f"{ABL}:Q4_K_M"))
        a = self.parse("--inkling-gguf", "~/x/mine.gguf")
        self.assertEqual((a.family, a.inkling_quant), ("ik2", str(Path("~/x/mine.gguf").expanduser().resolve())))

    def test_refused(self):
        for argv, said in (
                (("--gemma4-repo", ABL, "--gemma4-gguf", "x.gguf"), "give one of them"),
                (("--gemma4-gguf", "x.gguf", "--gemma4-quant", "Q4_K_M"), "is the file itself"),
                (("--inkling-repo", INK, "--qwen-quant", "qwen4-35b"), "Inkling 2 Mini's files"),
                (("--gemma4-repo", ABL), "needs --gemma4-quant")):            # (nothing to ask: no terminal here)
            with self.subTest(argv=argv), patch.object(sys, "stdin", None):
                with self.assertRaises(ValueError) as e:
                    self.parse(*argv)
                self.assertIn(said, str(e.exception))


class FromARepo(unittest.TestCase):
    def setUp(self):
        clear()
        self.addCleanup(clear)

    def test_gemma4(self):
        with patch.dict(sys.modules, {"hf_quant": fake_hf({"Q4_K_M": 16 * 10**9, "IQ2_M": 9 * 10**9})}), quiet():
            key = mantissa.gemma4_quant(args(gemma4_quant=f"{ABL}:q4_k_m"), {})
        self.assertEqual(key, f"{ABL}:Q4_K_M")
        self.assertEqual(mantissa.gemma4_files(key)[:2], ("gemma-4-26B-A4B-it-abliterated-Q4_K_M.gguf", 16.0))
        form = mantissa.gemma4_form(key)
        self.assertEqual((form["repo"], form["revision"], form["sha256"]),
                         (ABL, "beef", {"gemma-4-26B-A4B-it-abliterated-Q4_K_M.gguf": "cd" * 32}))
        self.assertNotIn("gated", form)
        self.assertEqual(mantissa.any_dir(Path("/m/g"), key), Path("/m/g/someone--gemma-4-26B-A4B-it-abliterated-GGUF"))

    def test_inkling(self):
        with patch.dict(sys.modules, {"hf_quant": fake_hf({"Q4_K_M": 16 * 10**9}, arch="inkling2_loop")}), quiet():
            key = mantissa.inkling_quant(args(inkling_quant=f"{INK}:Q4_K_M"), {})
        self.assertEqual((key, mantissa.inkling_files(key)[0]), (f"{INK}:Q4_K_M", "Inkling-2-Mini-Uncensored-Q4_K_M.gguf"))

    def test_refused(self):
        for hf, family, q, said in (
                (fake_hf({"Q4_K_M": 1}, arch="qwen4exp"), "gemma4", f"{ABL}:Q4_K_M", "it is not Gemma 4 26B-A4B"),
                (fake_hf({"Q4_K_M": 1}, ok=False), "gemma4", f"{ABL}:Q4_K_M", "no GPU expert kernel for TQ1_0"),
                (fake_hf({"Q4_K_M": 1}), "gemma4", f"{ABL}:Q8_0", "has no file Q8_0"),
                (fake_hf({"Q4_K_M": 1}, gated=True), "gemma4", f"{ABL}:Q4_K_M", "is gated"),
                (fake_hf({"Q4_K_M": 1}, arch="inkling2", split=True), "ik2", f"{INK}:Q4_K_M", "mantissa-ik2 reads one")):
            with self.subTest(said=said), patch.dict(sys.modules, {"hf_quant": hf}), quiet(), \
                    patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
                with self.assertRaises(SystemExit):
                    mantissa.any_pick(family, q)
                self.assertIn(said, fail.call_args[0][0])
        self.assertEqual((mantissa.GEMMA4_FOUND, mantissa.INKLING_FOUND), ({}, {}))

    def test_gated_with_a_token(self):
        with patch.dict(sys.modules, {"hf_quant": fake_hf({"Q4_K_M": 1}, gated=True, token="hf_x")}), quiet():
            key = mantissa.any_pick("gemma4", f"{ABL}:Q4_K_M")
        self.assertTrue(mantissa.gemma4_form(key)["gated"])

    def test_unsloths_own_repository_is_the_usual_way(self):
        with patch.object(mantissa, "gemma4_another", return_value="UD-Q6_K_XL") as another:
            self.assertEqual(mantissa.any_pick("gemma4", f"{mantissa.GEMMA4_REPO}:UD-Q6_K_XL"), "UD-Q6_K_XL")
        another.assert_called_once_with("UD-Q6_K_XL")

    def test_from_the_terminal_menu(self):
        asked = []

        def choose(question, intro, options, default, yes, outro=()):
            asked.append((question, [o[0] for o in options]))
            return len(options) - 1 if question == "Which file?" else 0

        tty = types.SimpleNamespace(isatty=lambda: True)
        with patch.dict(sys.modules, {"hf_quant": fake_hf({"IQ2_M": 9 * 10**9, "Q4_K_M": 16 * 10**9})}), quiet(), \
                patch.object(mantissa, "choose", choose), patch.object(sys, "stdin", tty), \
                patch.object(mantissa, "in_window", return_value=False), \
                patch("builtins.input", return_value=f"https://huggingface.co/{ABL}"):
            self.assertEqual(mantissa.gemma4_quant(args(), {}), f"{ABL}:IQ2_M")
        self.assertEqual(asked[0][1][-2:], ["Another file ...", "A file of anyone else's ..."])
        self.assertEqual(asked[1], ("Which other file?", ["IQ2_M  9.0 GB", "Q4_K_M  16.0 GB"]))


class OnThisPC(unittest.TestCase):
    def setUp(self):
        clear()
        self.addCleanup(clear)
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)

    def test_checked_by_its_header(self):
        f = self.d / "my-gemma-mix.gguf"
        f.write_bytes(gemma4_file())
        with quiet():
            key = mantissa.any_pick("gemma4", str(f))
        self.assertEqual(key, str(f.resolve()))
        self.assertEqual(mantissa.ANY_SOURCES[key]["dir"], "local--my-gemma-mix")

    def test_refused(self):
        for name, body, family, said in (
                ("q.gguf", header(*qwen4exp()), "gemma4", "it is not Gemma 4 26B-A4B (its architecture: qwen4exp)"),
                ("e4b.gguf", gemma4_file(per_layer=True), "gemma4", "no Mantissa engine runs"),
                ("g.gguf", gemma4_file(), "ik2", "it is not Inkling 2 Mini")):
            f = self.d / name
            f.write_bytes(body)
            with self.subTest(name=name, family=family), quiet(), \
                    patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
                with self.assertRaises(SystemExit):
                    mantissa.any_pick(family, str(f))
                self.assertIn(said, fail.call_args[0][0])


class SetUp(unittest.TestCase):
    """The whole setup of Gemma 4 on someone's file: where it goes, the tokenizer beside it, what the config keeps."""

    def setUp(self):
        clear()
        self.addCleanup(clear)
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "build").mkdir()
        self.exe = self.d / "build" / "mantissa-gemma4"
        self.exe.write_bytes(b"x")

    def run_setup(self, a, hf=None, prev=None):
        got = {"offers": [], "tok": []}

        def offer(a, what, folder, files, m):
            got["offers"].append((folder, [f.name for f in files], m["repo"]))
            for f in files:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"g")
            return True

        def extract(gguf, out, template):
            got["tok"].append((gguf, out))
            (Path(out) / "tokenizer").mkdir(parents=True)
            (Path(out) / "tokenizer" / "vocab.json").write_text("{}")

        st = types.ModuleType("strata_tokenizer")
        st.extract = extract
        mods = {"strata_tokenizer": st, **({"hf_quant": hf} if hf else {})}
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "BUILD", self.d / "build"), \
                patch.object(mantissa, "GEMMA4_EXE", self.exe), \
                patch.object(mantissa, "choose", lambda q, i, o, d, y, outro=(): d), \
                patch.object(mantissa, "check_pc", return_value={"gpus": [GPU]}), \
                patch.object(mantissa, "gemma4_whole", lambda p: p.is_file()), \
                patch.object(mantissa, "offer_download", offer), \
                patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.sh"), \
                patch.object(mantissa, "gemma4_mtp_step", return_value=None), patch.object(mantissa, "engine_step"), \
                patch.object(mantissa, "configs", return_value=[]), patch.dict(sys.modules, mods), \
                patch.object(mantissa, "step"), quiet():
            cfg = mantissa.set_up(a, prev or {})
        return json.loads(Path(cfg).read_text()), got

    def test_from_a_repo(self):
        models = self.d / "models"
        hf = fake_hf({"Q4_K_M": 16 * 10**9})
        cfg, got = self.run_setup(args(models_dir=str(models), family="gemma4", gemma4_quant=f"{ABL}:Q4_K_M"), hf)
        sub = models / mantissa.GEMMA4_DIR / "someone--gemma-4-26B-A4B-it-abliterated-GGUF"
        gguf = sub / "gemma-4-26B-A4B-it-abliterated-Q4_K_M.gguf"
        self.assertEqual(got["offers"], [(sub, [gguf.name], ABL)])
        self.assertEqual(cfg["args"][:2], ["--model", str(gguf)])
        self.assertEqual(cfg["tokenizer"], str(sub / "gemma4" / "tokenizer"))       # (its own, not unsloth's)
        self.assertEqual((cfg["installer"]["quant"], cfg["installer"]["external"]), (f"{ABL}:Q4_K_M", True))
        self.assertEqual(Q.config_label(cfg), "Gemma-4-26B-A4B · someone abliterated Q4_K_M")
        # a setup again: the same file, its repository read again, nothing downloaded again
        clear()
        cfg2, got2 = self.run_setup(args(models_dir=str(models), family="gemma4"), hf, prev=cfg)
        self.assertEqual((cfg2["args"][:2], got2["offers"]), (cfg["args"][:2], []))

    def test_a_gguf_on_this_pc(self):
        f = self.d / "mine" / "my-gemma-mix.gguf"
        f.parent.mkdir()
        f.write_bytes(gemma4_file())
        models = self.d / "models"
        cfg, got = self.run_setup(args(models_dir=str(models), family="gemma4", gemma4_quant=str(f)))
        self.assertEqual((got["offers"], cfg["args"][:2]), ([], ["--model", str(f.resolve())]))
        self.assertEqual(cfg["tokenizer"], str(models / mantissa.GEMMA4_DIR / "local--my-gemma-mix" / "gemma4" / "tokenizer"))
        self.assertEqual(cfg["installer"]["quant"], str(f.resolve()))


class Window(unittest.TestCase):
    def test_set_up_before_offered_again(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        f = d / "mine.gguf"
        f.write_bytes(b"x" * 1000)
        (e,) = mantissa.window_anyones(str(f), mantissa.GEMMA4_DIR)
        self.assertEqual((e["id"], e["label"], e["note"], e["on_pc"]), (str(f), "local mine.gguf", "set up now", True))
        with patch.object(mantissa, "repo_quants", return_value={"Q4_K_M": 16.2}):
            (e,) = mantissa.window_anyones(f"{ABL}:Q4_K_M", mantissa.GEMMA4_DIR)
        self.assertEqual((e["label"], e["size_gb"], e["need_gb"]), ("someone abliterated Q4_K_M", 16.2, 17.2))
        self.assertEqual(mantissa.window_anyones("UD-Q4_K_XL", mantissa.GEMMA4_DIR), [])
        self.assertEqual(mantissa.window_anyones(str(d / "gone.gguf"), mantissa.GEMMA4_DIR), [])


if __name__ == "__main__":
    unittest.main()
