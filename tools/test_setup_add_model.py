"""mantissa.py --add-model: a model by its address (tools/model_add.py's verdict) routed to its family's own setup -
Qwen4-35B-A3B, Gemma 4, Inkling 2 Mini as --qwen-repo / --gemma4-quant / --inkling-quant would set them up - or, for
another mixture-of-experts model the MoE engine composes, set_up_moe: its files downloaded or used where they are, its
tokenizer written from them, a config of its own that the server and the Models page read as family "moe".  No network
and no GPU: tools/model_add.py's look and tools/hf_quant.py are faked, a GGUF on this PC is a header written here.

    python -m unittest tools.test_setup_add_model
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import hf_quant  # noqa: E402
import llama_drafter  # noqa: E402
import mantissa  # noqa: E402
import mantissa_quants as Q  # noqa: E402
import model_add as MA  # noqa: E402
import moe_mtp  # noqa: E402,F401 - (before a test's own hf_quant)
from serve import models as M  # noqa: E402
from test_gguf_inspect import header  # noqa: E402
from test_model_add import cut, dense, qwen3moe, whole  # noqa: E402

REPO = "someone/Qwen3-30B-A3B-Instruct-2507-GGUF"
GPU = {"index": 0, "name": "RTX 4060", "vram_gb": 8.0, "arch": "89"}


def verdict(family, repo=REPO, quant="Q4_K_M", path=None, ok=True, untested=False, arch="qwen3moe"):
    return {"kind": "file", "ok": ok, "family": family, "untested": untested, "engine": MA.ENGINE_SHOWN.get(family),
            "name": MA.FAMILY_SHOWN.get(family) or "Qwen3-30B-A3B-Instruct-2507",
            "file_name": "Qwen3-30B-A3B-Instruct-2507", "architecture": arch, "repo": None if path else repo,
            "quant": None if path else quant, "path": path, "source": path or f"{repo}:{quant}", "size_gb": 17.3,
            "files": 1, "context_trained": 262144, "gated": False, "need_token": False,
            "problems": [] if ok else ["no Mantissa engine runs the architecture llama"],
            "warnings": [MA.NOT_MEASURED] if ok else []}


def quiet():
    return patch.multiple(mantissa, say=lambda *a, **k: None, ok=lambda *a, **k: None, warn=lambda *a, **k: None)


def parser():
    ap = argparse.ArgumentParser()
    for f in ("--add-model", "--gemma4-repo", "--gemma4-gguf", "--gemma4-quant", "--inkling-repo", "--inkling-gguf",
              "--inkling-quant", "--qwen-quant", "--qwen-repo", "--qwen-gguf", "--model", "--model-dir"):
        ap.add_argument(f)
    ap.error = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    return ap


class Route(unittest.TestCase):
    def setUp(self):
        mantissa.MOE_SOURCE.clear()
        self.addCleanup(mantissa.MOE_SOURCE.clear)

    def parse(self, v, *argv):
        ap = parser()
        a = ap.parse_args(list(argv) or ["--add-model", "x/y:Q"])
        a.family, a.setup = None, False
        with patch.object(MA, "look", return_value=v), quiet():
            mantissa.add_model_args(a, ap)
        return a

    def test_each_family_its_own_setup(self):
        a = self.parse(verdict("qwen", repo="someone/Qwen4-35B-A3B-Heretic-GGUF", quant="IQ4_XS"))
        self.assertEqual((a.family, a.setup, a.qwen_repo, a.qwen_quant),
                         ("qwen", True, "someone/Qwen4-35B-A3B-Heretic-GGUF", "IQ4_XS"))
        self.assertEqual(a.qwen_shown, "Qwen4-35B-A3B")                               # (the setup's screen names it)
        a = self.parse({**verdict("qwen", repo="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", quant="IQ2_XS"),
                        "name": "Qwen3.8-Flash-Next-GSQ-RCO"})
        self.assertEqual((a.qwen_repo, a.qwen_shown), ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                                                       "Qwen3.8-Flash-Next-GSQ-RCO"))
        a = self.parse(verdict("qwen", path="/m/q.gguf"))
        self.assertEqual((a.family, a.qwen_gguf), ("qwen", "/m/q.gguf"))
        a = self.parse(verdict("gemma4", repo=mantissa.GEMMA4_REPO, quant="UD-Q6_K"))
        self.assertEqual((a.family, a.gemma4_quant), ("gemma4", "UD-Q6_K"))          # (unsloth's: the usual way)
        a = self.parse(verdict("gemma4", repo="someone/gemma-4-26B-A4B-it-abliterated-GGUF", quant="Q4_K_M"))
        self.assertEqual(a.gemma4_quant, "someone/gemma-4-26B-A4B-it-abliterated-GGUF:Q4_K_M")
        a = self.parse(verdict("ik2", path="/m/ink.gguf"))
        self.assertEqual((a.family, a.inkling_quant), ("ik2", "/m/ink.gguf"))
        a = self.parse(verdict("moe"))
        self.assertEqual((a.family, mantissa.MOE_SOURCE["source"]), ("moe", f"{REPO}:Q4_K_M"))

    def test_nothing_else_may_name_the_model(self):
        with self.assertRaises(ValueError) as e:
            self.parse(verdict("moe"), "--add-model", "x/y:Q", "--qwen-quant", "qwen4-35b")
        self.assertIn("--qwen-quant", str(e.exception))

    def test_what_will_not_run_stops_the_setup_saying_why(self):
        with patch.object(MA, "look", return_value=verdict(None, ok=False)), quiet(), \
                patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
            with self.assertRaises(SystemExit):
                mantissa.add_model_look("x/y:Q")
        self.assertIn("no Mantissa engine runs the architecture llama", fail.call_args[0][0])

    def test_a_repository_without_a_quant_names_its_files_when_nothing_can_be_asked(self):
        repo = {"kind": "repo", "repo": REPO, "gated": False, "need_token": False,
                "quants": [{"quant": "Q4_K_M", "size_gb": 18.6, "files": 1}, {"quant": "Q8_0", "size_gb": 32.5, "files": 1}]}
        with patch.object(MA, "look", return_value=repo), quiet(), patch.object(sys, "stdin", None), \
                patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
            with self.assertRaises(SystemExit):
                mantissa.add_model_look(REPO)
        self.assertIn("Q4_K_M, Q8_0", fail.call_args[0][0])
        self.assertIn(f"{REPO}:QUANT", fail.call_args[0][1])

    def folder(self, *names) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name).resolve()
        for n in names:
            whole(d / f"{n}.gguf", *qwen3moe())
        cut(whole(d / "half.gguf", *dense()))
        return d

    def test_a_folder_with_one_model_that_runs_is_that_model(self):
        d = self.folder("mine")
        with quiet():
            v = mantissa.add_model_look(str(d))
        self.assertEqual((v["family"], v["path"]), ("moe", str(d / "mine.gguf")))

    def test_a_folder_with_more_names_them_when_nothing_can_be_asked(self):
        d = self.folder("one", "two")
        for argv, says in ((str(d), "one, two"), (str(self.folder()), "nothing in ")):
            with quiet(), patch.object(sys, "stdin", None), \
                    patch.object(mantissa, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
                mantissa.add_model_look(argv)
            self.assertIn(says, fail.call_args[0][0])
            self.assertNotIn("half", fail.call_args[0][0])


class NotFoundInTheWindow(unittest.TestCase):
    """The window's step 5, the model not in the folder shown: the other models there are listed, one that runs can be
    used in its place - set up as --add-model would -, and the others say why not."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    def ask(self, *answers, look=lambda root: set(), engines=None, **kw):
        asked = []

        class UI:
            in_window = True

            def say(self, msg):
                return True

            def locate(self, question, intro, download, whole="", there=None):
                asked.append((intro[0], there))
                return answers[len(asked) - 1]
        with patch.object(mantissa.S, "UI", UI()), quiet():
            try:
                got = mantissa.window_not_found("The model", 29, look, None, engines, **kw)
            except mantissa.AnotherModel as e:
                got = e.verdict
        return got, asked

    def test_the_folders_own_models_are_shown_and_one_is_used(self):
        mine = whole(self.dir / "mine.gguf", *qwen3moe())
        cut(whole(self.dir / "half.gguf", *dense()))
        got, asked = self.ask(str(self.dir), {"model": str(mine)})
        self.assertEqual((got["family"], got["path"]), ("moe", str(mine)))
        self.assertIsNone(asked[0][1])
        self.assertIn("Use a model that is there", asked[1][0])
        there = asked[1][1]
        self.assertEqual([(r["name"], r["ok"]) for r in there["models"]], [("mine", True), ("half", False)])
        self.assertIn("incomplete", there["models"][1]["problems"][0])
        self.assertEqual(there["note"], MA.NOT_MEASURED)

    def test_the_file_itself_shown(self):
        whole(self.dir / "other.gguf", *qwen3moe())
        mine = whole(self.dir / "mine.gguf", *dense())
        _, asked = self.ask(str(mine), None)
        self.assertEqual([r["name"] for r in asked[1][1]["models"]], ["mine"])
        self.assertTrue(asked[1][0].startswith("mine.gguf is another model. Use it"), asked[1][0])

    def test_the_file_shown_is_looked_at_alone(self):
        """Never another model beside it: look() gets the file, not its folder."""
        mine, seen = whole(self.dir / "mine.gguf", *dense()), []
        self.ask(str(mine), None, look=lambda p: seen.append(p) or set())
        self.assertEqual(seen, [mine])

    def test_one_that_is_incomplete_is_said_at_first(self):
        half = cut(whole(self.dir / "m.gguf", *dense()))
        text = mantissa.cut_text([(half, "m", "not whole")])
        self.assertRegex(text, rf"^The file in {re.escape(str(self.dir))} is incomplete, \d+\.\d GB of \d+\.\d\.$")
        self.assertEqual(mantissa.cut_text([(whole(self.dir / "n.gguf", *dense()), "n", "another")]), "")
        _, asked = self.ask(str(self.dir / "none"), None, cut=text)
        self.assertEqual(asked[0][0], f"{text} Download it again, or choose another folder.")
        self.assertIn("It is not in ", asked[1][0])

    def test_the_model_being_set_up_wins(self):
        whole(self.dir / "mine.gguf", *qwen3moe())
        got, asked = self.ask(str(self.dir), look=lambda root: {"qwen4-35b"})
        self.assertEqual((got, len(asked)), ({"qwen4-35b"}, 1))

    def test_without_its_engine_it_can_not_be_used(self):
        whole(self.dir / "mine.gguf", *qwen3moe())
        _, asked = self.ask(str(self.dir), None, engines=["qwen", "llama"])
        r = asked[1][1]["models"][0]
        self.assertEqual((r["ok"], r["problems"]), (False, ["the MoE engine doesn't run on this PC's GPU"]))
        self.assertNotIn("Use a model", asked[1][0])
        self.assertEqual(asked[1][1]["note"], "")

    def test_an_empty_folder_shows_none(self):
        got, asked = self.ask(str(self.dir), None)
        self.assertEqual((got, asked[1][1]), (set(), None))
        self.assertIn("It is not in", asked[1][0])

    def test_a_model_gone_meanwhile_is_said_and_asked_again(self):
        whole(self.dir / "mine.gguf", *qwen3moe())
        got, asked = self.ask(str(self.dir), {"model": str(self.dir / "gone.gguf")}, None)
        self.assertEqual((got, len(asked)), (set(), 3))
        self.assertIn("gone.gguf won't run here", asked[2][0])

    def test_the_setup_goes_on_with_it(self):
        """Its family's own setup, with the options of the model before it cleared."""
        mine = whole(self.dir / "mine.gguf", *qwen3moe())
        mantissa.MOE_SOURCE.clear()
        self.addCleanup(mantissa.MOE_SOURCE.clear)
        a = types.SimpleNamespace(qwen_quant="qwen4-35b", qwen_repo=None, qwen_gguf=None, gemma4_quant=None,
                                  inkling_quant=None, model_dir=None, search_roots=["x"], context=65536, family="qwen",
                                  drafting=None, setup=True)
        ran = []

        def set_up_family(a, prev, family, pc, choosing, of):
            ran.append((family, a.qwen_quant, a.context, a.search_roots))
            if len(ran) == 1:
                raise mantissa.AnotherModel(MA.look_file(mine))
            return "written"
        with patch.object(mantissa, "set_up_family", set_up_family), quiet():
            self.assertEqual(mantissa.set_up(a, {}), "written")
        self.assertEqual(ran, [("qwen", "qwen4-35b", 65536, ["x"]), ("moe", None, None, None)])
        self.assertEqual(a.context_most, 65536)
        self.assertEqual(mantissa.MOE_SOURCE["path"], str(mine))

    def test_the_context_is_not_asked_again(self):
        """Its own recommended one, or the one it had, and never more than what was chosen for the model before."""
        ask = lambda most, prev=None, contexts=(8192, 16384, 32768), rec=16384: mantissa.choose_context(   # noqa: E731
            types.SimpleNamespace(context=None, context_most=most, yes=False), prev, list(contexts), rec)
        with patch.object(mantissa, "choose", side_effect=AssertionError("asked")):
            self.assertEqual([ask(65536), ask(8192), ask(65536, prev=32768), ask(16384, prev=32768), ask(4096)],
                             [16384, 8192, 32768, 16384, 8192])
        with patch.object(mantissa, "choose", return_value=2) as choose:
            self.assertEqual(ask(None), 32768)                                    # (nothing chosen before: asked)
            choose.assert_called_once()

    def test_only_the_file_chosen_is_taken_for_it(self):
        """Another quant, or a fine-tune, in the folder shown is not the one being set up."""
        chosen, other = self.dir / "a" / "gemma-Q4.gguf", self.dir / "b" / "gemma-Q8.gguf"
        for p, size in ((chosen, 30_000_000), (other, 90_000_000)):
            p.parent.mkdir()
            with open(p, "wb") as f:
                f.truncate(size)
        with patch.object(mantissa, "gemma4_whole", lambda p: True), patch.object(mantissa, "inkling_whole", lambda p: True):
            self.assertEqual(mantissa.gemma4_in(self.dir, "gemma-Q4.gguf", 0.03), chosen)
            self.assertEqual(mantissa.gemma4_in(self.dir, "renamed.gguf", 0.09), other)
            self.assertIsNone(mantissa.gemma4_in(self.dir, "gemma-Q6.gguf", 0.06))
            self.assertIsNone(mantissa.inkling_in(self.dir, "inkling.gguf", 0.06))


class OnTheWindowCard(unittest.TestCase):
    """The setup window's choices card: another model typed there (tools/setup_web.py reads its header) comes back as
    model "add" with its verdict, routed as --add-model would route it; the card offers it only to the engines here."""

    def card(self, answer, gpu=None, gemma4=True):
        seen = {}

        class UI:
            in_window = True

            def choices(self, spec):
                seen["spec"] = spec
                return answer

            def plan(self, steps):
                pass

        mantissa.MOE_SOURCE.clear()
        self.addCleanup(mantissa.MOE_SOURCE.clear)
        a = types.SimpleNamespace(model=None, qwen_quant=None, family=None, yes=False, context=None, models_dir=None,
                                  model_dir=None, no_search=True, download_model=False, drafting=None, setup=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa.S, "UI", UI()), quiet(), \
                patch.object(mantissa, "window_others", return_value={}), \
                patch.object(mantissa, "IK2_EXE", Path(tmp) / "none.exe"), \
                patch.object(mantissa, "GEMMA4_EXE", Path(__file__) if gemma4 else Path(tmp) / "none.exe"), \
                patch.object(mantissa, "mem_gb", return_value=(32.0, 20.0)), \
                patch.object(MA, "look", side_effect=AssertionError("read again")):
            got = mantissa.window_choices(a, {}, {"gpus": [gpu or dict(GPU, arch="120")]}, lambda fam: {})
        return got, a, seen["spec"]

    def test_a_moe_model_chosen_on_the_card(self):
        v = verdict("moe")
        got, a, spec = self.card({"model": "add", "quant": v["source"], "context": 16384, "folder": "D:/models",
                                  "measure": False, "tune": False, "verdict": v})
        self.assertEqual((got, a.family, a.context, a.models_dir, a.download_model), ("moe", "moe", 16384, "D:/models",
                                                                                     True))
        self.assertEqual(mantissa.MOE_SOURCE["source"], v["source"])
        self.assertEqual([c["value"] for c in spec["add_contexts"]], mantissa.MOE_CONTEXTS)
        self.assertEqual((spec["add_context"], spec["add_families"]), (32768, ["qwen", "gemma4", "moe", "llama"]))

    def test_the_card_offers_only_the_engines_here(self):
        _, _, spec = self.card({"model": "qwen", "quant": "qwen4-35b", "context": 65536, "folder": "D:/m",
                                "measure": True}, gemma4=False)
        self.assertEqual(spec["add_families"], ["qwen", "llama"])

    def test_a_qwen4_finetune_goes_through_qwen4s_own_setup(self):
        v = verdict("qwen", repo="someone/Qwen4-35B-A3B-Heretic-GGUF", quant="IQ4_XS")
        got, a, _ = self.card({"model": "add", "quant": v["source"], "context": 65536, "folder": "D:/m",
                               "measure": False, "tune": True, "verdict": v})
        self.assertEqual((got, a.qwen_repo, a.qwen_quant, a.tune_pc), ("qwen", "someone/Qwen4-35B-A3B-Heretic-GGUF",
                                                                       "IQ4_XS", True))


class SetUpMoE(unittest.TestCase):
    """The whole setup of a Qwen3 MoE model: where it goes, the tokenizer beside it, what the config says."""

    def setUp(self):
        mantissa.MOE_SOURCE.clear()
        self.addCleanup(mantissa.MOE_SOURCE.clear)
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "build").mkdir()
        self.exe = self.d / "build" / "mantissa-gemma4"
        self.exe.write_bytes(b"x")
        meta, t = qwen3moe()
        meta["general.sampling.temp"] = 0.6
        self.body = header(meta, t)

    repo_files = ()
    drafter = None                                     # (llama_drafter's answer: the one in the repository)

    def run_setup(self, v, **kw):
        got = {"offers": [], "tok": [], "more": []}
        body = self.body

        def offer(a, what, folder, files, m, extra_gb=0, addon=False):
            got["more"].append(extra_gb)
            got["offers"].append((folder, [f.name for f in files], m["repo"], m["revision"]))
            for f in files:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(body)
            return True

        def extract(gguf, out, template=None):
            got["tok"].append((gguf, out))
            (Path(out) / "tokenizer").mkdir(parents=True, exist_ok=True)
            (Path(out) / "tokenizer" / "vocab.json").write_text("{}")

        st = types.ModuleType("strata_tokenizer")
        st.extract = extract
        hf = types.ModuleType("hf_quant")
        hf.manifest = lambda repo, quant, revision="main", opener=None, look=True: {
            "repo": repo, "revision": "beef", "folder": "",
            "files": {f"Qwen3-30B-A3B-Instruct-2507-{quant}.gguf": [len(body), "cd" * 32]}}
        hf.commit = lambda repo: "beef"
        hf.tree = lambda repo, sha: [{"path": n, "size": len(body), "sha256": "ab" * 32} for n in self.repo_files]
        hf.projector = hf_quant.projector
        hf.projector_beside = lambda gguf: next(gguf.parent.glob("mmproj*"), None)
        a = types.SimpleNamespace(**{**dict(yes=True, context=None, models_dir=str(self.d / "models"), port=None,
                                            host=None, api_key=None, env=[], family="moe", setup=True), **kw})
        mantissa.MOE_SOURCE.update(v)
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "BUILD", self.d / "build"), \
                patch.object(mantissa, "GEMMA4_EXE", self.exe), \
                patch.object(mantissa, "check_pc", return_value={"gpus": [GPU]}), \
                patch.object(mantissa, "offer_download", offer), \
                patch.object(mantissa, "file_incomplete", lambda m, s: None if s.is_file() else "missing"), \
                patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.sh"), \
                patch.object(mantissa, "engine_step"), patch.object(mantissa, "configs", return_value=[]), \
                patch.dict(sys.modules, {"strata_tokenizer": st, "hf_quant": hf}), \
                patch.multiple(llama_drafter, hf_quant=hf, in_repo=lambda *_: self.drafter, known=lambda *_: None), \
                patch.object(mantissa, "step"), quiet():
            cfg = mantissa.set_up(a, {})
        return Path(cfg), json.loads(Path(cfg).read_text()), got

    def test_from_a_repository(self):
        path, cfg, got = self.run_setup(verdict("moe"))
        sub = self.d / "models" / "someone--Qwen3-30B-A3B-Instruct-2507-GGUF"
        gguf = sub / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
        self.assertEqual(got["offers"], [(sub, [gguf.name], REPO, "beef")])
        self.assertEqual(path.name, "mantissa-qwen3-30b-a3b-instruct-2507-q4_k_m.json")
        self.assertEqual(cfg["exe"], str(self.exe))
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "32768"])
        self.assertEqual(cfg["tokenizer"], str(sub / "tokenizer"))
        self.assertEqual(cfg["model_name"], "qwen3-30b-a3b-instruct-2507")              # (its quants: one model)
        self.assertEqual(cfg["sampling"], {"temperature": 0.6})                    # (the file's own)
        inst = cfg["installer"]
        self.assertEqual((inst["family"], inst["quant"], inst["architecture"], inst["untested"]),
                         ("moe", f"{REPO}:Q4_K_M", "qwen3moe", False))
        # what the rest of Mantissa reads of it
        self.assertEqual(Q.family_of(cfg), "moe")
        self.assertEqual(Q.config_label(cfg), "Qwen3-30B-A3B-Instruct-2507 · someone Q4_K_M")
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 0.6}, "auto"))
        d = M.describe(path, None)
        self.assertEqual((d["family"], d["quant"], d["ok"], d["shown"]),
                         ("moe", "someone Q4_K_M", True, "Qwen3-30B-A3B-Instruct-2507"))
        self.assertIn("cache_gb", d["settings"])                                   # (Gemma 4's engine's settings)
        new = M.apply(M.read(path), {"cache_gb": 4, "prefill_chunk": 256})
        self.assertEqual(new["args"][-4:], ["--cache-gb", "4", "--chunk", "256"])
        # a setup again: nothing downloaded again, the engine settings kept
        path.write_text(json.dumps(new))
        mantissa.MOE_SOURCE.clear()
        _, cfg2, got2 = self.run_setup(verdict("moe"))
        self.assertEqual(got2["offers"], [])
        self.assertEqual(cfg2["args"][-4:], ["--cache-gb", "4", "--chunk", "256"])

    def test_an_untested_architecture_runs_with_arch_untested(self):
        _, cfg, _ = self.run_setup(verdict("moe", untested=True, arch="deepseek4"))
        self.assertIn("--arch-untested", cfg["args"])
        self.assertTrue(cfg["installer"]["untested"])

    def test_a_gguf_on_this_pc_is_used_where_it_is(self):
        f = self.d / "mine" / "Qwen3-Coder-30B-A3B-Q4_K_M.gguf"
        f.parent.mkdir()
        f.write_bytes(self.body)
        v = verdict("moe", path=str(f))
        v["file_name"] = "Qwen3-Coder-30B-A3B-Q4_K_M"
        with patch.object(mantissa.MI, "whole_gguf", return_value=None):         # (a header only: whole here)
            _, cfg, got = self.run_setup(v)
        self.assertEqual((got["offers"], cfg["args"][:2]), ([], ["--model", str(f)]))
        tok = self.d / "models" / "local--qwen3-coder-30b-a3b-q4_k_m"
        self.assertEqual(cfg["tokenizer"], str(tok / "tokenizer"))
        self.assertEqual(Q.config_label(cfg), "Qwen3-Coder-30B-A3B-Q4_K_M · Q4_K_M")

    def test_contexts_stop_at_what_it_was_trained_for(self):
        v = verdict("moe")
        v["context_trained"] = 16384
        _, cfg, _ = self.run_setup(v)
        self.assertEqual(cfg["args"][2:4], ["--max-context", "16384"])

    def mtp(self, f: Path, **changes) -> Path:
        """The MTP layer of the test's model (three layers, 1,024 wide), a GGUF of its own."""
        meta, _ = qwen3moe()
        meta.update({"qwen3moe.block_count": 4, "qwen3moe.nextn_predict_layers": 1, **changes})
        n = meta["qwen3moe.block_count"] - 1
        return whole(f, meta, [("token_embd.weight", [1024, 1000], "Q8_0"), (f"blk.{n}.nextn.eh_proj.weight", [2048, 1024], "Q8_0"),
                               (f"blk.{n}.attn_q.weight", [1024, 1024], "Q8_0")])

    def test_the_mtp_layer_beside_a_model_without_one_drafts(self):
        v = verdict("moe")
        path, cfg, _ = self.run_setup(v)
        self.assertNotIn("--mtp-nextn", cfg["args"])
        now = M.describe(path, None)
        self.assertEqual((now["choices"]["draft"], now["mtp"]), ([], None))         # (no layer known for it)
        d = Path(cfg["args"][1]).parent
        self.mtp(d / "mtp-other.gguf", **{"qwen3moe.embedding_length": 512})       # (another model's)
        self.mtp(d / "mtp-longer.gguf", **{"qwen3moe.block_count": 9})
        f = self.mtp(d / "mtp-Qwen3-30B-A3B-Q8_0.gguf")
        cut(self.mtp(d / "a-mtp-Qwen3-30B-A3B-Q8_0.gguf"))                         # (a download that stopped)
        self.assertEqual(M.describe(path, None)["mtp"], {"gb": f.stat().st_size / 1e9, "here": True})
        path, cfg, got = self.run_setup(v)
        self.assertEqual((cfg["args"][-2:], got["offers"]), (["--mtp-nextn", str(f)], []))
        now = M.describe(path, None)
        self.assertEqual((now["choices"]["draft"], now["settings"]["draft"], now["mtp"], now["parts"]["mtp"]),
                         (["mtp", "none"], "mtp", None, f.stat().st_size))
        # switched off on the Models page: a setup again keeps it off, and it can be switched on again
        path.write_text(json.dumps(M.apply(cfg, {"draft": "none"})))
        path, cfg, _ = self.run_setup(v)
        self.assertEqual((cfg["args"][-2:], cfg["mtp_nextn_off"]), (["--mtp-nextn", "0"], str(f)))
        self.assertEqual(M.apply(cfg, {"draft": "mtp"})["args"][-2:], ["--mtp-nextn", str(f)])
        _, cfg, _ = self.run_setup(v, drafting="on")
        self.assertEqual((cfg["args"][-2:], "mtp_nextn_off" in cfg), (["--mtp-nextn", str(f)], False))

    FORM = {"about": "", "repo": "x/mtp", "revision": "cafe", "folder": "", "model": "Qwen3", "files": {"mtp-q.gguf": 9},
            "sha256": {"mtp-q.gguf": "ab" * 32}, "download_gb": 2.0}

    def test_a_checked_mtp_layer_comes_with_a_model_added_now(self):
        with patch.object(moe_mtp, "published", return_value=self.FORM), patch.object(moe_mtp, "gone", return_value=False):
            _, cfg, got = self.run_setup({**verdict("moe"), "drafter_gb": 2.0})
        f = Path(cfg["args"][1]).parent / "mtp-q.gguf"
        self.assertEqual((got["offers"][1:], got["more"]), ([(f.parent, [f.name], "x/mtp", "cafe")], [2.0, 0]))
        self.assertEqual(cfg["args"][-2:], ["--mtp-nextn", str(f)])

    def test_a_model_set_up_without_it_gets_it_when_asked(self):
        with patch.object(moe_mtp, "published", return_value=self.FORM), patch.object(moe_mtp, "gone", return_value=False):
            path, cfg, got = self.run_setup({**verdict("moe"), "drafter_gb": 2.0}, drafting="off")
            self.assertEqual((len(got["offers"]), got["more"], "--mtp-nextn" in cfg["args"]), (1, [0], False))
            _, cfg, got = self.run_setup(verdict("moe"))                            # (set up again: nothing more)
            self.assertEqual((got["offers"], "--mtp-nextn" in cfg["args"]), ([], False))
            self.assertEqual(M.describe(path, None)["mtp"], {"gb": 2.0, "here": False})
            _, cfg, got = self.run_setup(verdict("moe"), drafting="on")
        f = Path(cfg["args"][1]).parent / "mtp-q.gguf"
        self.assertEqual((got["offers"], cfg["args"][-2:]), ([(f.parent, [f.name], "x/mtp", "cafe")], ["--mtp-nextn", str(f)]))

    def test_a_layer_taken_off_hugging_face_does_not_stop_the_model(self):
        with patch.object(moe_mtp, "published", return_value=self.FORM), patch.object(moe_mtp, "gone", return_value=True):
            _, cfg, got = self.run_setup({**verdict("moe"), "drafter_gb": 2.0})
        self.assertEqual((len(got["offers"]), "--mtp-nextn" in cfg["args"]), (1, False))

    def on_llama(self, v, **kw):
        import llamacpp
        with patch.object(llamacpp, "HOME", self.d / "build-llama"), \
                patch.object(llamacpp, "installed", return_value={"tag": "b1", "version": "1.0.0"}), \
                patch.object(mantissa, "tools_step"):
            return self.run_setup(v, family="llama", **kw)

    def test_its_image_encoder_on_llama_cpp(self):
        self.repo_files = ("Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf")
        v = verdict("llama", arch="llama")
        path, cfg, got = self.on_llama(v)
        mm = self.d / "models" / "someone--Qwen3-30B-A3B-Instruct-2507-GGUF" / "vision" / "mmproj-F16.gguf"
        self.assertEqual((cfg["vision"], got["offers"][-1]), ({"mmproj": str(mm)}, (mm.parent, [mm.name], REPO, "beef")))
        # the Models page's Images switch, and a setup again keeps it off
        self.assertEqual((M.describe(path, None)["choices"]["images"], M.settings_of(cfg)["images"]), (True, True))
        off = M.apply(cfg, {"images": False})
        self.assertEqual((off.get("vision"), off["vision_off"], M.settings_of(off)["images"]), (None, cfg["vision"], False))
        self.assertEqual(M.apply(off, {"images": True})["vision"], cfg["vision"])
        path.write_text(json.dumps(off))
        _, cfg, got = self.on_llama(v)
        self.assertEqual((cfg.get("vision"), cfg["vision_off"], got["offers"]), (None, {"mmproj": str(mm)}, []))
        path.unlink()
        self.assertNotIn("vision", self.on_llama(v, no_vision=True)[1])

    def test_an_encoder_beside_a_file_on_this_pc(self):
        for n in ("m-Q4_K_M.gguf", "mmproj-m-f16.gguf"):
            (self.d / n).write_bytes(self.body)
        with patch.object(mantissa.MI, "whole_gguf", return_value=None):
            _, cfg, got = self.on_llama(verdict("llama", arch="llama", path=str(self.d / "m-Q4_K_M.gguf")))
        self.assertEqual((cfg["vision"], got["offers"]), ({"mmproj": str(self.d / "mmproj-m-f16.gguf")}, []))

    def test_its_drafter_on_llama_cpp(self):
        """Downloaded beside the model and on, unless --drafting off; a setup again keeps it, and Drafting as it was set."""
        self.drafter = {"repo": "z/x-DFlash", "revision": "cafe", "path": "gguf/x-DFlash-Q4_K_M.gguf", "size": 9, "sha256": "ab" * 32}
        v = verdict("llama", arch="llama")
        path, cfg, got = self.on_llama(v)
        f = self.d / "models" / "someone--Qwen3-30B-A3B-Instruct-2507-GGUF" / "drafter" / "x-DFlash-Q4_K_M.gguf"
        self.assertEqual((cfg["drafter"], got["offers"][-1]), (str(f), (f.parent, [f.name], "z/x-DFlash", "cafe")))
        self.assertNotIn("--spec-type", cfg["args"])
        path.write_text(json.dumps({**cfg, "args": [*cfg["args"], "--spec-type", "none"]}))
        self.drafter = None                                # (Hugging Face has it no more)
        _, again, got = self.on_llama(v)
        self.assertEqual((again["drafter"], again["args"][-2:], got["offers"]), (str(f), ["--spec-type", "none"], []))
        self.assertNotIn("--spec-type", self.on_llama(v, drafting="on")[1]["args"])
        path.unlink()
        _, off, got = self.on_llama(v, drafting="off")
        self.assertEqual((off.get("drafter"), off["args"][-2:], got["offers"]), (None, ["--spec-type", "none"], []))

    def test_a_model_that_drafts_by_itself_downloads_no_drafter(self):
        self.drafter = {"repo": "z/x", "revision": "cafe", "path": "x.gguf", "size": 9, "sha256": "ab" * 32}
        with patch.object(mantissa.EC, "drafts_with", return_value="mtp"):
            _, cfg, got = self.on_llama(verdict("llama", arch="llama"))
        self.assertEqual((cfg.get("drafter"), len(got["offers"])), (None, 1))

    def test_a_drafter_beside_a_file_on_this_pc(self):
        for n in ("m-Q4_K_M.gguf", "m-dflash.gguf"):
            (self.d / n).write_bytes(self.body)
        with patch.object(mantissa.MI, "whole_gguf", return_value=None), \
                patch.object(llama_drafter, "in_folder", lambda top, md, size: top / "m-dflash.gguf"):
            _, cfg, got = self.on_llama(verdict("llama", arch="llama", path=str(self.d / "m-Q4_K_M.gguf")))
        self.assertEqual((cfg["drafter"], got["offers"]), (str(self.d / "m-dflash.gguf"), []))

    def test_a_dense_model_on_llama_cpp(self):
        import llamacpp
        home = self.d / "build-llama"
        with patch.object(llamacpp, "HOME", home), \
                patch.object(llamacpp, "installed", side_effect=[None, {"tag": "b1", "version": "1.0.0"}]), \
                patch.object(llamacpp, "install", return_value={"tag": "b1", "version": "1.0.0"}) as install, \
                patch.object(mantissa, "tools_step"):
            path, cfg, got = self.run_setup(verdict("llama", arch="llama"), family="llama")
        install.assert_called_once()
        gguf = self.d / "models" / "someone--Qwen3-30B-A3B-Instruct-2507-GGUF" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
        self.assertEqual((cfg["exe"], cfg["args"], got["tok"]),
                         (str(llamacpp.exe(home)), ["--model", str(gguf), "--max-context", "16384"], []))
        self.assertEqual((cfg["installer"]["family"], cfg["sampling"]), ("llama", {"temperature": 0.6}))
        self.assertEqual(Q.family_of(cfg), "llama")
        d = M.describe(path, None)
        self.assertEqual((d["family"], d["quant"]), ("llama", "someone Q4_K_M"))
        self.assertNotIn("cache_gb", d["settings"])

    def test_a_setup_again_keeps_llama_cpps_settings(self):
        v = verdict("llama", arch="llama")
        path, cfg, _ = self.on_llama(v)
        mine = ["--threads", "6", "--ubatch-size", "1024", "--flash-attn", "on"]       # (tuned, and written by hand)
        path.write_text(json.dumps({**cfg, "args": cfg["args"] + mine, "env": {"A": "1"},
                                    "installer": {**cfg["installer"], "tuned": {"tok_s": 30}}}))
        _, new, _ = self.on_llama(v, context=32768)
        self.assertEqual(new["args"], [*cfg["args"][:2], "--max-context", "32768", *mine])
        self.assertEqual((new["env"], new["installer"]["tuned"]), ({"A": "1"}, {"tok_s": 30}))

    def test_a_setup_again_keeps_the_engine_picked(self):
        path, cfg, _ = self.run_setup(verdict("moe"))
        self.assertNotIn("llama", cfg)
        mine = {"on": True, "args": ["--max-context", "8192", "--threads", "6"]}
        path.write_text(json.dumps({**cfg, "llama": mine}))
        with patch("engine_choice.why_not", return_value=None):
            self.assertEqual(self.run_setup(verdict("moe"))[1]["llama"], mine)
        with patch("engine_choice.why_not", return_value="It can't read Gyro files."):   # (another file now)
            self.assertEqual(self.run_setup(verdict("moe"))[1]["llama"], {**mine, "on": False})


if __name__ == "__main__":
    unittest.main()
