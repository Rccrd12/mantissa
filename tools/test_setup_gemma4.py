"""tools/test_setup_gemma4.py - Gemma 4 26B-A4B in the setup (where its engine is there: build/mantissa-gemma4): --model
names it, the model asked with the others (or set up alone where nothing else runs), the card it runs on, its contexts,
the model found or downloaded, its tokenizer written with Google's template, and its config - mantissa-gemma4 with
--model and --max-context, Google's sampling, the Models page's engine settings kept by a setup again.  No GPU, no
network.

    python -m unittest tools.test_setup_gemma4 -v
"""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa  # noqa: E402

GPU = lambda arch, gb, i=0: {"index": i, "name": f"RTX {arch}", "vram_gb": gb, "arch": str(arch)}  # noqa: E731


def args(**kw):
    base = dict(model=None, qwen_quant=None, family=None, yes=False, context=None, models_dir=None, model_dir=None,
                no_search=True, download_model=False, port=None, host=None, api_key=None, env=[])
    return types.SimpleNamespace(**{**base, **kw})


class Choice(unittest.TestCase):
    def test_model_option(self):
        for name in ("Gemma-4-26B-A4B", "gemma4", "gemma-4"):
            a = args(model=name)
            self.assertIsNone(mantissa.model_option(a))
            self.assertEqual(a.family, "gemma4")
        self.assertIn("give one of them", mantissa.model_option(args(model="gemma4", qwen_quant="qwen4-35b")))

    def test_a_file_by_its_id(self):
        if True:
            self.assertEqual(mantissa.gemma4_id("UD-IQ4_XS"), "gemma-4-26b-a4b-iq4_xs")
            self.assertEqual(mantissa.gemma4_id("UD-Q4_K_XL"), "gemma-4-26b-a4b")
            a = args(model="gemma-4-26b-a4b-iq4_xs", gemma4_quant=None)
            self.assertIsNone(mantissa.model_option(a))
            self.assertEqual((a.family, a.gemma4_quant), ("gemma4", "UD-IQ4_XS"))
            self.assertIn("give one of them", mantissa.model_option(args(model="gemma-4-26b-a4b-iq4_xs",
                                                                         gemma4_quant="UD-Q4_K_XL")))
        self.assertIsNone(mantissa.gemma4_quant_of("gemma-4-26b-a4b"))

    def test_the_card(self):
        self.assertIsNone(mantissa.gemma4_gpu({"gpus": [GPU(61, 8.0)]}))          # (a GTX 10: no)
        self.assertEqual(mantissa.gemma4_gpu({"gpus": [GPU(75, 8.0), GPU(89, 24.0, 1)]})["index"], 1)

    def test_asked_with_the_others(self):
        seen = {}

        def choose(question, intro, options, default, yes, outro=()):
            seen.update(question=question, options=options, default=default)
            return len(options) - 1

        with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa, "choose", choose), \
                patch.object(mantissa, "GEMMA4_EXE", Path(__file__)), patch.object(mantissa, "IK2_EXE", Path(__file__)):
            self.assertEqual(mantissa.choose_family(args(), {}, {"gpus": [GPU(120, 8.0)]}), "gemma4")
            self.assertEqual(seen["question"], "Which model?")
            self.assertEqual([o[0].split("  ")[0] for o in seen["options"]],
                             ["Qwen4-35B-A3B", "Inkling 2 Mini", "Gemma 4 26B-A4B"])
            self.assertEqual([o[1] for o in seen["options"]], ["recommended", None, None])
            self.assertEqual(seen["default"], 0)
            # a setup again of Gemma 4: Gemma 4 first
            mantissa.choose_family(args(), {"exe": "x/mantissa-gemma4.exe"}, {"gpus": [GPU(120, 8.0)]})
            self.assertEqual(seen["default"], 2)
            # an RTX 20: Qwen4 and Gemma 4 (Inkling's engine needs an RTX 30)
            mantissa.choose_family(args(), {}, {"gpus": [GPU(75, 8.0)]})
            self.assertEqual([o[0].split("  ")[0] for o in seen["options"]], ["Qwen4-35B-A3B", "Gemma 4 26B-A4B"])
            # without Inkling's engine: Qwen4 and Gemma 4
            with patch.object(mantissa, "IK2_EXE", Path(tmp) / "none.exe"):
                mantissa.choose_family(args(), {}, {"gpus": [GPU(120, 8.0)]})
            self.assertEqual(len(seen["options"]), 2)
        # not asked: an RTX 20 too small for Qwen4, where Inkling does not run, gets Gemma 4
        with patch.object(mantissa, "choose", side_effect=AssertionError("asked")), patch.object(mantissa, "ok"), \
                patch.object(mantissa, "GEMMA4_EXE", Path(__file__)), patch.object(mantissa, "IK2_EXE", Path(__file__)):
            self.assertEqual(mantissa.choose_family(args(), {}, {"gpus": [GPU(75, 4.0)]}), "gemma4")

    def test_on_the_window_card(self):
        seen = {}

        class UI:
            in_window = True

            def choices(self, spec):
                seen["spec"] = spec
                return {"model": "gemma4", "quant": "UD-IQ4_XS", "context": 65536, "folder": "D:/models",
                        "measure": False}

            def plan(self, steps):
                pass

        def card(gpu, prev=None, ik2=True, others=None):
            with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa.S, "UI", UI()), \
                    patch.object(mantissa, "window_others", return_value=others or {}), \
                    patch.object(mantissa, "IK2_EXE", Path(__file__) if ik2 else Path(tmp) / "none.exe"), \
                    patch.object(mantissa, "GEMMA4_EXE", Path(__file__)), patch.object(mantissa, "ok"), \
                    patch.object(mantissa, "mem_gb", return_value=(32.0, 20.0)):
                a = args(drafting=None)
                got = mantissa.window_choices(a, prev or {}, {"gpus": [gpu]},
                                              lambda fam: (prev or {}) if fam == "gemma4" else {})
            return got, a, seen["spec"]

        got, a, spec = card(GPU(120, 8.0))
        self.assertEqual([m["id"] for m in spec["models"]], ["qwen", "ik2", "gemma4"])
        g = spec["models"][2]
        self.assertEqual((g["label"], g["note"], g["measure"]), ("Gemma 4 26B-A4B", None, False))
        self.assertEqual([q["label"] for q in g["quants"]], ["UD-IQ2_M", "UD-Q2_K_XL", "UD-IQ3_XXS",
                                                         "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "MXFP4_MOE",
                                                         "UD-Q4_K_M", "UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K"])
        self.assertEqual((g["quants"][g["quant"]]["id"], g["quants"][g["quant"]]["note"]), ("UD-Q4_K_XL", "recommended"))
        self.assertEqual([c["label"] for c in g["contexts"]], ["8K", "16K", "32K", "64K", "128K", "256K"])
        self.assertEqual(g["contexts"][g["context"]]["value"], 32768)
        self.assertEqual(len(g["quants"][0]["memory"]), len(g["contexts"]))
        self.assertEqual((got, a.context, a.models_dir, a.download_model, a.qwen_quant, a.gemma4_quant),
                         ("gemma4", 65536, "D:/models", True, None, "UD-IQ4_XS"))
        self.assertEqual(spec["model"], 0)
        self.assertEqual(card(GPU(120, 8.0), {"exe": "x/mantissa-gemma4.exe"})[2]["model"], 2)   # (set up before)
        # the repo's other files after the listed ones, not tried; one set up before is the card's pick
        g = card(GPU(120, 8.0), {"exe": "x/mantissa-gemma4.exe", "installer": {"family": "gemma4", "quant": "Q8_0"}},
                 others={"UD-Q6_K_XL": 23.3, "Q8_0": 26.86})[2]["models"][2]
        self.assertEqual([q["id"] for q in g["quants"]][11:], ["UD-Q6_K_XL", "Q8_0"])
        self.assertEqual((g["quants"][11]["note"], g["quants"][11]["need_gb"], g["quant"]), ("not tried", 24.3, 12))
        # an RTX 20 with 4 GB: Gemma 4 alone, recommended
        _, _, spec = card(GPU(75, 4.0))
        self.assertEqual([(m["id"], m["note"]) for m in spec["models"]], [("gemma4", "recommended")])
        _, _, spec = card(GPU(120, 8.0), ik2=False)
        self.assertEqual([m["id"] for m in spec["models"]], ["qwen", "gemma4"])


class SetUp(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "build").mkdir()
        self.exe = self.d / "build" / "mantissa-gemma4.exe"
        self.exe.write_bytes(b"x")

    def run_setup(self, gpus, a=None, have_model=True, old=None):
        seen = {}

        def choose(question, intro, options, default, yes, outro=()):
            seen.setdefault("questions", []).append(question)
            if question == "Context?":
                seen["contexts"] = [o[0] for o in options]
                seen["memory"] = [o[2] for o in options]
            return default

        def extract(gguf, out, template):
            seen["template"] = template
            (Path(out) / "tokenizer").mkdir(parents=True)
            (Path(out) / "tokenizer" / "vocab.json").write_text("{}")

        models = self.d / "models"
        gguf = models / mantissa.GEMMA4_DIR / mantissa.GEMMA4_FILE
        if have_model:
            gguf.parent.mkdir(parents=True, exist_ok=True)
            gguf.write_bytes(b"g")
        if old is not None:
            (self.d / "mantissa-gemma-4-26b-a4b.json").write_text(json.dumps(old))
        st = types.ModuleType("strata_tokenizer")
        st.extract = extract
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "BUILD", self.d / "build"), \
                patch.object(mantissa, "GEMMA4_EXE", self.exe), patch.object(mantissa, "choose", choose), \
                patch.object(mantissa, "check_pc", return_value={"gpus": gpus}), \
                patch.object(mantissa, "gemma4_whole", lambda p: p.is_file()), \
                patch.object(mantissa, "gemma4_hf_form", return_value=None), \
                patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.bat"), \
                patch.object(mantissa, "gemma4_mtp_step", return_value=None), \
                    patch.object(mantissa, "engine_step"), \
                patch.object(mantissa, "configs", return_value=[]), \
                patch.dict(sys.modules, {"strata_tokenizer": st}), \
                patch.object(mantissa, "step"), patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
            cfg = mantissa.set_up(a or args(models_dir=str(models), model="gemma-4-26b-a4b", family="gemma4"), {})
        return cfg, seen

    def test_a_setup(self):
        cfg_path, seen = self.run_setup([GPU(86, 12.0, 1)])
        self.assertEqual(seen["questions"], ["Which file?", "Context?"])   # (--model named the model, not its file)
        self.assertEqual(seen["contexts"], ["8K tokens", "16K tokens", "32K tokens", "64K tokens", "128K tokens",
                                            "256K tokens"])
        self.assertEqual(seen["memory"][2], "0.9 GB of VRAM for its memory, taken from the experts' cache")   # (32K)
        self.assertEqual(cfg_path.name, "mantissa-gemma-4-26b-a4b.json")
        cfg = json.loads(cfg_path.read_text())
        gguf = self.d / "models" / mantissa.GEMMA4_DIR / mantissa.GEMMA4_FILE
        self.assertEqual(cfg["exe"], str(self.exe))
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "32768"])
        self.assertEqual(cfg["tokenizer"], str(gguf.parent / "gemma4" / "tokenizer"))
        self.assertEqual(Path(seen["template"]), self.d / "tools" / "gemma4" / "chat_template.jinja")   # (ROOT)
        self.assertEqual((cfg["model_name"], cfg["gpu"], cfg["installer"]["family"], cfg["installer"]["quant"]),
                         ("gemma-4-26b-a4b", [1], "gemma4", "UD-Q4_K_XL"))
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]),
                         ({"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "high"))
        self.assertEqual(mantissa.config_family(cfg), "gemma4")

    def test_again_keeps_the_engine_settings(self):
        old = {"exe": str(self.exe), "args": ["--model", "x.gguf", "--max-context", "65536", "--cache-gb", "6",
                                              "--cpu-threads", "0"], "api_key": "k", "env": {"A": "1"}}
        cfg_path, _ = self.run_setup([GPU(86, 12.0)], old=old,
                                     a=args(models_dir=str(self.d / "models"), family="gemma4", context=65536))
        cfg = json.loads(cfg_path.read_text())
        self.assertEqual(cfg["args"][2:], ["--max-context", "65536", "--cache-gb", "6", "--cpu-threads", "0"])
        self.assertEqual((cfg["api_key"], cfg["env"]), ("k", {"A": "1"}))

    def test_the_file_asked_where_there_are_more(self):
        two = mantissa.GEMMA4_QUANTS
        (self.d / "models" / mantissa.GEMMA4_DIR).mkdir(parents=True)
        (self.d / "models" / mantissa.GEMMA4_DIR / two["UD-IQ4_XS"][0]).write_bytes(b"g")
        picked = {}

        def choose(question, intro, options, default, yes, outro=()):
            if question == "Which file?":
                picked["options"], picked["default"] = [o[0] for o in options], default
                return 4                                # (UD-IQ4_XS)
            return default

        with patch.object(mantissa, "GEMMA4_QUANTS", two), patch.object(mantissa, "choose", choose):
            a = args(models_dir=str(self.d / "models"), family="gemma4")
            with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "BUILD", self.d / "build"), \
                    patch.object(mantissa, "GEMMA4_EXE", self.exe), \
                    patch.object(mantissa, "check_pc", return_value={"gpus": [GPU(86, 8.0)]}), \
                    patch.object(mantissa, "gemma4_whole", lambda p: p.is_file()), \
                    patch.object(mantissa, "gemma4_tokenizer_step", lambda d, g: d / "gemma4" / "tokenizer"), \
                    patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.bat"), \
                    patch.object(mantissa, "gemma4_mtp_step", return_value=None), \
                    patch.object(mantissa, "engine_step"), \
                    patch.object(mantissa, "configs", return_value=[]), \
                    patch.object(mantissa, "step"), patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
                cfg = json.loads(mantissa.set_up(a, {}).read_text())
        self.assertEqual(picked, {"options": ["UD-IQ2_M  10.0 GB", "UD-Q2_K_XL  10.6 GB", "UD-IQ3_XXS  11.4 GB",
                                              "UD-Q3_K_XL  12.9 GB", "UD-IQ4_XS  13.6 GB", "UD-IQ4_NL  13.6 GB",
                                              "MXFP4_MOE  16.6 GB", "UD-Q4_K_M  16.9 GB", "UD-Q4_K_XL  17.0 GB",
                                              "UD-Q5_K_XL  21.2 GB", "UD-Q6_K  23.2 GB", "Another file ..."],
                                  "default": 8})
        self.assertEqual(cfg["installer"]["quant"], "UD-IQ4_XS")
        self.assertTrue(cfg["args"][1].endswith("gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"))
        self.assertEqual(mantissa.Q.config_label(cfg), "Gemma-4-26B-A4B · unsloth UD-IQ4_XS")

    def test_a_card_it_does_not_run_on(self):
        with self.assertRaises(SystemExit):
            self.run_setup([GPU(61, 8.0)])

    def test_not_downloaded(self):
        with patch.object(mantissa, "offer_download", return_value=False) as offer:
            cfg_path, _ = self.run_setup([GPU(120, 8.0)], have_model=False)
        self.assertIsNone(cfg_path)
        self.assertEqual(offer.call_args[0][4]["repo"], "unsloth/gemma-4-26B-A4B-it-GGUF")
        self.assertEqual(offer.call_args[0][4]["file"], "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")



def fake_hf(check_ok=True, split=False, calls=None):
    """tools/hf_quant.py as Hugging Face would answer it for the repo (no network)."""
    hf = types.ModuleType("hf_quant")
    names = {q: f"gemma-4-26B-A4B-it-{q}.gguf" for q in ("UD-IQ3_XXS", "UD-IQ4_XS", "UD-Q4_K_XL", "UD-Q6_K_XL", "Q8_0",
                                                          "UD-Q5_K_XL")}
    sizes = {"UD-IQ3_XXS": 11416548832, "UD-IQ4_XS": 13597177568, "UD-Q4_K_XL": 17010980576,
             "UD-Q5_K_XL": 21217769184, "UD-Q6_K_XL": 23295391456, "Q8_0": 26859861728}
    hf.commit = lambda repo, revision="main", opener=None: "c0ffee"
    hf.tree = lambda repo, sha, opener=None: [{"path": n, "size": sizes[q], "sha256": "ab" * 32}
                                              for q, n in names.items()]
    hf.quants = lambda files, repo=None: {f["path"][len("gemma-4-26B-A4B-it-"):-5]: [f]
                               for f in sorted(files, key=lambda f: f["size"])}

    def manifest(repo, quant, revision="main", opener=None, look=True):
        (calls if calls is not None else []).append((quant, look))
        files = {names[quant]: [sizes[quant], "cd" * 32]}
        if split:
            files = {f"{quant}-0000{i}-of-00002.gguf": [10**9 * i, "ef" * 32] for i in (1, 2)}
        m = {"repo": repo, "revision": "c0ffee", "folder": quant if split else "", "files": files}
        if look:
            m["check"] = {"ok": check_ok, "problems": [] if check_ok else ["no GPU expert kernel for TQ1_0"],
                          "types": {"Q6_K": 1}}
        return m
    hf.manifest = manifest
    return hf


class Drafter(unittest.TestCase):
    """Gemma 4's MTP drafter: downloaded into the model's folder and --mtp in the config, unless --drafting off; one
    switched off on the Models page stays off."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)

    def step(self, **kw):
        got = []

        def offer(a, what, folder, files, m, optional=False):
            got.append((what, files, m))
            files[0].parent.mkdir(parents=True, exist_ok=True)
            files[0].write_bytes(b"g")
            return True
        hf = types.ModuleType("hf_quant")
        hf.commit = lambda repo, revision="main", opener=None: "c0ffee"
        hf.tree = lambda repo, sha, opener=None: [{"path": "mtp-gemma-4-26B-A4B-it.gguf", "size": 461766816,
                                                   "sha256": "dd" * 32}]
        with patch.object(mantissa, "offer_download", offer), patch.dict(sys.modules, {"hf_quant": hf}), \
                patch.object(mantissa.MI, "whole_gguf", lambda p, *x: None if p.is_file() else "missing"), \
                patch.object(mantissa, "ok"):
            return mantissa.gemma4_mtp_step(args(**kw), self.d), got

    def test_downloaded(self):
        f, got = self.step()
        self.assertEqual(f, self.d / "mtp-gemma-4-26B-A4B-it.gguf")
        (what, files, m), = got
        self.assertEqual((files, m["revision"], m["sha256"]), ([f], "c0ffee", {f.name: "dd" * 32}))
        self.assertEqual(self.step(), (f, []))                      # (there already)
        self.assertEqual(self.step(drafting="off"), (None, []))

    def test_in_the_config(self):
        def write(mtp):
            with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "ok"), patch.object(mantissa, "step"), \
                    patch.object(mantissa, "write_run_script", lambda p, port: p):
                return mantissa.write_config_gemma4(args(), {"index": 0}, Path("g.gguf"), Path("tok"), 32768,
                                                    Path("models"), Path("models/x"), "UD-Q4_K_XL", None, mtp)
        p = write(Path("models/x/mtp.gguf"))
        cfg = json.loads(p.read_text())
        self.assertEqual(cfg["args"][-2:], ["--mtp", str(Path("models/x/mtp.gguf"))])
        cfg["args"] = cfg["args"][:-2]
        cfg["mtp_off"] = str(Path("models/x/mtp.gguf"))                # (the Models page's Drafting: off)
        p.write_text(json.dumps(cfg))
        cfg = json.loads(write(Path("models/x/mtp.gguf")).read_text())
        self.assertEqual(("--mtp" in cfg["args"], cfg.get("mtp_off")), (False, str(Path("models/x/mtp.gguf"))))


class Quants(unittest.TestCase):
    """One config a quant (quant_config): a second quant of Gemma 4 took the first one's place, so the Models page lost
    the first."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)

    def write(self, quant, mtp=None, **kw):
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "ok"), patch.object(mantissa, "step"), \
                patch.object(mantissa, "write_run_script", lambda p, port: p):
            p = mantissa.write_config_gemma4(args(**kw), {"index": 0}, Path(f"{quant}.gguf"), Path("tok"), 32768,
                                             Path("models"), Path("models/x"), quant, None, mtp)
        return p.name, json.loads(p.read_text())

    def test_each_its_own(self):
        first = "mantissa-gemma-4-26b-a4b.json"
        self.assertEqual(self.write("UD-IQ2_M", api_key="k")[0], first)     # (the first set up: the model's own name)
        cfg = json.loads((self.d / first).read_text())
        (self.d / first).write_text(json.dumps(dict(cfg, args=cfg["args"] + ["--chunk", "256"], mtp_off="m.gguf")))
        name, cfg = self.write("UD-Q4_K_XL", Path("m.gguf"))
        self.assertEqual((name, cfg["installer"]["quant"]), ("mantissa-gemma-4-26b-a4b-q4_k_xl.json", "UD-Q4_K_XL"))
        self.assertEqual((cfg["api_key"], cfg["args"][-4:]), ("k", ["--chunk", "256", "--mtp", "m.gguf"]))
        self.assertEqual(json.loads((self.d / first).read_text())["installer"]["quant"], "UD-IQ2_M")
        self.assertEqual(self.write("UD-IQ2_M")[0], first)                  # (again: each in its own)
        self.assertEqual(self.write("UD-Q4_K_XL")[0], "mantissa-gemma-4-26b-a4b-q4_k_xl.json")
        self.assertEqual(len(list(self.d.glob("*.json"))), 2)

    def test_anyone_elses_file(self):
        self.write("UD-Q4_K_XL")
        with patch.dict(mantissa.ANY_SOURCES, {"Org/My Mix-GGUF:Q4_K_M": {"family": "gemma4", "repo": "Org/My Mix-GGUF", "local": None,
                                                                         "dir": "Org--My Mix-GGUF"},
                                               "/a/b/Mix.gguf": {"family": "gemma4", "repo": None, "local": Path("/a/b/Mix.gguf"),
                                                                 "dir": "local--Mix"}}):
            self.assertEqual(self.write("Org/My Mix-GGUF:Q4_K_M")[0], "mantissa-gemma-4-26b-a4b-org-my-mix-gguf-q4_k_m.json")
            self.assertEqual(self.write("/a/b/Mix.gguf")[0], "mantissa-gemma-4-26b-a4b-local-mix.json")


class Vision(unittest.TestCase):
    """By default: the vision tower (unsloth's mmproj-F16.gguf) in <model folder>/vision and the config's "vision"
    entry; without it, text only."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.vexe = self.d / "mantissa-vision.exe"
        self.vexe.write_bytes(b"x")
        self.takes = True                                              # (the engine's --help lists --vision)

    def step(self, **kw):
        got = []

        def offer(a, what, folder, files, m, optional=False):
            got.append((what, files, m))
            files[0].parent.mkdir(parents=True, exist_ok=True)
            files[0].write_bytes(b"g")
            return True
        hf = types.ModuleType("hf_quant")
        hf.commit = lambda repo, revision="main", opener=None: "c0ffee"
        hf.tree = lambda repo, sha, opener=None: [{"path": "mmproj-F16.gguf", "size": 1193058784, "sha256": "ee" * 32}]
        with patch.object(mantissa, "VEXE", self.vexe), patch.object(mantissa, "offer_download", offer), \
                patch.object(mantissa, "engine_takes_vision", lambda exe: self.takes), \
                patch.object(mantissa.MI, "whole_gguf", lambda p, *x: None if p.is_file() else "missing"), \
                patch.dict(sys.modules, {"hf_quant": hf}), patch.object(mantissa, "step"), patch.object(mantissa, "ok"):
            v = mantissa.gemma4_vision_step(args(**kw), self.d / "m", self.d / "m" / "g.gguf")
        return v, got

    def test_asked(self):
        v, got = self.step()
        mm = self.d / "m" / "vision" / "mmproj-F16.gguf"
        self.assertEqual(v, {"exe": str(self.vexe), "mmproj": str(mm), "model": str(self.d / "m" / "g.gguf"), "gpu": True,
                             "max_tokens": 280})
        (what, files, m), = got
        self.assertEqual((files, m["revision"], m["files"], m["sha256"]),
                         ([mm], "c0ffee", {"mmproj-F16.gguf": 1193058784}, {"mmproj-F16.gguf": "ee" * 32}))
        self.assertEqual(self.step()[1], [])                                   # (there already: not again)

    def test_not_asked(self):
        self.assertEqual(self.step(no_vision=True), (None, []))
        self.assertEqual(self.step(gemma4_vision=True, no_vision=True), (None, []))

    def test_engine_without_vision(self):
        """An engine from before --vision would refuse the flag: text only, nothing downloaded."""
        self.takes = False
        self.assertEqual(self.step(), (None, []))

    def test_engine_takes_vision(self):
        exe = self.d / "engine.py"
        for text, want in (("[--mtp A.gguf]\\n[--vision (--serve takes pictures)]", True), ("[--mtp A.gguf]", False)):
            exe.write_text(f"#!{sys.executable}\nprint('{text}')\n")
            exe.chmod(0o755)
            self.assertEqual(mantissa.engine_takes_vision(exe), want)
        self.assertFalse(mantissa.engine_takes_vision(self.d / "missing"))

    def test_in_the_config(self):
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "ok"), patch.object(mantissa, "step"), \
                patch.object(mantissa, "write_run_script", lambda p, port: p):
            p = mantissa.write_config_gemma4(args(), {"index": 0}, Path("g.gguf"), Path("tok"), 32768, Path("models"),
                                             Path("models/x"), "UD-Q4_K_XL", {"mmproj": "p.gguf"})
            cfg = json.loads(p.read_text())
            self.assertEqual((cfg["vision"], cfg["args"][-2:]), ({"mmproj": "p.gguf"}, ["--chunk", "512"]))
            p.write_text(json.dumps(dict(cfg, args=cfg["args"][:-2] + ["--chunk", "128"])))   # (one set by hand: too small)
            p = mantissa.write_config_gemma4(args(), {"index": 0}, Path("g.gguf"), Path("tok"), 32768, Path("models"),
                                             Path("models/x"), "UD-Q4_K_XL", {"mmproj": "p.gguf"})
            self.assertEqual(json.loads(p.read_text())["args"][-2:], ["--chunk", "512"])
            p = mantissa.write_config_gemma4(args(), {"index": 0}, Path("g.gguf"), Path("tok"), 32768, Path("models"),
                                             Path("models/x"))
            self.assertNotIn("vision", json.loads(p.read_text()))   # (its --chunk kept, as the Models page's would be)


class Another(unittest.TestCase):
    """Another of unsloth's files than the four tried: read from Hugging Face, its header checked first."""

    def setUp(self):
        mantissa.GEMMA4_FOUND.clear()
        mantissa.GEMMA4_PARTS.clear()
        self.addCleanup(mantissa.GEMMA4_PARTS.clear)
        mantissa._gemma4_forms.clear()
        self.addCleanup(mantissa.GEMMA4_FOUND.clear)
        self.addCleanup(mantissa._gemma4_forms.clear)

    def quiet(self):
        return patch.multiple(mantissa, say=lambda *a, **k: None, ok=lambda *a, **k: None)

    def test_by_flag(self):
        calls = []
        with patch.dict(sys.modules, {"hf_quant": fake_hf(calls=calls)}), self.quiet():
            self.assertEqual(mantissa.gemma4_quant(args(gemma4_quant="q6_k_xl"), {}), "UD-Q6_K_XL")
            self.assertEqual(mantissa.gemma4_quant(args(gemma4_quant="ud-iq4_xs"), {}), "UD-IQ4_XS")   # (a listed one)
            form = mantissa.gemma4_form("UD-Q6_K_XL")
        self.assertEqual(calls, [("UD-Q6_K_XL", True)])                     # (its header looked at, once)
        self.assertEqual(mantissa.gemma4_files("UD-Q6_K_XL")[:2], ("gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf", 23.3))
        self.assertEqual((form["revision"], form["files"], form["sha256"]),
                         ("c0ffee", {"gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf": 23295391456},
                          {"gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf": "cd" * 32}))

    def test_by_model_id(self):
        a = args(model="gemma-4-26b-a4b-q8_0", gemma4_quant=None)
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual((a.family, a.gemma4_quant), ("gemma4", "Q8_0"))
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), self.quiet():
            self.assertEqual(mantissa.gemma4_quant(a, {}), "Q8_0")

    def test_refused(self):
        for hf, said in ((fake_hf(check_ok=False), "no GPU expert kernel for TQ1_0"),
                         (fake_hf(), "has no file")):
            with self.subTest(said=said), patch.dict(sys.modules, {"hf_quant": hf}), self.quiet(), \
                    patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
                with self.assertRaises(SystemExit):
                    mantissa.gemma4_quant(args(gemma4_quant="UD-Q6_K_XL" if said != "has no file" else "TQ1_0"), {})
                self.assertIn(said, fail.call_args[0][0])
        self.assertEqual(mantissa.GEMMA4_FOUND, {})

    def test_a_file_in_parts(self):
        """(BF16 on Hugging Face) every part downloaded into the model's folder, the engine given the first."""
        with patch.dict(sys.modules, {"hf_quant": fake_hf(split=True)}), self.quiet():
            self.assertEqual(mantissa.gemma4_quant(args(gemma4_quant="UD-Q6_K_XL"), {}), "UD-Q6_K_XL")
        parts = ["UD-Q6_K_XL-00001-of-00002.gguf", "UD-Q6_K_XL-00002-of-00002.gguf"]
        self.assertEqual((mantissa.GEMMA4_PARTS["UD-Q6_K_XL"], mantissa.gemma4_files("UD-Q6_K_XL")[:2]), (parts, (parts[0], 3.0)))
        form = mantissa.gemma4_form("UD-Q6_K_XL")
        self.assertEqual((form["folder"], form["files"]), ("UD-Q6_K_XL", {parts[0]: 10**9, parts[1]: 2 * 10**9}))
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        got = []

        def offer(a, what, folder, files, m, optional=False):
            got.append((what, files))
            for f in files:
                f.write_bytes(b"g")
            return True
        with patch.object(mantissa, "offer_download", offer), patch.object(mantissa, "step"), self.quiet(), \
                patch.object(mantissa, "gemma4_whole", lambda p: p.is_file()), \
                patch.object(mantissa.MI, "whole_gguf", lambda p, *x: None if p.is_file() else "missing"):
            self.assertEqual(mantissa.gemma4_model_step(args(), d, "UD-Q6_K_XL"), d / parts[0])
        self.assertEqual(got, [("Gemma 4 26B-A4B UD-Q6_K_XL (3 GB in 2 files)", [d / n for n in parts])])

    def test_from_the_menu(self):
        asked = []

        def choose(question, intro, options, default, yes, outro=()):
            asked.append((question, [o[0] for o in options], default))
            return len(options) - 1 if question == "Which file?" else 1     # Another file ..., then the second one

        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), self.quiet(), patch.object(mantissa, "choose", choose):
            self.assertEqual(mantissa.gemma4_quant(args(), {}), "Q8_0")
        self.assertEqual(asked[0][1][-1], "Another file ...")
        self.assertEqual(asked[1][:2], ("Which other file?", ["UD-Q6_K_XL  23.3 GB", "Q8_0  26.9 GB"]))
        # a setup again of such a file: offered again, first
        asked.clear()
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), self.quiet(), \
                patch.object(mantissa, "choose", lambda q, i, o, d, y, outro=(): asked.append(([x[0] for x in o], d)) or d):
            self.assertEqual(mantissa.gemma4_quant(args(), {"installer": {"quant": "UD-Q6_K_XL"}}), "UD-Q6_K_XL")
        self.assertEqual(asked[0][0][asked[0][1]], "UD-Q6_K_XL")

    def test_a_listed_file_checked_by_its_sha256(self):
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}):
            form = mantissa.gemma4_form("UD-IQ4_XS")
        self.assertEqual((form["revision"], form["sha256"]), ("c0ffee", {"gemma-4-26B-A4B-it-UD-IQ4_XS.gguf": "cd" * 32}))
        mantissa._gemma4_forms.clear()
        broken = types.ModuleType("hf_quant")                              # (no network: by its header, as before)
        with patch.dict(sys.modules, {"hf_quant": broken}):
            form = mantissa.gemma4_form("UD-IQ4_XS")
        self.assertEqual((form["revision"], form["sha256"], form["file"]), ("main", {}, "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"))


if __name__ == "__main__":
    unittest.main()
