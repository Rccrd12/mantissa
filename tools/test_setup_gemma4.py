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

        def card(gpu, prev=None, ik2=True):
            with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa.S, "UI", UI()), \
                    patch.object(mantissa, "IK2_EXE", Path(__file__) if ik2 else Path(tmp) / "none.exe"), \
                    patch.object(mantissa, "GEMMA4_EXE", Path(__file__)), patch.object(mantissa, "ok"), \
                    patch.object(mantissa, "mem_gb", return_value=(32.0, 20.0)):
                a = args(drafting=None)
                got = mantissa.window_choices(a, prev or {}, {"gpus": [gpu]}, lambda fam: {})
            return got, a, seen["spec"]

        got, a, spec = card(GPU(120, 8.0))
        self.assertEqual([m["id"] for m in spec["models"]], ["qwen", "ik2", "gemma4"])
        g = spec["models"][2]
        self.assertEqual((g["label"], g["note"], g["measure"]), ("Gemma 4 26B-A4B", None, False))
        self.assertEqual([q["label"] for q in g["quants"]], ["UD-IQ3_XXS", "UD-IQ4_XS", "UD-Q4_K_XL", "UD-Q5_K_XL"])
        self.assertEqual((g["quants"][g["quant"]]["id"], g["quants"][g["quant"]]["note"]), ("UD-Q4_K_XL", "recommended"))
        self.assertEqual([c["label"] for c in g["contexts"]], ["8K", "16K", "32K", "64K", "128K", "256K"])
        self.assertEqual(g["contexts"][g["context"]]["value"], 32768)
        self.assertEqual(len(g["quants"][0]["memory"]), len(g["contexts"]))
        self.assertEqual((got, a.context, a.models_dir, a.download_model, a.qwen_quant, a.gemma4_quant),
                         ("gemma4", 65536, "D:/models", True, None, "UD-IQ4_XS"))
        self.assertEqual(spec["model"], 0)
        self.assertEqual(card(GPU(120, 8.0), {"exe": "x/mantissa-gemma4.exe"})[2]["model"], 2)   # (set up before)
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
                patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.bat"), \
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
                return 1
            return default

        with patch.object(mantissa, "GEMMA4_QUANTS", two), patch.object(mantissa, "choose", choose):
            a = args(models_dir=str(self.d / "models"), family="gemma4")
            with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "BUILD", self.d / "build"), \
                    patch.object(mantissa, "GEMMA4_EXE", self.exe), \
                    patch.object(mantissa, "check_pc", return_value={"gpus": [GPU(86, 8.0)]}), \
                    patch.object(mantissa, "gemma4_whole", lambda p: p.is_file()), \
                    patch.object(mantissa, "gemma4_tokenizer_step", lambda d, g: d / "gemma4" / "tokenizer"), \
                    patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.bat"), \
                    patch.object(mantissa, "configs", return_value=[]), \
                    patch.object(mantissa, "step"), patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
                cfg = json.loads(mantissa.set_up(a, {}).read_text())
        self.assertEqual(picked, {"options": ["UD-IQ3_XXS  11.4 GB", "UD-IQ4_XS  13.6 GB", "UD-Q4_K_XL  17.0 GB",
                                              "UD-Q5_K_XL  21.2 GB"], "default": 2})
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


if __name__ == "__main__":
    unittest.main()
