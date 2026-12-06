"""tools/test_setup_inkling.py - Inkling 2 Mini in the setup (where its engine is there: Mantissa for Windows): the
model asked first, the card it runs on, its contexts, the model found or downloaded, its tokenizer and config.  No GPU,
no network.

    python -m unittest tools.test_setup_inkling -v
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
        a = args(model="Inkling-2-Mini")
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual(a.family, "ik2")
        self.assertIn("give one of them", mantissa.model_option(args(model="inkling", qwen_quant="qwen4-35b")))

    def test_the_card(self):
        self.assertIsNone(mantissa.inkling_gpu({"gpus": [GPU(75, 8.0)]}))        # (an RTX 20: Qwen4 only)
        self.assertEqual(mantissa.inkling_gpu({"gpus": [GPU(86, 12.0), GPU(89, 24.0, 1)]})["index"], 1)

    def test_asked_with_qwen4_recommended(self):
        seen = {}

        def choose(question, intro, options, default, yes, outro=()):
            seen.update(question=question, options=options, default=default)
            return 1

        with patch.object(mantissa, "choose", choose):
            self.assertEqual(mantissa.choose_family(args(), {}, {"gpus": [GPU(120, 8.0)]}), "ik2")
            self.assertEqual(seen["question"], "Which model?")
            self.assertEqual([o[1] for o in seen["options"]], ["recommended", None])
            self.assertEqual(seen["default"], 0)
            # a card too small for Qwen4: Inkling recommended; a setup again of Inkling: Inkling first
            mantissa.choose_family(args(), {}, {"gpus": [GPU(86, 4.0)]})
            self.assertEqual(([o[1] for o in seen["options"]], seen["default"]), ([None, "recommended"], 1))
            mantissa.choose_family(args(), {"exe": "x/mantissa-ik2.exe"}, {"gpus": [GPU(120, 8.0)]})
            self.assertEqual(seen["default"], 1)
        with patch.object(mantissa, "choose", side_effect=AssertionError("asked")), patch.object(mantissa, "say"):
            self.assertEqual(mantissa.choose_family(args(), {}, {"gpus": [GPU(75, 8.0)]}), "qwen")

    def test_not_asked_without_its_engine(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa, "IK2_EXE", Path(tmp) / "none.exe"), \
                patch.object(mantissa, "set_up_qwen", return_value="q") as q, \
                patch.object(mantissa, "choose_family", side_effect=AssertionError("asked")):
            self.assertEqual(mantissa.set_up(args(), {}), "q")
            q.assert_called_once()


class SetUp(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "build").mkdir()
        self.exe = self.d / "build" / "mantissa-ik2.exe"
        self.exe.write_bytes(b"x")

    def run_setup(self, gpus, ask_ctx=None, have_model=True):
        seen = {}

        def choose(question, intro, options, default, yes, outro=()):
            seen.setdefault("questions", []).append(question)
            if question == "Context?":
                seen["contexts"] = [o[0] for o in options]
                return ask_ctx if ask_ctx is not None else default
            return 1                                    # (Which model?: Inkling)

        def extract(gguf, out, template):
            (Path(out) / "tokenizer").mkdir(parents=True)
            (Path(out) / "tokenizer" / "vocab.json").write_text("{}")

        models = self.d / "models"
        gguf = models / mantissa.INKLING_DIR / mantissa.INKLING_FILE
        if have_model:
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"g")
        st = types.ModuleType("strata_tokenizer")
        st.extract = extract
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "BUILD", self.d / "build"), \
                patch.object(mantissa, "IK2_EXE", self.exe), patch.object(mantissa, "choose", choose), \
                patch.object(mantissa, "check_pc", return_value={"gpus": gpus}), \
                patch.object(mantissa, "inkling_whole", lambda p: p.is_file()), \
                patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.bat"), \
                patch.object(mantissa, "configs", return_value=[]), \
                patch.dict(sys.modules, {"strata_tokenizer": st}), \
                patch.object(mantissa, "step"), patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
            cfg = mantissa.set_up(args(models_dir=str(models)), {})
        return cfg, seen

    def test_a_setup(self):
        cfg_path, seen = self.run_setup([GPU(120, 8.0, 0)])
        self.assertEqual(seen["questions"], ["Which model?", "Context?"])
        self.assertEqual(seen["contexts"], ["16K tokens", "32K tokens", "64K tokens", "128K tokens"])   # (8 GB)
        self.assertEqual(cfg_path.name, "mantissa-inkling-2-mini.json")
        cfg = json.loads(cfg_path.read_text())
        gguf = self.d / "models" / mantissa.INKLING_DIR / mantissa.INKLING_FILE
        self.assertEqual(cfg["exe"], str(self.exe))
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "65536"])
        self.assertEqual(cfg["tokenizer"], str(gguf.parent / "ik2" / "tokenizer"))
        self.assertEqual((cfg["model_name"], cfg["gpu"], cfg["installer"]["family"]), ("inkling-2-mini", [0], "ik2"))
        self.assertEqual(mantissa.config_family(cfg), "ik2")

    def test_a_big_card_and_its_longer_contexts(self):
        cfg_path, seen = self.run_setup([GPU(89, 24.0, 2)], ask_ctx=4)
        self.assertEqual(seen["contexts"][-1], "256K tokens")
        cfg = json.loads(cfg_path.read_text())
        self.assertEqual((cfg["args"][-1], cfg["gpu"]), ("262144", [2]))

    def test_not_downloaded(self):
        with patch.object(mantissa, "offer_download", return_value=False) as offer:
            cfg_path, _ = self.run_setup([GPU(120, 8.0)], have_model=False)
        self.assertIsNone(cfg_path)
        what, d, files, m = offer.call_args[0][1:5]
        self.assertEqual((what, files[0].name, m["repo"], m["file"]), ("Inkling 2 Mini (18 GB)", mantissa.INKLING_FILE,
                                                                       "unsloth/Inkling-2-Mini-GGUF", mantissa.INKLING_FILE))
        self.assertEqual(mantissa.file_url(m, mantissa.INKLING_FILE),
                         "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_XL.gguf")


if __name__ == "__main__":
    unittest.main()
