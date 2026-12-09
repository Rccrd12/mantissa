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
            # a setup again of Inkling: Inkling first
            mantissa.choose_family(args(), {"exe": "x/mantissa-ik2.exe"}, {"gpus": [GPU(120, 8.0)]})
            self.assertEqual(seen["default"], 1)
        # not asked: a card too small for Qwen4 gets Inkling, an RTX 20 Qwen4
        with patch.object(mantissa, "choose", side_effect=AssertionError("asked")), patch.object(mantissa, "ok"):
            self.assertEqual(mantissa.choose_family(args(), {}, {"gpus": [GPU(86, 4.0)]}), "ik2")
            self.assertEqual(mantissa.choose_family(args(), {}, {"gpus": [GPU(75, 8.0)]}), "qwen")

    def test_every_choice_on_one_card_in_the_window(self):
        """Mantissa's window: one card - both models on an RTX 30 with 8 GB (Qwen4 first, its quant for this PC,
        its contexts up to 1M with their memory), Inkling alone on 4 GB, Qwen4 alone on an RTX 20; Install's answer
        becomes --qwen-quant, --context, --models-dir, --download-model and --drafting."""
        seen = {}

        class UI:
            in_window = True

            def __init__(self, answer):
                self.answer = answer

            def choices(self, spec):
                seen["spec"] = spec
                return self.answer(spec)

            def plan(self, steps):
                seen["plan"] = steps

        def card(gpu, answer):
            seen.clear()
            a = args(drafting=None)
            with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa.S, "UI", UI(answer)), \
                    patch.object(mantissa, "IK2_EXE", Path(__file__)), patch.object(mantissa, "ok"), \
                    patch.object(mantissa, "mem_gb", return_value=(32.0, 20.0)):
                got = mantissa.window_choices(a, {}, {"gpus": [gpu]}, lambda fam: {})
                seen["tmp"] = tmp
            return got, a, seen.get("spec")

        qwen = lambda s: {"model": "qwen", "quant": s["models"][0]["quants"][s["models"][0]["quant"]]["id"],  # noqa: E731
                          "context": 65536, "folder": "D:/models", "measure": False}
        got, a, spec = card(GPU(120, 8.0), qwen)
        self.assertEqual([m["id"] for m in spec["models"]], ["qwen", "ik2"])
        q = spec["models"][0]
        self.assertEqual([c["label"] for c in q["contexts"]][-2:], ["512K", "1M"])
        self.assertEqual(q["contexts"][q["context"]]["value"], 65536)               # (8 GB: 64K)
        self.assertEqual(q["quants"][q["quant"]]["note"], "recommended for this PC")
        self.assertTrue(all(len(x["memory"]) == len(q["contexts"]) for x in q["quants"]))
        self.assertEqual((got, a.context, a.models_dir, a.download_model, a.drafting),
                         ("qwen", 65536, "D:/models", True, "on"))
        self.assertEqual(a.qwen_quant, q["quants"][q["quant"]]["id"])
        self.assertNotIn(9, seen["plan"])                                           # (no speed test: no step 9)
        got, a, spec = card(GPU(86, 4.0), lambda s: {"model": "ik2", "quant": "", "context": 32768,
                                                     "folder": "D:/models", "measure": False})
        self.assertEqual(([m["id"] for m in spec["models"]], got, a.qwen_quant), (["ik2"], "ik2", None))
        got, a, spec = card(GPU(75, 8.0), qwen)
        self.assertEqual([m["id"] for m in spec["models"]], ["qwen"])
        # a 4 GB RTX 20: neither fits - the questions one by one (which say why)
        self.assertEqual(card(GPU(75, 4.0), qwen)[0], None)

    def test_not_found_the_user_shows_where_it_is(self):
        """Mantissa's window, the model not found: the user shows a folder - not there, asked again; there (Inkling's
        GGUF under any name, folders deep), it is put in place and nothing is downloaded."""
        with tempfile.TemporaryDirectory() as tmp:
            mine = Path(tmp) / "mine" / "deep"
            mine.mkdir(parents=True)
            (mine / "renamed.gguf").write_bytes(b"x" * 10)
            d = Path(tmp) / "models" / mantissa.INKLING_DIR
            d.mkdir(parents=True)
            gguf = d / mantissa.INKLING_FILE
            whole = lambda p: Path(p).name == "renamed.gguf" or (Path(p) == gguf and gguf.exists())  # noqa: E731
            asked = []

            class UI:
                in_window = True

                def locate(self, question, intro, download):
                    asked.append(intro[0])
                    return [str(Path(tmp) / "models"), str(Path(tmp) / "mine")][len(asked) - 1]

            def link(src, dest, size, may_copy):
                shutil.copyfile(src, dest)
                return "linked"
            with patch.object(mantissa, "inkling_whole", whole), patch.object(mantissa.MI, "link_or_copy", link), \
                    patch.object(mantissa.S, "UI", UI()), patch.object(mantissa, "step"), \
                    patch.object(mantissa, "ok"), patch.object(mantissa, "offer_download") as offer:
                self.assertEqual(mantissa.inkling_model_step(args(), d), gguf)
            offer.assert_not_called()
            self.assertEqual(len(asked), 2)
            self.assertIn("It is not in", asked[1])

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
            (Path(out) / "tokenizer").mkdir(parents=True, exist_ok=True)
            (Path(out) / "tokenizer" / "vocab.json").write_text("{}")

        models = self.d / "models"
        gguf = models / mantissa.INKLING_DIR / mantissa.INKLING_FILE
        if have_model:
            gguf.parent.mkdir(parents=True, exist_ok=True)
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
        self.assertEqual(seen["contexts"], ["16K tokens", "32K tokens", "64K tokens", "128K tokens", "256K tokens",
                                            "512K tokens", "1M tokens"])   # (8 GB too: the KV rows grow with the chat)
        self.assertEqual(cfg_path.name, "mantissa-inkling-2-mini.json")
        cfg = json.loads(cfg_path.read_text())
        gguf = self.d / "models" / mantissa.INKLING_DIR / mantissa.INKLING_FILE
        self.assertEqual(cfg["exe"], str(self.exe))
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "65536"])
        self.assertEqual(cfg["tokenizer"], str(gguf.parent / "ik2" / "tokenizer"))
        self.assertEqual((cfg["model_name"], cfg["gpu"], cfg["installer"]["family"]), ("inkling-2-mini", [0], "ik2"))
        self.assertEqual(mantissa.config_family(cfg), "ik2")

    def test_a_setup_again_keeps_the_server_settings(self):
        # (Project Maya #1089: the port the page moved to, the model management, the idle unload, the loop guard, the
        #  thinking budget the dashboard's field set and the Models page's Answers at once were lost)
        cfg_path, _ = self.run_setup([GPU(120, 8.0, 0)])
        cfg = json.loads(cfg_path.read_text())
        cfg.update(port=8091, model_management=False, idle_unload_s=600, loop_guard=False, fit_max_tokens=False,
                   thinking_budget=4096, api_key="k")
        cfg["installer"]["thinking_budget_set"] = True
        cfg["args"] += ["--parallel", "3"]
        cfg_path.write_text(json.dumps(cfg))
        cfg_path, _ = self.run_setup([GPU(120, 8.0, 0)])
        new = json.loads(cfg_path.read_text())
        for k in ("port", "model_management", "idle_unload_s", "loop_guard", "fit_max_tokens", "thinking_budget",
                  "api_key"):
            self.assertEqual(new[k], cfg[k], k)
        self.assertTrue(new["installer"]["thinking_budget_set"])
        self.assertEqual(new["args"][-2:], ["--parallel", "3"])

    def test_a_big_card_and_its_longer_contexts(self):
        cfg_path, seen = self.run_setup([GPU(89, 24.0, 2)], ask_ctx=4)
        self.assertEqual(seen["contexts"][-1], "1M tokens")
        cfg = json.loads(cfg_path.read_text())
        self.assertEqual((cfg["args"][-1], cfg["gpu"]), ("262144", [2]))

    def test_past_what_the_gpu_holds_said_on_the_card(self):
        """Every context up to 1M on any card; past what its VRAM holds (128K under 22 GB, 336K on 24 GB) the card
        says a chat that long stops the model, without the recommended mark."""
        seen = {}

        class UI:
            in_window = True

            def choices(self, spec):
                seen["spec"] = spec
                return {"model": "ik2", "quant": "", "context": 65536, "folder": "D:/models", "measure": False}

            def plan(self, steps):
                pass

        for vram, fits, limit in ((8.0, "128K", 131072), (24.0, "336K", 344064)):
            with patch.object(mantissa.S, "UI", UI()), patch.object(mantissa, "IK2_EXE", Path(__file__)), \
                    patch.object(mantissa, "ok"), patch.object(mantissa, "mem_gb", return_value=(32.0, 20.0)):
                mantissa.window_choices(args(drafting=None), {}, {"gpus": [GPU(120, vram)]}, lambda fam: {})
            ik = next(m for m in seen["spec"]["models"] if m["id"] == "ik2")
            self.assertEqual([c["label"] for c in ik["contexts"]][-3:], ["256K", "512K", "1M"])
            for c in ik["contexts"]:
                past = c["value"] > limit
                self.assertEqual(bool(c["about"]), past, (vram, c["label"]))
                if past:
                    self.assertIn(f"about {fits}", c["about"])
                    self.assertIsNone(c["note"])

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
