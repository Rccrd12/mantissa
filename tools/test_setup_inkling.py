"""tools/test_setup_inkling.py - Inkling 2 Mini in the setup (where its engine is there: Mantissa for Windows): the
model asked first, the card it runs on, its contexts, the model found or downloaded, its tokenizer and config.  No GPU,
no network.

    python -m unittest tools.test_setup_inkling -v
"""
from pathlib import Path
import json
import shutil
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa  # noqa: E402

_NO_GEMMA4 = patch.object(mantissa, "GEMMA4_EXE", ROOT / "build" / "no-mantissa-gemma4")   # (Gemma 4: test_setup_gemma4)


def setUpModule():
    _NO_GEMMA4.start()


def tearDownModule():
    _NO_GEMMA4.stop()


GPU = lambda arch, gb, i=0: {"index": i, "name": f"RTX {arch}", "vram_gb": gb, "arch": str(arch)}  # noqa: E731


def args(**kw):
    base = dict(model=None, qwen_quant=None, family=None, yes=False, context=None, models_dir=None, model_dir=None,
                no_search=True, download_model=False, port=None, host=None, api_key=None, env=[], inkling_quant=None,
                no_vision=True)
    return types.SimpleNamespace(**{**base, **kw})


def setUpModule():
    """A PC with 32 GB, whatever runs the tests: with 16 GB another file is recommended (SmallRam)."""
    p = patch.object(mantissa, "mem_gb", return_value=(32.0, 20.0))
    p.start()
    unittest.addModuleCleanup(p.stop)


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
                    patch.object(mantissa, "window_others", return_value={}), \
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
        """Mantissa's window, the model not found: the user shows a folder - not there, asked again; there (the file
        under any name, known by its size, folders deep), it is put in place and nothing is downloaded."""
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

                def say(self, msg):
                    return True

                def locate(self, question, intro, download, whole="", there=None):
                    asked.append(intro[0])
                    self.whole = whole                  # (the search of the whole PC offered)
                    return [str(Path(tmp) / "models"), str(Path(tmp) / "mine")][len(asked) - 1]

            def link(src, dest, size, may_copy):
                shutil.copyfile(src, dest)
                return "linked"
            with patch.object(mantissa, "inkling_whole", whole), patch.object(mantissa.MI, "link_or_copy", link), \
                    patch.object(mantissa.S, "UI", UI()), patch.object(mantissa, "step"), \
                    patch.object(mantissa, "inkling_files", return_value=(mantissa.INKLING_FILE, 1e-8, "")), \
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


class SmallRam(unittest.TestCase):
    def test_the_file_for_this_pc(self):
        for ram, vram, want in ((15.3, 4.0, "Gyro-S"), (15.3, 8.0, "Gyro-S"), (15.3, 24.0, mantissa.INKLING_QUANT),
                                (23.4, 4.0, mantissa.INKLING_QUANT), (31.4, 8.0, mantissa.INKLING_QUANT),
                                (0.0, 4.0, mantissa.INKLING_QUANT)):   # (RAM not read: the usual one)
            self.assertEqual(mantissa.recommended_inkling_quant(ram, vram), want, (ram, vram))

    def test_yes_takes_it(self):
        with patch.object(mantissa, "mem_gb", return_value=(15.3, 9.0)):
            self.assertEqual(mantissa.inkling_quant(args(yes=True), {}, 4.0), "Gyro-S")
            self.assertEqual(mantissa.inkling_quant(args(yes=True), {"installer": {"quant": "UD-IQ1_S"}}, 4.0), "UD-IQ1_S")


class Vision(unittest.TestCase):
    """By default: the image encoder (unsloth's mmproj-F16.gguf) in <model folder>/vision, the vocabulary file it opens
    and the config's "vision" entry; without it, text only."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        s = lambda t: struct.pack("<Q", len(t)) + t.encode()   # noqa: E731
        self.gguf = self.d / "g.gguf"
        self.gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 5) +
                              s("general.architecture") + struct.pack("<I", 8) + s("inkling2_loop") +
                              s("inkling2_loop.block_count") + struct.pack("<II", 4, 24) +
                              s("tokenizer.ggml.model") + struct.pack("<I", 8) + s("gpt2") +
                              s("tokenizer.ggml.pre") + struct.pack("<I", 8) + s("inkling2") +
                              s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("b") +
                              s("blk.0.ffn_up_exps.weight") + struct.pack("<IQQIQ", 2, 128, 1, 144, 0) + bytes(256))

    def step(self, ready=True, down=True, **kw):
        got = []

        def offer(a, what, folder, files, m, addon=False):
            got.append((files, m, addon))
            if down:
                files[0].parent.mkdir(parents=True, exist_ok=True)
                files[0].write_bytes(b"g")
            return down
        hf = types.ModuleType("hf_quant")
        hf.commit = lambda repo, revision="main", opener=None: "c0ffee"
        hf.tree = lambda repo, sha, opener=None: [{"path": "mmproj-F16.gguf", "size": 639348160, "sha256": "ee" * 32}]
        with patch.object(mantissa, "vision_encoder_ready", lambda *a: ready), \
                patch.object(mantissa, "offer_download", offer), patch.object(mantissa, "warn"), \
                patch.object(mantissa.MI, "whole_gguf", lambda p, *x: None if p.is_file() else "missing"), \
                patch.dict(sys.modules, {"hf_quant": hf}), patch.object(mantissa, "step"), patch.object(mantissa, "ok"):
            v = mantissa.inkling_vision_step(args(**{"no_vision": False, **kw}), self.d / "m", self.gguf, {}, self.d)
        return v, got

    def test_downloaded_with_its_vocabulary(self):
        from gguf_reader import GGUFFile
        v, got = self.step()
        mm, voc = (self.d / "m" / "vision" / n for n in ("mmproj-F16.gguf", "inkling2-vocab.gguf"))
        self.assertEqual(v, {"exe": str(mantissa.VEXE), "mmproj": str(mm), "model": str(voc), "gpu": True})
        (files, m, addon), = got
        self.assertEqual((files, m["repo"], m["revision"], m["files"], addon),
                         ([mm], "unsloth/Inkling-2-Mini-GGUF", "c0ffee", {"mmproj-F16.gguf": 639348160}, True))
        # (an architecture and a pre-tokenizer the encoder's llama.cpp knows, the vocabulary as it is, no tensors)
        g = GGUFFile(voc)
        self.assertEqual({k: x for k, x in g.metadata.items() if k != "general.name"},
                         {"general.architecture": "llama", "llama.vocab_size": 2, "tokenizer.ggml.pre": "gpt-4o",
                          "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b"]})
        self.assertEqual((g.tensors, voc.stat().st_size % 32), ([], 0))
        self.assertEqual(self.step(), (v, []))                                 # (there already: not again)

    def test_text_only(self):
        self.assertEqual(self.step(no_vision=True), (None, []))
        self.assertEqual(self.step(ready=False), (None, []))                   # (no encoder: nothing downloaded)
        self.assertIsNone(self.step(down=False)[0])
        self.gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))          # (no vocabulary in it)
        self.assertIsNone(self.step()[0])

    def test_in_the_config(self):
        """Images switched off on the Models page stay off after a setup again."""
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "ok"), patch.object(mantissa, "step"), \
                patch.object(mantissa, "write_run_script", lambda p, port: p):
            write = lambda v: mantissa.write_config_inkling(   # noqa: E731
                args(), {"index": 0}, Path("g.gguf"), Path("tok"), 65536, Path("models"), Path("models/x"), "UD-Q4_K_XL", v)
            self.assertNotIn("vision", json.loads(write(None).read_text()))
            p = write({"mmproj": "p.gguf"})
            cfg = json.loads(p.read_text())
            self.assertEqual(cfg["vision"], {"mmproj": "p.gguf"})
            cfg["vision_off"] = cfg.pop("vision")
            p.write_text(json.dumps(cfg))
            cfg = json.loads(write({"mmproj": "p.gguf"}).read_text())
            self.assertEqual((cfg.get("vision"), cfg["vision_off"]), (None, {"mmproj": "p.gguf"}))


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
            if question == "Which file?":
                seen["files"] = [o[0] for o in options]
                return default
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
                patch.object(mantissa, "engine_step") as engine, \
                patch.object(mantissa, "configs", return_value=[]), \
                patch.dict(sys.modules, {"strata_tokenizer": st}), \
                patch.object(mantissa, "step"), patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
            cfg = mantissa.set_up(args(models_dir=str(models)), {})
        seen["engine"] = engine.call_args[0][2]
        return cfg, seen

    def test_a_setup(self):
        cfg_path, seen = self.run_setup([GPU(120, 8.0, 0)])
        self.assertEqual(seen["questions"], ["Which model?", "Which file?", "Context?"])
        self.assertEqual(seen["engine"], "mantissa-ik2")
        self.assertEqual(seen["files"], ["Gyro-S  7.7 GB", "UD-IQ1_S  7.8 GB", "UD-IQ1_M  8.0 GB", "Gyro-M  8.4 GB",
                                         "UD-IQ2_XXS  8.5 GB",
                                     "UD-Q2_K_XL  9.1 GB", "UD-IQ3_XXS  11.7 GB", "UD-Q3_K_XL  13.6 GB",
                                         "UD-IQ4_XS  15.7 GB", "UD-Q4_K_M  16.6 GB", "UD-Q4_K_XL  17.6 GB",
                                         "Another file ..."])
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
                   thinking_budget=4096, api_key="k", qwen_tool_call_recovery=True)
        cfg["installer"]["thinking_budget_set"] = True
        cfg["args"] += ["--parallel", "3"]
        cfg_path.write_text(json.dumps(cfg))
        cfg_path, _ = self.run_setup([GPU(120, 8.0, 0)])
        new = json.loads(cfg_path.read_text())
        for k in ("port", "model_management", "idle_unload_s", "loop_guard", "fit_max_tokens", "thinking_budget",
                  "api_key", "qwen_tool_call_recovery"):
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
                    patch.object(mantissa, "window_others", return_value={"UD-Q5_K_M": 19.96}), \
                    patch.object(mantissa, "ok"), patch.object(mantissa, "mem_gb", return_value=(32.0, 20.0)):
                mantissa.window_choices(args(drafting=None), {}, {"gpus": [GPU(120, vram)]}, lambda fam: {})
            ik = next(m for m in seen["spec"]["models"] if m["id"] == "ik2")
            self.assertEqual([(q["id"], q["note"]) for q in ik["quants"]],
                             [("Gyro-S", None), ("UD-IQ1_S", None), ("UD-IQ1_M", None), ("Gyro-M", None),
                          ("UD-IQ2_XXS", None), ("UD-Q2_K_XL", None),
                      ("UD-IQ3_XXS", None), ("UD-Q3_K_XL", None), ("UD-IQ4_XS", None),
                              ("UD-Q4_K_M", None), ("UD-Q4_K_XL", "recommended"), ("UD-Q5_K_M", "not tried")])
            self.assertEqual(ik["quant"], 10)
            self.assertEqual([c["label"] for c in ik["contexts"]][-3:], ["256K", "512K", "1M"])
            for c in ik["contexts"]:
                past = c["value"] > limit
                self.assertEqual(bool(c["about"]), past, (vram, c["label"]))
                if past:
                    self.assertIn(f"about {fits}", c["about"])
                    self.assertIsNone(c["note"])

    def test_not_downloaded(self):
        offline = types.ModuleType("hf_quant")
        offline.manifest = Mock(side_effect=OSError("no network"))
        mantissa._inkling_forms.clear()
        with patch.object(mantissa, "offer_download", return_value=False) as offer, \
                patch.dict(sys.modules, {"hf_quant": offline}):
            cfg_path, _ = self.run_setup([GPU(120, 8.0)], have_model=False)
        self.assertIsNone(cfg_path)
        what, d, files, m = offer.call_args[0][1:5]
        self.assertEqual((what, files[0].name, m["repo"], m["file"]), ("Inkling 2 Mini UD-Q4_K_XL (18 GB)", mantissa.INKLING_FILE,
                                                                       "unsloth/Inkling-2-Mini-GGUF", mantissa.INKLING_FILE))
        self.assertEqual(mantissa.file_url(m, mantissa.INKLING_FILE),
                         "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_XL.gguf")


class Engine(unittest.TestCase):
    """Inkling's and Gemma 4's engines: the prebuilt ones (Mantissa for Windows), else compiled as Qwen's is - their
    CMake target, recorded in the stamp's targets; an update compiles the one a config runs."""

    def test_compiled_where_none_came_with_mantissa(self):
        calls = []
        with patch.object(mantissa, "prebuilt", return_value={}), \
                patch.object(mantissa, "tools_step", return_value=Path("llama")), \
                patch.object(mantissa, "build_step", lambda a, pc, llama, target: calls.append((llama, target))), \
                patch.object(mantissa, "ok"):
            mantissa.engine_step(args(), {"gpus": []}, "mantissa-ik2", {"name": "RTX"})
            mantissa.engine_step(args(), {"gpus": []}, "mantissa-gemma4", {"name": "RTX"})
        self.assertEqual(calls, [(Path("llama"), "mantissa-ik2"), (Path("llama"), "mantissa-gemma4")])
        self.assertEqual((mantissa.exe_for_target("mantissa-ik2"), mantissa.exe_for_target("mantissa-gemma4")),
                         (mantissa.IK2_EXE, mantissa.GEMMA4_EXE))

    def test_prebuilt_without_it(self):
        with patch.object(mantissa, "prebuilt", return_value={"prebuilt": True, "archs": [86]}), \
                patch.object(mantissa, "IK2_EXE", Path("/nowhere/mantissa-ik2")), patch.object(mantissa, "step"), \
                patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
            with self.assertRaises(SystemExit):
                mantissa.build_step(args(), {"archs": [86]}, Path("llama"), "mantissa-ik2")
        self.assertIn("without the engine mantissa-ik2", fail.call_args[0][0])

    def test_an_update_compiles_the_configs_engine(self):
        got = []
        with patch.object(mantissa, "read_json", return_value={"src": "old", "archs": [86], "nvcc": __file__,
                                                               "llama": str(Path(__file__).parent),
                                                               "targets": ["mantissa", "mantissa-ik2"]}), \
                patch.object(mantissa.S, "source_hash", return_value="new"), \
                patch.object(mantissa, "compile_engine", lambda *x, **k: got.append(k["target"])), \
                patch.object(mantissa, "say"), patch.object(Path, "exists", lambda p: True):
            mantissa.refresh_engine({"exe": str(mantissa.IK2_EXE), "gpu": [0]})
        self.assertEqual(got, ["mantissa-ik2"])


class Banner(unittest.TestCase):
    """The first line names the model it is about: the config's for --bench, the one asked for by a setup."""

    def test_named(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        cfg = d / "mantissa-gemma-4-26b-a4b.json"
        cfg.write_text(json.dumps({"exe": "build/mantissa-gemma4", "installer": {"family": "gemma4"}}))
        with patch.object(mantissa, "IK2_EXE", Path(__file__)):
            self.assertEqual(mantissa.banner_model(args(config=cfg, setup=False)), "Gemma 4 26B-A4B")
            self.assertEqual(mantissa.banner_model(args(config=None, setup=False, inkling_quant="UD-IQ1_S")),
                             "Inkling 2 Mini")
            self.assertEqual(mantissa.banner_model(args(config=None, setup=True, qwen_quant="qwen4-35b")),
                             "Qwen4-35B-A3B")
            with patch.object(mantissa, "configs", return_value=[]):
                self.assertEqual(mantissa.banner_model(args(config=None, setup=True)), "your model")


def fake_hf(check_ok=True, split=False, calls=None, problem="no GPU expert kernel for Q4_K"):
    """tools/hf_quant.py as Hugging Face would answer it for unsloth's Inkling 2 Mini repo (no network)."""
    hf = types.ModuleType("hf_quant")
    sizes = {"UD-IQ1_S": 7764293056, "UD-Q2_K_XL": 9138716608, "UD-Q5_K_M": 19960000000, "UD-IQ4_XS": 15733756512,
             "UD-Q4_K_XL": 17629760736, "UD-Q8_K_XL": 22867452896}
    names = {q: f"Inkling-2-Mini-{q}.gguf" for q in sizes}
    hf.commit = lambda repo, revision="main", opener=None: "c0ffee"
    hf.tree = lambda repo, sha, opener=None: [{"path": n, "size": sizes[q], "sha256": "ab" * 32} for q, n in names.items()]
    hf.quants = lambda files, repo=None: {f["path"][len("Inkling-2-Mini-"):-5]: [f] for f in sorted(files, key=lambda f: f["size"])}

    def manifest(repo, quant, revision="main", opener=None, look=True):
        (calls if calls is not None else []).append((repo, quant, look))
        files = {names[quant]: [sizes[quant], "cd" * 32]}
        if split:
            files = {f"{quant}-0000{i}-of-00002.gguf": [1, "ef" * 32] for i in (1, 2)}
        m = {"repo": repo, "revision": "c0ffee", "folder": "", "files": files}
        if look:
            m["check"] = {"ok": check_ok, "problems": [] if check_ok else [problem], "types": {"IQ4_XS": 1, "Q6_K": 1}}
        return m
    hf.manifest = manifest
    return hf


class Another(unittest.TestCase):
    """Any other of unsloth's Inkling 2 Mini files: read from Hugging Face, its header checked first."""

    def setUp(self):
        for d in (mantissa.INKLING_FOUND, mantissa._inkling_forms):
            d.clear()
            self.addCleanup(d.clear)

    def quiet(self):
        return patch.multiple(mantissa, say=lambda *a, **k: None, ok=lambda *a, **k: None)

    def test_gyro(self):
        """AgentionAI's files: their repository at one commit, bytes and sha256 without asking Hugging Face, their maker
        named on the Models page."""
        sys.path.insert(0, str(ROOT / "serve"))
        import model_pull
        self.assertEqual(mantissa.inkling_quant_of("inkling-2-mini-gyro-s"), "Gyro-S")
        for q in mantissa.INKLING_GYRO:
            f = mantissa.inkling_form(q)
            self.assertEqual(f["repo"], "agentionai/Inkling-2-Mini-Gyro-GGUF")
            self.assertRegex(f["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual(list(f["files"]), [mantissa.INKLING_QUANTS[q][0]])
            self.assertAlmostEqual(sum(f["files"].values()) / 1e9, mantissa.INKLING_QUANTS[q][1], 2)
            self.assertEqual(model_pull.INKLING_OTHER[mantissa.inkling_id(q)], (q, mantissa.INKLING_QUANTS[q][1]))
        with patch.object(model_pull, "inkling_offered", return_value=True):
            rows = {r["id"]: r for r in model_pull.catalog(ROOT, ccs=[86], other_sizes={})}
        self.assertEqual((rows["inkling-2-mini-gyro-m"]["quant"], rows["inkling-2-mini-gyro-m"]["by"]),
                         ("AgentionAI Gyro-M", "AgentionAI"))

    def test_by_flag(self):
        calls = []
        with patch.dict(sys.modules, {"hf_quant": fake_hf(calls=calls)}), self.quiet():
            self.assertEqual(mantissa.inkling_quant(args(inkling_quant="q5_k_m"), {}), "UD-Q5_K_M")
            self.assertEqual(mantissa.inkling_quant(args(inkling_quant="ud-iq4_xs"), {}), "UD-IQ4_XS")   # (listed)
            form = mantissa.inkling_form("UD-Q5_K_M")
        self.assertEqual(calls, [("unsloth/Inkling-2-Mini-GGUF", "UD-Q5_K_M", True)])
        self.assertEqual(mantissa.inkling_files("UD-Q5_K_M")[:2], ("Inkling-2-Mini-UD-Q5_K_M.gguf", 19.96))
        self.assertEqual((form["revision"], form["files"], form["sha256"]),
                         ("c0ffee", {"Inkling-2-Mini-UD-Q5_K_M.gguf": 19960000000},
                          {"Inkling-2-Mini-UD-Q5_K_M.gguf": "cd" * 32}))

    def test_by_model_id(self):
        a = args(model="inkling-2-mini-q8_k_xl")
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual((a.family, a.inkling_quant), ("ik2", "Q8_K_XL"))
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), self.quiet():
            self.assertEqual(mantissa.inkling_quant(a, {}), "UD-Q8_K_XL")
        self.assertIn("give one of them", mantissa.model_option(args(model="inkling-2-mini-q8_k_xl", inkling_quant="Q8_0")))

    def test_refused(self):
        for hf, said in ((fake_hf(check_ok=False), "no GPU expert kernel for Q4_K"), (fake_hf(split=True), "split in 2"),
                         (fake_hf(), "has no file")):
            with self.subTest(said=said), patch.dict(sys.modules, {"hf_quant": hf}), self.quiet(), \
                    patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
                with self.assertRaises(SystemExit):
                    mantissa.inkling_quant(args(inkling_quant="UD-Q8_K_XL" if said != "has no file" else "TQ1_0"), {})
                self.assertIn(said, fail.call_args[0][0])
        self.assertEqual(mantissa.INKLING_FOUND, {})

    def test_from_the_menu(self):
        asked = []

        def choose(question, intro, options, default, yes, outro=()):
            asked.append((question, [o[0] for o in options], default))
            return len(options) - 1 if question == "Which file?" else 0     # Another file ..., then the smallest

        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), self.quiet(), patch.object(mantissa, "choose", choose):
            self.assertEqual(mantissa.inkling_quant(args(), {}), "UD-Q5_K_M")
        self.assertEqual(asked[0][1][-2:], ["UD-Q4_K_XL  17.6 GB", "Another file ..."])
        self.assertEqual(asked[0][2], 10)
        self.assertEqual(asked[1][:2], ("Which other file?", ["UD-Q5_K_M  20.0 GB", "UD-Q8_K_XL  22.9 GB"]))
        asked.clear()                                   # (a setup again of such a file: offered again, first)
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), self.quiet(), \
                patch.object(mantissa, "choose", lambda q, i, o, d, y, outro=(): asked.append(([x[0] for x in o], d)) or d):
            self.assertEqual(mantissa.inkling_quant(args(), {"installer": {"quant": "UD-Q5_K_M"}}), "UD-Q5_K_M")
        self.assertEqual(asked[0][0][asked[0][1]], "UD-Q5_K_M")

    def test_its_config_names_it(self):
        cfg = {}
        with patch.object(mantissa, "ROOT", Path(tempfile.mkdtemp())), patch.object(mantissa, "ok"), \
                patch.object(mantissa, "step"), patch.object(mantissa, "write_run_script", lambda p, port: p):
            p = mantissa.write_config_inkling(args(), {"index": 0}, Path("m.gguf"), Path("tok"), 65536, Path("models"),
                                              Path("models/Inkling-2-Mini"), "UD-IQ4_XS")
            cfg = json.loads(p.read_text())
        self.assertEqual(cfg["installer"]["quant"], "UD-IQ4_XS")

    def test_a_config_a_quant(self):
        """A second quant is set up beside the first, not in its place."""
        d = Path(tempfile.mkdtemp())
        with patch.object(mantissa, "ROOT", d), patch.object(mantissa, "ok"), patch.object(mantissa, "step"), \
                patch.object(mantissa, "write_run_script", lambda p, port: p):
            names = [mantissa.write_config_inkling(args(), {"index": 0}, Path("m.gguf"), Path("tok"), 65536, Path("models"),
                                                   Path("models/Inkling-2-Mini"), q).name
                     for q in ("UD-Q4_K_XL", "Gyro-S", "Gyro-S", "UD-Q4_K_XL")]
        self.assertEqual(names, ["mantissa-inkling-2-mini.json", "mantissa-inkling-2-mini-gyro-s.json"] +
                         ["mantissa-inkling-2-mini-gyro-s.json", "mantissa-inkling-2-mini.json"])

    def test_another_quant_starts_without_the_first_ones_tuning(self):
        d = Path(tempfile.mkdtemp())
        first = {"args": ["--model", "m.gguf", "--cpu-threads", "0", "--chunk", "512"],
                 "installer": {"family": "gemma4", "quant": "UD-Q2_K_XL", "tuned": {"settings": {"--cpu-threads": "0"}}}}
        (d / "mantissa-gemma-4-26b-a4b.json").write_text(json.dumps(first))
        with patch.object(mantissa, "ROOT", d):
            _, same = mantissa.quant_config("mantissa-gemma-4-26b-a4b", "UD-Q2_K_XL")
            _, other = mantissa.quant_config("mantissa-gemma-4-26b-a4b", "UD-Q6_K")
        self.assertEqual(same["args"], first["args"])
        self.assertEqual(other["args"], ["--model", "m.gguf", "--chunk", "512"])


if __name__ == "__main__":
    unittest.main()
