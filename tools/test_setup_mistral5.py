"""tools/test_setup_mistral5.py - Mistral 5 Nano in the setup (where its engine is there: build/mantissa-nemochonk):
--model names it or one of unsloth's files, the card it runs on, the file (or its two parts) found or downloaded, its
tokenizer, and its config - mantissa-nemochonk with --model, --max-context and --mtp, Mistral's sampling, its env; the
Models page's catalog lists it, and its Drafting switches --mtp.  No GPU, no network.

    python -m unittest tools.test_setup_mistral5 -v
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
import mantissa_quants as Q  # noqa: E402
from serve import model_pull, models  # noqa: E402

GPU = lambda arch, gb, i=0: {"index": i, "name": f"RTX {arch}", "vram_gb": gb, "arch": str(arch)}  # noqa: E731


def args(**kw):
    base = dict(model=None, qwen_quant=None, family=None, yes=True, context=None, models_dir=None, model_dir=None,
                no_search=True, download_model=False, port=None, host=None, api_key=None, env=[], no_vision=True)
    return types.SimpleNamespace(**{**base, **kw})


class Choice(unittest.TestCase):
    def test_model_option(self):
        for name, quant in {"mistral-5-nano": "Gyro-S", "Mistral5": "Gyro-S", "nemochonk": "Gyro-S",
                            "mistral-5-nano-gyro-s": "Gyro-S", "mistral-5-nano-iq2_xxs": "UD-IQ2_XXS"}.items():
            a = args(model=name)
            self.assertIsNone(mantissa.model_option(a))
            self.assertEqual((a.family, a.mistral5_quant), ("mistral5", quant))
        a = args(model="mistral-5-nano-q4_k_xl")
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual((a.family, a.mistral5_quant), ("mistral5", "UD-Q4_K_XL"))
        self.assertIn("give one of them", mantissa.model_option(args(model="mistral5", qwen_quant="qwen4-35b")))

    def test_the_files(self):
        self.assertEqual(mantissa.mistral5_parts("UD-IQ2_XXS"), ["NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"])
        self.assertEqual(mantissa.mistral5_parts("UD-Q8_K_XL"),
                         ["NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
                          "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf"])
        self.assertEqual(set(model_pull.MISTRAL5_OTHER),
                         {mantissa.mistral5_id(q) for q in mantissa.MISTRAL5_QUANTS if q != mantissa.MISTRAL5_QUANT})

    def test_gyro(self):
        """AgentionAI's files: their repository at one commit, bytes and sha256 without asking Hugging Face, their maker
        named on the Models page."""
        self.assertEqual(mantissa.mistral5_quant_of("mistral-5-nano-gyro-s"), "Gyro-S")
        for q in mantissa.MISTRAL5_GYRO:
            f = mantissa.mistral5_form(q)
            self.assertEqual(f["repo"], "agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF")
            self.assertRegex(f["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual(list(f["files"]), mantissa.mistral5_parts(q))
            self.assertAlmostEqual(sum(f["files"].values()) / 1e9, mantissa.MISTRAL5_QUANTS[q][1], 2)
            ident = mantissa.mistral5_id(q)
            self.assertEqual(model_pull.MISTRAL5_OTHER.get(ident, (model_pull.MISTRAL5[2], model_pull.MODEL_GB[ident])),
                             (q, mantissa.MISTRAL5_QUANTS[q][1]))
            self.assertIn(f"AgentionAI {q}", mantissa.Q.shown("mistral5", q))
        with patch.object(model_pull, "mistral5_offered", return_value=True):
            rows = {r["id"]: r for r in model_pull.catalog(ROOT, ccs=[86], other_sizes={})}
        self.assertEqual((rows["mistral-5-nano"]["quant"], rows["mistral-5-nano-q2_k_xl"]["quant"]),
                         ("AgentionAI Gyro-S", "unsloth UD-Q2_K_XL"))
        self.assertEqual(models.gguf_quant("NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf"), "Gyro-M-Fast")

    def test_ista(self):
        """ISTA-DASLab's file: its own repository at one commit, its bytes and sha256, its maker named on the page and in
        a config's label; the default is another."""
        self.assertEqual(tuple(mantissa.MISTRAL5_GSQ), Q.MISTRAL5_GSQ)
        for q in Q.MISTRAL5_GSQ:                         # (three of them: the same types, not run)
            f = mantissa.mistral5_form(q)
            self.assertEqual(list(f["files"]), [f"NemoChonk-Nano-95B-A7B-Preview-{q}.gguf"])
            self.assertAlmostEqual(sum(f["files"].values()) / 1e9, mantissa.MISTRAL5_QUANTS[q][1], 2)
            self.assertEqual(("mistral5", q) in Q.NOT_TESTED, q not in ("GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ3_XXS"))
        q, ident = "GSQ-RCO-IQ2_XXS", "mistral-5-nano-gsq-rco-iq2_xxs"
        a = args(model=ident)
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual((a.family, a.mistral5_quant, mantissa.mistral5_id(q)), ("mistral5", q, ident))
        f = mantissa.mistral5_form(q)
        name = "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf"
        self.assertEqual((f["repo"], f["files"]),
                         ("ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF", {name: 28141301344}))
        self.assertRegex(f["revision"], r"^[0-9a-f]{40}$")
        self.assertRegex(f["sha256"][name], r"^[0-9a-f]{64}$")
        self.assertIn("ISTA-DASLab's", f["about"])
        self.assertEqual(model_pull.MISTRAL5_OTHER[ident], (q, mantissa.MISTRAL5_QUANTS[q][1]))
        self.assertAlmostEqual(f["files"][name] / 1e9, mantissa.MISTRAL5_QUANTS[q][1], 2)
        with patch.object(model_pull, "mistral5_offered", return_value=True):
            row = next(r for r in model_pull.catalog(ROOT, ccs=[86], other_sizes={}) if r["id"] == ident)
        self.assertEqual((row["quant"], row["by"], row["key"], row["group"]), (f"ISTA-DASLab {q}", "ISTA-DASLab", q, "other"))
        self.assertEqual(Q.shown("mistral5", q), f"Mistral-5-Nano · ISTA-DASLab {q}")
        self.assertEqual(mantissa.MISTRAL5_QUANT, "Gyro-S")

    def test_the_card(self):
        self.assertIsNone(mantissa.mistral5_gpu({"gpus": [GPU(61, 8.0)]}))
        self.assertEqual(mantissa.mistral5_gpu({"gpus": [GPU(75, 8.0), GPU(89, 24.0, 1)]})["index"], 1)


class SetUp(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "build").mkdir()
        self.exe = self.d / "build" / "mantissa-nemochonk.exe"
        self.exe.write_bytes(b"x")

    def run_setup(self, model="mistral-5-nano", file=None, quant="Gyro-S"):
        offered = []

        def offer(a, what, d, shards, m=None, extra_gb=0, addon=False):
            offered.append((what, [s.name for s in shards], m.get("folder")))
            for s in shards:
                s.parent.mkdir(parents=True, exist_ok=True)
                s.write_bytes(b"g")
            return True

        def extract(gguf, out, template=None):
            (Path(out) / "tokenizer").mkdir(parents=True)
            (Path(out) / "tokenizer" / "vocab.json").write_text("{}")

        st = types.ModuleType("strata_tokenizer")
        st.extract = extract
        form = lambda q: {"folder": q if len(mantissa.mistral5_parts(q)) > 1 else ""}   # noqa: E731
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "BUILD", self.d / "build"), \
                patch.object(mantissa, "MISTRAL5_EXE", self.exe), \
                patch.object(mantissa, "check_pc", return_value={"gpus": [GPU(120, 8.0)]}), \
                patch.object(mantissa, "mistral5_whole", lambda p: p.is_file()), \
                patch.object(mantissa.MI, "whole_gguf", lambda p, *x: None if Path(p).is_file() else "missing"), \
                patch.object(mantissa, "mistral5_form", form), \
                patch.object(mantissa, "mistral5_root_form", lambda n, about, gb: {"folder": ""}), \
                patch.object(mantissa, "offer_download", offer), \
                patch.object(mantissa, "write_run_script", lambda p, port: self.d / "run.bat"), \
                patch.object(mantissa, "engine_step"), patch.object(mantissa, "configs", return_value=[]), \
                patch.dict(sys.modules, {"strata_tokenizer": st}), \
                patch.object(mantissa, "step"), patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
            a = args(models_dir=str(self.d / "models"), model=model)
            self.assertIsNone(mantissa.model_option(a))
            if file:                                   # (as the setup's card and --add-model give it)
                mantissa.add_model_route(a, {"family": "mistral5", "listed": quant, "path": str(file)})
            cfg = mantissa.set_up(a, {})
        return cfg, offered

    def test_a_setup(self):
        cfg_path, offered = self.run_setup()
        self.assertEqual(cfg_path.name, "mantissa-mistral-5-nano-gyro-s.json")
        d = self.d / "models" / mantissa.MISTRAL5_DIR
        self.assertEqual([o[1] for o in offered], [["NemoChonk-Nano-95B-A7B-Gyro-S.gguf"],
                                                   [mantissa.MISTRAL5_MTP]])
        cfg = json.loads(cfg_path.read_text())
        self.assertEqual(cfg["exe"], str(self.exe))
        self.assertEqual(cfg["args"], ["--model", str(d / "NemoChonk-Nano-95B-A7B-Gyro-S.gguf"),
                                       "--max-context", "65536", "--mtp", str(d / mantissa.MISTRAL5_MTP)])
        self.assertEqual(cfg["tokenizer"], str(d / "mistral5" / "tokenizer"))
        self.assertEqual(cfg["env"], mantissa.MISTRAL5_ENV)
        self.assertEqual((cfg["model_name"], cfg["installer"]["family"], cfg["installer"]["quant"]),
                         ("mistral-5-nano", "mistral5", "Gyro-S"))
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]), ({"temperature": 0.7, "top_p": 0.95}, "low"))
        self.assertEqual((Q.family_of(cfg), Q.config_key(cfg)), ("mistral5", "Gyro-S"))
        self.assertEqual(models.quant_label(cfg, cfg_path), "AgentionAI Gyro-S")
        # Drafting off on the Models page keeps the head's file, and on again puts it back
        off = models.apply(cfg, {"draft": "none"})
        self.assertNotIn("--mtp", off["args"])
        self.assertEqual(models.settings_of(off)["draft"], "none")
        self.assertEqual(models.apply(off, {"draft": "mtp"})["args"], cfg["args"])
        with self.assertRaises(ValueError):
            models.apply(cfg, {"cache_gb": 4})        # (not a flag mantissa-nemochonk takes)

    def test_a_file_of_the_list_on_this_pc_is_used_where_it_is(self):
        mine = self.d / "Downloads" / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
        mine.parent.mkdir()
        mine.write_bytes(b"g")
        with patch.dict(mantissa.MISTRAL5_QUANTS, {"UD-IQ2_XXS": (mine.name, 1e-9, "")}):
            cfg_path, offered = self.run_setup("mistral-5-nano-iq2_xxs", mine, "UD-IQ2_XXS")
            self.assertEqual([o[1] for o in offered], [[mantissa.MISTRAL5_MTP]])       # (its drafter only)
            args = json.loads(cfg_path.read_text())["args"]
            self.assertEqual(args[:2], ["--model", str(mine)])
            self.assertEqual(json.loads(self.run_setup("mistral-5-nano-iq2_xxs")[0].read_text())["args"], args)   # (set up again: still there)

    def test_set_up_again(self):
        # what the setup wrote before (a pass of 2048, 8 or 12 threads on every CPU) goes; a value of the user's stays
        cfg_path, _ = self.run_setup()
        cfg = json.loads(cfg_path.read_text())
        for old, now in (("2048", mantissa.MISTRAL5_ENV["NEMO_BATCH"]), ("4096", "4096")):
            cfg["env"] = {**mantissa.MISTRAL5_ENV, "NEMO_BATCH": old, "NEMO_CPU_THREADS": "6"}
            cfg_path.write_text(json.dumps(cfg))
            shutil.rmtree(self.d / "models")
            env = json.loads(self.run_setup()[0].read_text())["env"]
            self.assertEqual((env["NEMO_BATCH"], env["NEMO_CPU_THREADS"]), (now, "6"))
        for old in ("8", "12"):
            cfg["env"] = {**mantissa.MISTRAL5_ENV, "NEMO_CPU_THREADS": old}
            cfg["args"] = [*cfg["args"][:4], "--cpu-threads", "5"]      # (Tune for this PC's: kept)
            cfg_path.write_text(json.dumps(cfg))
            shutil.rmtree(self.d / "models")
            again = json.loads(self.run_setup()[0].read_text())
            self.assertEqual(again["env"], mantissa.MISTRAL5_ENV)
            self.assertEqual(again["args"][4:6], ["--cpu-threads", "5"])

    def test_a_pc_too_small_is_told_before_the_download(self):
        with patch.object(mantissa, "mem_gb", return_value=(15.7, 10.0)), patch.object(mantissa.PF, "drive_kind", return_value="hdd"), \
                patch.object(mantissa, "warn") as warn:
            self.run_setup()
        self.assertIn("Much slower on this PC: it needs 32 GB of RAM, or an NVMe SSD.", [c.args[0] for c in warn.call_args_list])

    def test_ista_beside_the_default(self):
        """A config of its own beside the default's, with the MTP head and the tokenizer they share."""
        first, _ = self.run_setup()
        cfg_path, offered = self.run_setup("mistral-5-nano-gsq-rco-iq2_xxs")
        self.assertEqual(cfg_path.name, "mantissa-mistral-5-nano-gsq-rco-iq2_xxs.json")
        d = self.d / "models" / mantissa.MISTRAL5_DIR
        self.assertEqual([o[1] for o in offered], [["NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf"]])
        cfg, was = json.loads(cfg_path.read_text()), json.loads(first.read_text())
        self.assertEqual(cfg["args"], ["--model", str(d / offered[0][1][0]), *was["args"][2:]])
        self.assertIn(str(d / mantissa.MISTRAL5_MTP), cfg["args"])
        self.assertEqual({k: cfg[k] for k in ("tokenizer", "env", "sampling")}, {k: was[k] for k in ("tokenizer", "env", "sampling")})
        self.assertEqual(models.quant_label(cfg, cfg_path), "ISTA-DASLab GSQ-RCO-IQ2_XXS")

    def test_what_was_set_up_before_the_default_changed(self):
        """UD-IQ2_XXS set up by 2.2.1 or before, in the config without a quant in its name: the new default gets a config
        of its own and leaves it as it is, and its own setup finds it again."""
        old, _ = self.run_setup("mistral-5-nano-iq2_xxs")
        self.assertEqual(old.name, "mantissa-mistral-5-nano.json")
        was = old.read_text()
        self.assertIn("UD-IQ2_XXS.gguf", was)
        self.assertNotEqual(self.run_setup()[0], old)
        self.assertEqual(old.read_text(), was)

    def test_a_file_in_two_parts(self):
        cfg_path, offered = self.run_setup("mistral-5-nano-q4_k_xl")
        self.assertEqual(cfg_path.name, "mantissa-mistral-5-nano-q4_k_xl.json")
        self.assertEqual(offered[0][1], ["NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
                                         "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"])
        cfg = json.loads(cfg_path.read_text())
        first = self.d / "models" / mantissa.MISTRAL5_DIR / "UD-Q4_K_XL" / offered[0][1][0]
        self.assertEqual(cfg["args"][:2], ["--model", str(first)])


class Catalog(unittest.TestCase):
    def test_listed_where_its_engine_is(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(model_pull, "MISTRAL5_EXE", Path(__file__)), \
                patch.object(model_pull, "GEMMA4_EXE", Path(tmp) / "none"), \
                patch.object(model_pull, "IK2_EXE", Path(tmp) / "none"):
            got = [m for m in model_pull.catalog(Path(tmp), ccs=[120], other_sizes={}) if m["family"] == "mistral5"]
            self.assertEqual([(m["id"], m["group"], m["quant"]) for m in got][:2],
                             [("mistral-5-nano", "model", "AgentionAI Gyro-S"),
                              ("mistral-5-nano-iq2_xxs", "other", "unsloth UD-IQ2_XXS")])
            self.assertEqual(len(got), 13)
            self.assertEqual([m for m in model_pull.catalog(Path(tmp), ccs=[61], other_sizes={})
                              if m["family"] == "mistral5"], [])
        with tempfile.TemporaryDirectory() as tmp, patch.object(model_pull, "MISTRAL5_EXE", Path(tmp) / "none"):
            self.assertEqual([m for m in model_pull.catalog(Path(tmp), ccs=[120], other_sizes={})
                              if m["family"] == "mistral5"], [])


if __name__ == "__main__":
    unittest.main()
