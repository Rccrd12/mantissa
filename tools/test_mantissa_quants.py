"""tools/test_mantissa_quants.py - the models' names (mantissa_quants.py): the model first, then the files - the setup ids
--model takes, the names on screen, each model's own defaults and the config a family is read from.  No GPU, no
network.

    python -m unittest tools.test_mantissa_quants -v
"""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import mantissa  # noqa: E402
import mantissa_quants as Q  # noqa: E402

QWEN_CFG = {"exe": "/m/build/mantissa", "args": ["--pack", "/m/Qwen4-35B-A3B-UD-Q4_K_S/pack"],
            "model_name": "qwen4-35b-a3b",
            "installer": {"family": "qwen", "quant": "Qwen4-35B-A3B-UD-Q4_K_S", "qwen_quant": "qwen4-35b"}}
IK2_CFG = {"exe": "/m/build/mantissa-ik2", "args": ["--model", "/m/Inkling-2/Inkling-2-UD-Q4_K_XL.gguf"],
           "installer": {"family": "ik2", "quant": "UD-Q4_K_XL"}}


def args(**kw):
    base = dict(model=None, qwen_quant=None, model_dir=None, gguf_dir=None, yes=True, check=False, port=None,
                host=None, api_key=None, env=[], no_vision=False)
    base.update(kw)
    return SimpleNamespace(**base)


class ModelDefaults(unittest.TestCase):
    """Each model's own sampling and thinking level, from its developer (MODEL_DEFAULTS): what the setup writes, the
    dashboard's switch writes, and a config without them runs with."""

    def test_the_published_values(self):
        self.assertEqual(Q.MODEL_DEFAULTS["qwen"], ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}, "high"))
        self.assertEqual(Q.MODEL_DEFAULTS["ik2"], ({"temperature": 1.0, "top_p": 1.0}, "auto"))

    def test_by_the_configs_model(self):
        for cfg, fam in ((QWEN_CFG, "qwen"), (IK2_CFG, "ik2"), ({"exe": "/b/mantissa-ik2", "args": []}, "ik2"),
                         ({"exe": "/b/mantissa", "args": ["--pack", "/p"]}, "qwen")):
            s, e = Q.model_defaults(cfg)
            self.assertEqual((s, e), Q.MODEL_DEFAULTS[fam], fam)
            s["temperature"] = 0                                           # (a copy: the table stays)
            self.assertNotEqual(Q.MODEL_DEFAULTS[fam][0]["temperature"], 0)


class Names(unittest.TestCase):
    def test_setup_ids(self):
        for i in Q.QWEN4_IDS:
            self.assertEqual(Q.resolve(i), ("qwen", Q.QWEN4), i)
            self.assertEqual(Q.resolve(i.upper()), ("qwen", Q.QWEN4), i)    # (any case)
        self.assertIsNone(Q.resolve("no-such-model"))
        self.assertIsNone(Q.resolve(""))

    def test_shown_model_first(self):
        self.assertEqual(Q.shown("qwen", Q.QWEN4), "Qwen4-35B-A3B · unsloth UD-Q4_K_S")
        self.assertEqual(Q.shown("qwen", Q.QWEN4, 20.6), "Qwen4-35B-A3B · unsloth UD-Q4_K_S (21 GB)")
        self.assertEqual(Q.shown("qwen"), "Qwen4-35B-A3B")
        self.assertEqual(Q.shown("ik2", "UD-Q4_K_XL"), "Inkling-2 · UD-Q4_K_XL")   # (a GGUF of the user's: its name)

    def test_config_labels_and_names(self):
        self.assertEqual(Q.config_label(QWEN_CFG), "Qwen4-35B-A3B · unsloth UD-Q4_K_S")
        self.assertEqual(Q.config_label(IK2_CFG), "Inkling-2 · UD-Q4_K_XL")
        # Inkling 2 Mini (the setup's model_name): its own name, not Inkling 2's
        self.assertEqual(Q.config_label({**IK2_CFG, "model_name": "inkling-2-mini"}), "Inkling-2-Mini · UD-Q4_K_XL")
        self.assertIsNone(Q.config_label({"exe": "/b/mantissa", "args": []}))          # (hand-written: no label)
        self.assertEqual(Q.config_stem("qwen", Q.QWEN4), "mantissa-qwen4-35b")
        self.assertEqual((Q.family_of(QWEN_CFG), Q.family_of(IK2_CFG)), ("qwen", "ik2"))


class ModelOption(unittest.TestCase):
    """--model as typed -> what the setup reads."""

    def run_opt(self, **kw):
        a = args(**kw)
        return mantissa.model_option(a), a

    def test_ids(self):
        for i in Q.QWEN4_IDS:
            why, a = self.run_opt(model=i)
            self.assertEqual((why, a.qwen_quant), (None, Q.QWEN4), i)
        why, a = self.run_opt()
        self.assertEqual((why, a.qwen_quant), (None, None))

    def test_errors(self):
        why, _ = self.run_opt(model="no-such-model")
        self.assertIn("not a model this setup knows", why)
        self.assertIn("qwen4-35b", why)
        why, _ = self.run_opt(model="qwen4-35b", qwen_quant="other")
        self.assertIn("give one of them", why)
        why, _ = self.run_opt(model="qwen4-35b", qwen_quant="qwen4-35b")   # (the same files twice: fine)
        self.assertIsNone(why)

    def test_command_line(self):
        """The parser takes any name (no fixed choices) and refuses an unknown one with the list."""
        r = subprocess.run([sys.executable, str(Path(mantissa.__file__)), "--model", "no-such-model-zz", "--check"],
                           capture_output=True, text=True, timeout=120, env=dict(mantissa.os.environ, MANTISSA_SH="1"))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("not a model this setup knows", r.stderr)


class MistralConfig(unittest.TestCase):
    def test_saved_record_is_not_a_qwen_quant(self):
        # (the Models page writes an installer record on a save; Mistral 5 Nano's config then read as Qwen4's UD-Q4_K_S)
        for exe in ("C:\\M\\build\\mantissa-nemochonk.exe", "build/mantissa-nemochonk"):
            cfg = {"exe": exe, "installer": {"as_set_up": {"context": 65536}}}
            self.assertIsNone(Q.config_key(cfg))
            self.assertIsNone(Q.config_label(cfg))   # (not "Qwen4-35B-A3B": the page names it by its model_name)
        self.assertEqual(Q.config_key({"exe": "build/mantissa", "installer": {}}), Q.QWEN4.lower())


if __name__ == "__main__":
    unittest.main()
