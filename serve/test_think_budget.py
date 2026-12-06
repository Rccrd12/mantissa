"""The thinking budget: 0 (no limit) by default (a quant may name its own; a user's value kept) and the dashboard's field
(live + saved)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "serve"), str(ROOT / "tools"), str(ROOT)]
import mantissa_quants as Q  # noqa: E402
import models as M  # noqa: E402
import server  # noqa: E402

QWEN = {"exe": "x/mantissa", "args": ["--pack", "p"], "installer": {"family": "qwen", "qwen_quant": "qwen4-35b"}}
IK2 = {"exe": "x/mantissa-ik2", "args": ["--model", "m.gguf"], "installer": {"family": "ik2"}}


class Default(unittest.TestCase):
    def test_no_limit_and_nothing_written(self):
        for cfg in (QWEN, IK2, {**QWEN, "thinking_budget": 32768}):
            self.assertEqual(Q.default_thinking_budget(cfg), 0)
            self.assertIsNone(Q.thinking_budget_for(cfg))

    def test_a_quants_own_default(self):
        with mock.patch.object(Q, "tier_of", return_value="small"), \
                mock.patch.dict(Q.QUANT_THINK_BUDGET, {("qwen", "small"): 8192}):
            self.assertEqual(Q.default_thinking_budget(QWEN), 8192)
            self.assertEqual(Q.thinking_budget_for(QWEN), 8192)                          # none set
            self.assertEqual(Q.thinking_budget_for({**QWEN, "thinking_budget": 32768}), 8192)   # the old default
            self.assertIsNone(Q.thinking_budget_for({**QWEN, "thinking_budget": 16000}))      # the user's stays
            self.assertIsNone(Q.thinking_budget_for({**QWEN, "thinking_budget": 0}))
            self.assertIsNone(Q.thinking_budget_for({**QWEN, "thinking_budget": 32768,
                                                     "installer": {"thinking_budget_set": True}}))
            self.assertIsNone(Q.thinking_budget_for(IK2))                                # others untouched

    def test_switch_writes_no_budget(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mantissa-x.json"
            p.write_text(json.dumps(QWEN))
            self.assertTrue(M.own_defaults(p))                                   # (its sampling and level)
            self.assertNotIn("thinking_budget", json.loads(p.read_text()))
            self.assertFalse(M.own_defaults(p))


class Field(unittest.TestCase):
    def test_validation(self):
        for ok in (0, 256, 8192, 262144, 8192.0):
            self.assertEqual(Q.check_thinking_budget(ok), int(ok))
        for bad in (1, 255, 262145, -5, 1.5, "8192", True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Q.check_thinking_budget(bad)

    def svc(self, cfg_path, end=5):
        s = object.__new__(server.Service)
        s.think_budget, s.think_end_id, s.config_path = 8192, end, cfg_path
        return s

    def test_apply_live_and_save(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mantissa-x.json"
            p.write_text(json.dumps(QWEN))
            s = self.svc(str(p))
            self.assertEqual(s.think_budget_info(), {"budget": 8192, "supported": True, "saved": True})
            self.assertEqual(s.set_think_budget(2048)["budget"], 2048)
            self.assertEqual(s.think_budget, 2048)                               # live: read per request
            cfg = json.loads(p.read_text())
            self.assertEqual(cfg["thinking_budget"], 2048)
            self.assertTrue(cfg["installer"]["thinking_budget_set"])
            self.assertIsNone(Q.thinking_budget_for({**QWEN, **cfg, "thinking_budget": 32768}))   # a later switch keeps it
            with self.assertRaises(ValueError):
                s.set_think_budget(100)
            self.assertEqual(s.think_budget, 2048)                               # a bad value changes nothing

    def test_unsupported_model(self):
        s = self.svc(None, end=None)
        self.assertFalse(s.think_budget_info()["supported"])
        with self.assertRaises(ValueError):
            s.set_think_budget(1024)


if __name__ == "__main__":
    unittest.main()
