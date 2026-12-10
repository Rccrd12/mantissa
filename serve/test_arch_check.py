"""serve/test_arch_check.py - the first-load check of a MoE whose architecture the engine was not checked on
(serve/arch_check.py): the engine's INFO arch_checked=0 makes the server score a fixed text (PPL), keep the verdict beside
the config, serve a model that passes and refuse one that fails; mantissa-gemma4 gets --arch-untested from the server.

    python -m unittest serve.test_arch_check -v
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import arch_check  # noqa: E402
from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine, engine_args  # noqa: E402
import serve.server as srv  # noqa: E402
from serve.test_multi import script_exe  # noqa: E402

# an engine that loads a model of architecture FAKE_ARCH (checked or not: FAKE_CHECKED), answers PPL with FAKE_PPL and
# counts the PPL lines it got in FAKE_COUNT
ENGINE = r'''#!/usr/bin/env python3
import os, sys
if "--help" in sys.argv:
    print("mantissa-gemma4 --model M.gguf [--arch-untested (INFO arch_checked=0: PPL SKIP IDS)]")
    sys.exit(0)
def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()
out("INFO engine=gemma4 engine_kind=gemma4 arch=%s arch_checked=%s" % (os.environ["FAKE_ARCH"], os.environ["FAKE_CHECKED"]))
out("READY 4096 stop")
for line in sys.stdin:
    f = line.split()
    if not f:
        continue
    if f[0] == "QUIT":
        break
    if f[0] == "PPL":
        with open(os.environ["FAKE_COUNT"], "a") as c:
            c.write("%s %d\n" % (f[1], len(f[2].split(","))))
        out(os.environ["FAKE_PPL"])
'''


class Pieces(unittest.TestCase):
    def test_parse(self):
        ppl, top1, n = arch_check.parse("PPL 1.609438 240 480")
        self.assertAlmostEqual(ppl, 5.0, places=3)
        self.assertEqual((top1, n), (0.5, 480))
        with self.assertRaises(ValueError):
            arch_check.parse("PPL 1.0 0 0")
        with self.assertRaises(ValueError):
            arch_check.parse("ERR something")

    def test_thresholds(self):
        self.assertTrue(arch_check.passes(8.0, 0.5))
        self.assertFalse(arch_check.passes(900.0, 0.5))       # a piece read wrong: the text is a surprise to it
        self.assertFalse(arch_check.passes(20.0, 0.05))
        self.assertFalse(arch_check.passes(float("inf"), 0.5))
        self.assertFalse(arch_check.passes(float("nan"), 0.5))

    def test_the_text(self):
        t = arch_check.text()
        self.assertGreater(len(t), 1500)                       # (~500 tokens: enough to tell, a few seconds to run)
        self.assertIn("def fibonacci", t)
        self.assertIn("Roma", t)

    def test_model_of(self):
        self.assertEqual(arch_check.model_of(["--model", "m.gguf", "--serve"]), "m.gguf")
        self.assertEqual(arch_check.model_of(["-m", "x.gguf"]), "x.gguf")
        self.assertEqual(arch_check.model_of(["--serve"]), "")

    def test_bos_first(self):
        class Tok(ByteTokenizer):
            special_ids = {"bos": 7}
        self.assertEqual(arch_check.encode(Tok(), "ab")[0], 7)
        self.assertEqual(arch_check.encode(ByteTokenizer(), "ab"), ByteTokenizer().encode("ab"))


class EngineArgs(unittest.TestCase):
    def setUp(self):
        self.old = srv.engine_help
        srv.engine_help = lambda exe: "[--arch-untested (INFO arch_checked=0)]"

    def tearDown(self):
        srv.engine_help = self.old

    def test_the_moe_engine_loads_any_architecture(self):
        args = engine_args({"exe": "bin/mantissa-gemma4", "args": ["--model", "m.gguf"]})
        self.assertIn("--arch-untested", args)
        self.assertEqual(engine_args({"exe": "bin/mantissa-gemma4", "args": ["--arch-untested"]}).count(
            "--arch-untested"), 1)

    def test_not_an_engine_that_cannot_check(self):
        srv.engine_help = lambda exe: "[--arch-untested]"      # (one from before the check: it would run unchecked)
        self.assertNotIn("--arch-untested", engine_args({"exe": "bin/mantissa-gemma4", "args": []}))

    def test_not_the_other_engines(self):
        self.assertNotIn("--arch-untested", engine_args({"exe": "bin/mantissa", "args": []}))


class FirstLoad(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="mantissa-arch-check-"))
        self.script = self.dir / "fake-gemma4-engine.py"
        self.script.write_text(ENGINE)
        self.script.chmod(0o755)
        self.model = self.dir / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.config = self.dir / "bailing.json"
        self.count = self.dir / "ppl-count.txt"
        self.env = dict(os.environ, FAKE_ARCH="bailingmoe2", FAKE_CHECKED="0", FAKE_PPL="PPL 1.609438 240 480",
                        FAKE_COUNT=str(self.count))
        self.engines = []

    def tearDown(self):
        for e in self.engines:
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass
        shutil.rmtree(self.dir, ignore_errors=True)

    def service(self, **env) -> Service:
        engine = StrataEngine(script_exe(self.script), ["--model", str(self.model)], env={**self.env, **env})
        self.engines.append(engine)
        svc = Service(engine, ByteTokenizer(), ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        svc.arch_check = arch_check.Check(str(self.model), str(self.script), str(self.config))
        return svc

    def ppl_lines(self) -> list[str]:
        return self.count.read_text().splitlines() if self.count.exists() else []

    def test_a_model_that_passes_is_served_and_checked_once(self):
        svc = self.service()
        svc.check_arch()
        self.assertTrue(svc.engine.alive())
        self.assertIsNone(svc.arch_refused)
        lines = self.ppl_lines()
        self.assertEqual(len(lines), 1)
        skip, n = map(int, lines[0].split())
        self.assertEqual(skip, arch_check.SKIP)
        self.assertGreater(n, skip + 100)
        kept = json.loads(arch_check.cache_path(self.config).read_text())
        self.assertEqual([v["ok"] for v in kept.values()], [True])
        self.assertEqual(next(iter(kept.values()))["arch"], "bailingmoe2")
        # the next load of the same file with the same engine: the verdict kept, no scoring
        svc2 = self.service()
        svc2.check_arch()
        self.assertEqual(len(self.ppl_lines()), 1)

    def test_a_new_file_is_checked_again(self):
        self.service().check_arch()
        self.model.write_bytes(b"GGUF, another download")
        self.service().check_arch()
        self.assertEqual(len(self.ppl_lines()), 2)
        self.assertEqual(len(json.loads(arch_check.cache_path(self.config).read_text())), 1)   # (only the new one kept)

    def test_a_model_that_fails_is_refused(self):
        svc = self.service(FAKE_PPL="PPL 7.5 3 480")              # perplexity ~1800: a piece read wrong
        with self.assertRaises(arch_check.ArchRefused) as cm:
            svc.check_arch()
        self.assertEqual(str(cm.exception), arch_check.REFUSED)
        self.assertFalse(svc.engine.alive())
        # every later request gets the same message, and the engine is not started again for it
        with self.assertRaises(arch_check.ArchRefused):
            svc.ensure_engine()
        self.assertFalse(svc.engine.alive())
        # the next start knows at once
        svc2 = self.service(FAKE_PPL="PPL 1.0 400 480")
        with self.assertRaises(arch_check.ArchRefused):
            svc2.check_arch()
        self.assertEqual(len(self.ppl_lines()), 1)

    def test_a_checked_architecture_is_not_scored(self):
        svc = self.service(FAKE_ARCH="qwen3moe", FAKE_CHECKED="1")
        svc.check_arch()
        self.assertEqual(self.ppl_lines(), [])
        self.assertFalse(arch_check.cache_path(self.config).exists())

    def test_an_engine_that_cannot_score_serves_unchecked(self):
        svc = self.service(FAKE_PPL="ERR unknown command PPL")
        svc.check_arch()                                           # (said in the log, not a refusal)
        self.assertTrue(svc.engine.alive())
        self.assertIsNone(svc.arch_refused)
        self.assertFalse(arch_check.cache_path(self.config).exists())

    def test_the_message(self):
        # the app's text rules (CLAUDE.md): the consequence first, then what to do; no parentheses
        self.assertTrue(arch_check.REFUSED.startswith("Mantissa does not run this model correctly yet"))
        self.assertNotIn("(", arch_check.REFUSED)


if __name__ == "__main__":
    unittest.main()
