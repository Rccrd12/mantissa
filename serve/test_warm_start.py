"""A warm start: the short answer the server has the engine give before the first request (Service.warm_up), and the
variables that make the engine's expert cache start where the last run's ended (learned_experts_env)."""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (WARM_UP_TOKENS, ByteTokenizer, MockEngine, Service, StrataEngine,  # noqa: E402
                          learned_experts_env, learned_experts_path)
from tools.nemochonk_picks import start_list  # noqa: E402
from serve.test_multi import script_exe  # noqa: E402

# an engine that writes each GEN line it reads to the file named by its last argument (StrataEngine adds --serve first), then answers two tokens
ENGINE = r'''
import sys
log = open(sys.argv[-1], "a", encoding="utf-8")
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if not line.startswith("GEN"):
        continue
    log.write(line)
    log.flush()
    print("T 66", "T 67", "DONE 2 3 1.0 1.0 stop 0 0 0 0 0", sep="\n", flush=True)
'''


class WarmUp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        exe = d / "engine.py"
        exe.write_text(f"#!{sys.executable}\n" + ENGINE, encoding="utf-8")
        exe.chmod(0o755)
        self.log = d / "gen.log"
        self.eng = StrataEngine(script_exe(exe), [str(self.log)])
        tok = ByteTokenizer()
        self.svc = Service(self.eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                           sampling_defaults={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})

    def tearDown(self):
        self.eng.proc.kill()
        self.eng.proc.wait()
        self.tmp.cleanup()

    def lines(self):
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def test_one_short_answer_with_the_run_sampling(self):
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "1"}):
            self.assertTrue(self.svc.warm_up())
        [line] = self.lines()
        self.assertTrue(line.startswith(f"GEN {WARM_UP_TOKENS} "), line)
        self.assertIn("temperature=0.7", line)                # (the sampled path, as the first real answer's)
        self.assertIn("top_k=20", line)
        # nothing counted as a request: the Monitor, the usage count and the history start at zero
        self.assertEqual(self.svc.totals["requests"], 0)
        self.assertEqual(len(self.svc.history), 0)
        # and the engine answers the next request as before
        self.assertEqual([t for t in self.eng.generate([1, 2], 4, {}, threading.Event()) if t is not None], [66, 67])

    def test_off(self):
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "0"}):
            self.assertFalse(self.svc.warm_up())
        self.assertEqual(self.lines(), [])

    def test_a_failure_is_only_a_slower_first_answer(self):
        self.eng.proc.kill()
        self.eng.proc.wait()
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "1"}):
            self.assertFalse(self.svc.warm_up())              # (no exception: the server goes on)

    def test_not_before_the_model_loads(self):
        # --start-unloaded (the Windows app): no engine yet - it warms up when ensure_engine loads it
        eng = StrataEngine.not_started("engine", ["--max-context", "4096"])
        tok = ByteTokenizer()
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "1"}):
            self.assertFalse(svc.warm_up())

    def test_ensure_engine_warms_up_a_load(self):
        self.eng.proc.kill()
        self.eng.proc.wait()
        self.eng.ended = True
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "1"}):
            self.svc.ensure_engine()                          # (started again, as after an idle unload)
        self.assertTrue(self.eng.alive())
        [line] = self.lines()
        self.assertTrue(line.startswith(f"GEN {WARM_UP_TOKENS} "), line)

    def test_not_for_the_mock_engine(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.assertFalse(svc.warm_up())


class SignalGroup(unittest.TestCase):
    """The console's Ctrl+C reaches the server only: the engine ends by QUIT (or its input closing) and keeps the
    experts it learned."""

    def test_engine_in_its_own_group(self):
        from serve.server import own_signal_group
        kw = own_signal_group()
        if os.name == "nt":
            self.assertTrue(kw["creationflags"])
        else:
            self.assertTrue(kw.get("process_group") == 0 or "preexec_fn" in kw)

    @unittest.skipIf(os.name == "nt", "POSIX process groups")
    def test_engine_not_in_the_server_group(self):
        # (a terminal's Ctrl+C goes to the foreground group, the server's: not to the engine's own)
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "engine.py"
            exe.write_text(f"#!{sys.executable}\n" + ENGINE, encoding="utf-8")
            exe.chmod(0o755)
            eng = StrataEngine(script_exe(exe), [str(Path(d) / "gen.log")])
            try:
                self.assertNotEqual(os.getpgid(eng.proc.pid), os.getpgid(0))
                self.assertEqual([t for t in eng.generate([1], 4, {}, threading.Event()) if t is not None], [66, 67])
            finally:
                eng.proc.kill()
                eng.proc.wait()


class LearnedExperts(unittest.TestCase):
    QWEN = {"exe": "build/mantissa", "args": ["--pack", "p", "--expert-profile", "p/expert-profile.bin"]}
    IK2 = {"exe": "build/mantissa-ik2", "args": ["--model", "m.gguf"]}
    MOE = {"exe": "build/mantissa-gemma4", "args": ["--model", "m.gguf"]}
    MISTRAL = {"exe": "build/mantissa-nemochonk", "args": ["--model", "m.gguf"]}

    def env(self, cfg, config="/x/configs/qwen4-iq4.json", **extra):
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            for k in ("MANTISSA_LEARNED_EXPERTS", "STRATA_LEARNED_EXPERTS", "MAYA_LEARNED_EXPERTS", "IK2_WARM",
                      "IK2_WARM_SAVE", "MANTISSA_EXPERT_PROFILE_LEARNED", "MANTISSA_G4_WARM", "NEMO_PICKS"):
                os.environ.pop(k, None)
            os.environ.update(extra)
            return learned_experts_env(cfg, config)

    def test_path_beside_the_config(self):
        self.assertEqual(learned_experts_path("/x/configs/qwen4-iq4.json"),
                         Path("/x/configs/qwen4-iq4.experts-learned.bin"))

    def test_qwen(self):
        self.assertEqual(self.env(self.QWEN),
                         {"MANTISSA_EXPERT_PROFILE_LEARNED": str(Path("/x/configs/qwen4-iq4.experts-learned.bin"))})

    def test_qwen_without_a_profile(self):
        self.assertEqual(self.env({"exe": "build/mantissa", "args": ["--pack", "p"]}), {})

    def test_qwen_set_by_hand(self):
        cfg = dict(self.QWEN, args=self.QWEN["args"] + ["--expert-profile-learned", "mine.bin"])
        self.assertEqual(self.env(cfg), {})
        self.assertEqual(self.env(dict(self.QWEN, env={"MANTISSA_EXPERT_PROFILE_LEARNED": "mine.bin"})), {})

    def test_inkling(self):
        p = str(Path("/x/configs/inkling.experts-learned.bin"))
        self.assertEqual(self.env(self.IK2, "/x/configs/inkling.json"), {"IK2_WARM": p, "IK2_WARM_SAVE": p})

    def test_inkling_profile_of_ones_own(self):
        self.assertEqual(self.env(dict(self.IK2, env={"IK2_WARM": "picks.bin"}), "/x/inkling.json"), {})
        self.assertEqual(self.env(self.IK2, "/x/inkling.json", IK2_WARM="picks.bin"), {})

    def test_mistral_starts_from_our_list_once(self):
        with tempfile.TemporaryDirectory() as d:
            seed, own = Path(d) / "seed.bin", Path(d) / "m.experts-learned.bin"
            learned = self.env(self.MISTRAL, str(Path(d) / "m.json"))
            self.assertEqual(learned, {"NEMO_PICKS": str(own)})
            with unittest.mock.patch.dict(server.START_EXPERTS, {"mistral5": seed}):
                self.assertFalse(server.start_experts(self.MISTRAL, learned))      # (no list came with this copy)
                seed.write_bytes(b"ours")
                self.assertTrue(server.start_experts(self.MISTRAL, learned))
                self.assertEqual(own.read_bytes(), b"ours")
                own.write_bytes(b"this PC's")
                self.assertFalse(server.start_experts(self.MISTRAL, learned))
                self.assertEqual(own.read_bytes(), b"this PC's")
                self.assertFalse(server.start_experts(self.QWEN, self.env(self.QWEN)))

    def test_mistrals_list_is_one_the_engine_reads(self):
        data = server.START_EXPERTS["mistral5"].read_bytes()
        magic, layers, experts = struct.unpack("<4s2I", data[:12])
        self.assertEqual((magic, layers, experts, len(data)), (b"NPK2", 40, 512, 12 + 40 * 512 * 4))
        picks = struct.unpack(f"<{40 * 512}I", data[12:])
        by_layer = [sum(picks[i * 512:(i + 1) * 512]) for i in range(40)]
        self.assertEqual(sum(n > 0 for n in by_layer), 28)       # (its layers with experts)
        self.assertLess(max(by_layer), 10 * 4096)                # (little beside what a PC's own conversations add)
        self.assertEqual(start_list(data), data)                 # (tools/nemochonk_picks.py made it)

    def test_moe_engine(self):
        p = str(Path("/x/configs/moe.experts-learned.bin"))
        self.assertEqual(self.env(self.MOE, "/x/configs/moe.json"), {"MANTISSA_G4_WARM": p})
        self.assertEqual(self.env(dict(self.MOE, env={"MANTISSA_G4_WARM": "mine.bin"}), "/x/moe.json"), {})
        self.assertEqual(self.env(self.MOE, "/x/moe.json", MANTISSA_LEARNED_EXPERTS="0"), {})

    def test_mistral(self):
        p = str(Path("/x/configs/mistral.experts-learned.bin"))
        self.assertEqual(self.env(self.MISTRAL, "/x/configs/mistral.json"), {"NEMO_PICKS": p})
        self.assertEqual(self.env(dict(self.MISTRAL, env={"NEMO_PICKS": "mine.bin"}), "/x/mistral.json"), {})
        self.assertEqual(self.env(self.MISTRAL, "/x/mistral.json", MANTISSA_LEARNED_EXPERTS="0"), {})

    def test_off(self):
        self.assertEqual(self.env(self.QWEN, MANTISSA_LEARNED_EXPERTS="0"), {})
        self.assertEqual(self.env(dict(self.IK2, env={"STRATA_LEARNED_EXPERTS": "off"}), "/x/inkling.json"), {})

    def test_no_config(self):
        self.assertEqual(self.env(self.QWEN, None), {})


if __name__ == "__main__":
    unittest.main()
