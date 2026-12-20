"""The start every new chat shares (the system prompt with the tools): the server finds it (Service.chat_start), asks an
engine that keeps it to keep it (keep=K on GEN), and the warm-up reads the app's own when the model loads
(remember_start, saved_start)."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine  # noqa: E402
from serve.test_multi import script_exe  # noqa: E402

QWEN4 = ROOT / "serve/fixtures/qwen4_35b/chat_template.jinja"

# an engine that says it keeps the starts of new chats (INFO keep_prefix=1, unless its first argument is "old"), and
# writes each GEN line it reads to the file named by its last argument, then answers two tokens
ENGINE = r'''
import sys
log = open(sys.argv[-1], "a", encoding="utf-8")
if sys.argv[-2] != "old":
    print("INFO keep_prefix=1", flush=True)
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

MATH = "Write math as $...$ with standard LaTeX commands only."
HIGH = {"reasoning_effort": "high"}


def chat(system, text, *, earlier=()):
    return [{"role": "system", "content": system}, *earlier, {"role": "user", "content": text}]


class ChatStart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        exe = d / "engine.py"
        exe.write_text(f"#!{sys.executable}\n" + ENGINE, encoding="utf-8")
        exe.chmod(0o755)
        self.exe, self.log, self.dir = script_exe(exe), d / "gen.log", d
        self.engines = []
        self.svc = self.service()

    def service(self, *, old=False, start_path=None):
        eng = StrataEngine(self.exe, ["old" if old else "new", str(self.log)])
        self.engines.append(eng)
        svc = Service(eng, ByteTokenizer(), ChatTemplate(QWEN4))
        svc.start_path = start_path
        return svc

    def tearDown(self):
        for eng in self.engines:
            eng.proc.kill()
            eng.proc.wait()
        self.tmp.cleanup()

    def lines(self):
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def run_once(self, svc, messages, tools=None, kwargs=None):
        kw = dict(kwargs or HIGH)
        ids, _, _ = svc.prepare(messages, tools, kw)
        for _ in svc.engine.generate(ids, 2, {}, threading.Event()):
            pass
        return ids, kw

    def keep_of(self, line):
        return next((int(k[5:]) for k in line.split() if k.startswith("keep=")), None)

    def test_the_start_is_the_system_part_up_to_the_first_turn(self):
        start = self.svc.chat_start(chat(MATH, "hi"), None, HIGH)
        text = ByteTokenizer().decode(start)
        self.assertIn(MATH, text)
        self.assertTrue(text.endswith("<|im_end|>\n"), text)        # the user's turn opens right after it
        self.assertNotIn("hi", text[text.rindex(MATH):])
        # every new chat renders it the same, whatever its first message says
        for words in ("Ciao", "A question with $x$ in it", ""):
            ids, _ = self.run_once(self.svc, chat(MATH, words))
            self.assertEqual(ids[:len(start)], start)

    def test_the_engine_is_asked_to_keep_it(self):
        ids, kw = self.run_once(self.svc, chat(MATH, "Ciao"))
        start = self.svc.chat_start(chat(MATH, "Ciao"), None, HIGH)
        [line] = self.lines()
        self.assertEqual(self.keep_of(line), len(start))
        self.assertEqual(kw["_start"]["tokens"], len(start))
        # a later turn of the same chat, and another new chat: the same start
        self.run_once(self.svc, chat(MATH, "Altro", earlier=[{"role": "user", "content": "Ciao"},
                                                            {"role": "assistant", "content": "Ciao!"}]))
        self.run_once(self.svc, chat(MATH, "Una nuova chat"))
        self.assertEqual([self.keep_of(x) for x in self.lines()], [len(start)] * 3)

    def test_another_system_prompt_tools_or_thinking_level_is_another_start(self):
        base = self.svc.chat_start(chat(MATH, "x"), None, HIGH)
        tool = [{"type": "function", "function": {"name": "web_search", "description": "Search the web.",
                                                  "parameters": {"type": "object", "properties": {}}}}]
        for messages, tools, kwargs in ((chat("Be brief.\n\n" + MATH, "x"), None, HIGH),
                                        (chat(MATH, "x"), tool, HIGH),
                                        (chat(MATH, "x"), None, {"reasoning_effort": "low"})):
            other = self.svc.chat_start(messages, tools, kwargs)
            self.assertTrue(other)
            self.assertNotEqual(other, base)
            ids, _ = self.run_once(self.svc, messages, tools, kwargs)
            self.assertEqual(self.keep_of(self.lines()[-1]), len(other))

    def test_an_engine_that_does_not_keep_starts_gets_the_line_as_before(self):
        svc = self.service(old=True)
        self.run_once(svc, chat(MATH, "Ciao"))
        [line] = self.lines()
        self.assertIsNone(self.keep_of(line))

    def test_without_a_system_prompt_the_templates_own_start(self):
        # Qwen4's template writes its thinking level as a system turn of its own: that is the start then
        start = self.svc.chat_start([{"role": "user", "content": "hi"}], None, HIGH)
        self.assertEqual(ByteTokenizer().decode(start).count("<|im_start|>system"), 1)
        self.run_once(self.svc, [{"role": "user", "content": "hi"}])
        self.assertEqual(self.keep_of(self.lines()[-1]), len(start))

    def test_the_warm_up_reads_the_apps_start(self):
        path = self.dir / "model.chat-start.json"
        svc = self.service(start_path=str(path))
        _, kw = self.run_once(svc, chat(MATH, "Ciao"))
        svc.remember_start(kw["_start"])
        self.assertTrue(path.exists())
        # the next load: a new server, its warm-up reads the same start and asks the engine to keep it
        fresh = self.service(start_path=str(path))
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "1"}):
            self.assertTrue(fresh.warm_up())
        start = fresh.chat_start(chat(MATH, "x"), None, HIGH)
        self.assertEqual(self.keep_of(self.lines()[-1]), len(start))
        # another model's server: not this one's start (none yet), the warm-up as before
        other = self.service(start_path=str(path))
        other.model = "another-model"
        self.assertIsNone(other.saved_start())
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "1"}):
            self.assertTrue(other.warm_up())
        self.assertNotEqual(self.keep_of(self.lines()[-1]), len(start))

    def test_a_new_system_prompt_replaces_the_saved_start(self):
        path = self.dir / "model.chat-start.json"
        svc = self.service(start_path=str(path))
        _, kw = self.run_once(svc, chat(MATH, "Ciao"))
        svc.remember_start(kw["_start"])
        _, kw = self.run_once(svc, chat("Answer in Italian.\n\n" + MATH, "Ciao"))
        svc.remember_start(kw["_start"])
        fresh = self.service(start_path=str(path))
        self.assertEqual(fresh.saved_start()["system"][0]["content"], "Answer in Italian.\n\n" + MATH)


class NotAConfig(unittest.TestCase):
    def test_the_saved_start_is_not_taken_for_a_models_config(self):
        # (2.0.5 test: mantissa-qwen4-35b.chat-start.json beside the config stopped the start: "the pack is missing")
        sys.path.insert(0, str(ROOT / "tools"))
        import mantissa_names as N
        with tempfile.TemporaryDirectory() as d:
            for name in ("mantissa-qwen4-35b.json", ".mantissa-qwen4-35b.chat-start.json",
                         "mantissa-qwen4-35b.chat-start.json", "mantissa-qwen4-35b.shared-settings.json"):
                (Path(d) / name).write_text("{}", encoding="utf-8")
            self.assertEqual([p.name for p in N.config_files(d)], ["mantissa-qwen4-35b.json"])



class MistralStart(ChatStart):
    """Mistral 5 Nano's engine keeps a new chat's start by itself (a checkpoint where the last user message starts), so
    it says no keep_prefix: the server still finds the start, saves it, and the warm-up reads it at the next load."""

    def service(self, *, old=True, start_path=None):
        from serve.test_mistral_frontend import TEMPLATE, MsTok
        (self.dir / "mistral.jinja").write_text(TEMPLATE, encoding="utf-8")
        eng = StrataEngine(self.exe, ["old", str(self.log)])
        self.engines.append(eng)
        svc = Service(eng, MsTok(), ChatTemplate(self.dir / "mistral.jinja"))
        svc.start_path = start_path
        return svc

    def test_the_warm_up_reads_the_apps_start(self):
        path = self.dir / "model.chat-start.json"
        svc = self.service(start_path=str(path))
        ids, kw = self.run_once(svc, chat(MATH, "Ciao"))
        self.assertIsNotNone(kw["_start"])
        svc.remember_start(kw["_start"])
        fresh = self.service(start_path=str(path))
        seen, gen = [], fresh.engine.generate
        fresh.engine.generate = lambda ids, *a, **k: (seen.append(list(ids)), gen(ids, *a, **k))[1]
        with unittest.mock.patch.dict(os.environ, {"MANTISSA_WARMUP": "1"}):
            self.assertTrue(fresh.warm_up())
        self.assertIsNone(self.keep_of(self.lines()[-1]))   # (no keep= for this engine)
        start = fresh.chat_start(chat(MATH, "x"), None, HIGH)
        self.assertIn(MATH.encode(), bytes(t for t in start if t < 256))
        self.assertEqual(seen[-1][:len(start)], start)   # (the warm-up read the chats' start: the first chat goes on)

    # (the Qwen-template cases of ChatTemplate don't apply)
    test_the_start_is_the_system_part_up_to_the_first_turn = None
    test_another_system_prompt_tools_or_thinking_level_is_another_start = None
    test_an_engine_that_does_not_keep_starts_gets_the_line_as_before = None
    test_without_a_system_prompt_the_templates_own_start = None
    test_a_new_system_prompt_replaces_the_saved_start = None
    test_the_saved_start_is_not_taken_for_a_models_config = None
    test_the_engine_is_asked_to_keep_it = None

if __name__ == "__main__":
    unittest.main()
