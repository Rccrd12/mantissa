"""transcript.log (serve/transcript.py): the model's thinking and answer, token by token as they are written, with a
start and an end line a request; where it goes; its rotation.  No GPU: the mock engine through the real HTTP server."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import server as SV  # noqa: E402
from serve import transcript as T  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

CTX = 4096


class Paths(unittest.TestCase):
    def test_where(self):
        log = os.path.join(tempfile.gettempdir(), "maya", "engine.log")
        here = os.path.join(os.path.dirname(os.path.abspath(log)), "transcript.log")
        self.assertEqual(T.path_from({"log": log}, env={}), here)
        self.assertEqual(T.path_from({}, env={"MAYA_SERVER_LOG": log}), here)
        self.assertIsNone(T.path_from({}, env={}))
        self.assertIsNone(T.path_from({"log": log}, env={"MAYA_TRANSCRIPT": "0"}))
        self.assertIsNone(T.path_from({"log": log, "transcript": "off"}, env={}))
        self.assertEqual(T.path_from({"log": log}, env={"MAYA_TRANSCRIPT": "x.log"}), os.path.abspath("x.log"))
        self.assertEqual(T.previous_path("/a/transcript.log"), "/a/transcript.previous.log")
        self.assertEqual(T.max_bytes_from({"MAYA_TRANSCRIPT_MAX_MB": "2"}), 2 * 2**20)
        self.assertEqual(T.max_bytes_from({"MAYA_TRANSCRIPT_MAX_MB": "x"}), T.DEFAULT_MAX_MB * 2**20)


class File(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "transcript.log")

    def tearDown(self):
        self.dir.cleanup()

    def read(self, path=None):
        return Path(path or self.path).read_text(encoding="utf-8")

    def test_sections_and_live(self):
        tr = T.Transcript(self.path)
        a = tr.turn(api="openai", prompt_tokens=10, thinking=True, max_new=100)
        a.start("...the user's question")
        a.text(True, "let me ")
        self.assertTrue(self.read().endswith("--- #1 thinking ---\nlet me "))   # on disk at once, mid-line
        a.text(True, "think</think>")
        a.text(False, "\n\nThe answer.")
        a.note("a step of its own")
        a.text(False, " More.")
        a.end("stop", 7, 3)
        a.end("error")                                  # (only the first end counts)
        tr.close()
        got = self.read()
        self.assertIn("#1 start", got)
        self.assertIn("openai · prompt 10 tokens · thinking on · max 100", got)
        self.assertIn("(the prompt ends: \"...the user's question\")", got)
        self.assertIn("--- #1 thinking ---\nlet me think</think>\n--- #1 answer ---\n\n\nThe answer.\n"
                      "--- #1 server: a step of its own ---\n--- #1 answer ---\n More.\n===== #1 end", got)
        self.assertIn("stop · 7 tokens (3 thinking)", got)
        self.assertEqual(got.count("#1 end"), 1)

    def test_two_requests_interleave_with_headers(self):
        tr = T.Transcript(self.path)
        a, b = tr.turn(), tr.turn()
        a.start(), b.start()
        a.text(True, "a1")
        b.text(True, "b1")
        a.text(True, "a2")
        tr.close()
        got = self.read()
        self.assertIn("--- #1 thinking ---\na1\n--- #2 thinking ---\nb1\n--- #1 thinking ---\na2", got)

    def test_keeps_the_run_before_and_rolls_on_size(self):
        Path(self.path).write_text("the run before\n", encoding="utf-8")
        tr = T.Transcript(self.path, max_bytes=200)
        self.assertEqual(self.read(T.previous_path(self.path)), "the run before\n")
        self.assertEqual(self.read(), "")
        a = tr.turn()
        a.start()
        a.text(False, "x" * 300)
        self.assertIn("x" * 300, self.read())           # never cut mid-answer
        a.end("stop", 300)                              # past the size, at the end line: moved aside
        b = tr.turn()
        b.start()
        tr.close()
        self.assertIn("x" * 300, self.read(T.previous_path(self.path)))
        self.assertTrue(self.read().startswith("===== #2 start"))


class Server(unittest.TestCase):
    """Through the real server and its APIs: what the mock engine writes is in the file, under its sections."""

    @classmethod
    def setUpClass(cls):
        class Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]

        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "transcript.log")
        tok = Tok()
        cls.svc = Service(MockEngine(tok, "pondering here</think>\n\nThe answer is 8.", max_context=CTX), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.was = SV.TRANSCRIPT
        SV.TRANSCRIPT = T.Transcript(cls.path)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        SV.TRANSCRIPT.close()
        SV.TRANSCRIPT = cls.was
        cls.dir.cleanup()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def test_answer_and_thinking_in_the_file(self):
        before = Path(self.path).read_text(encoding="utf-8")
        body = self.post("/v1/chat/completions", {"model": "m", "max_tokens": 200, "reasoning_effort": "low",
                                                  "messages": [{"role": "user", "content": "What is 3 + 5?"}]})
        self.assertIn("8", json.dumps(body))
        got = Path(self.path).read_text(encoding="utf-8")[len(before):]
        self.assertRegex(got, r"===== #\d+ start .* · openai · prompt \d+ tokens")
        self.assertIn("What is 3 + 5?", got)            # the prompt's tail
        self.assertIn("pondering here", got)
        self.assertIn("The answer is 8.", got)
        self.assertRegex(got, r"===== #\d+ end .* · stop · \d+ tokens")

    def test_off_by_default_in_code(self):
        """No transcript (MAYA_TRANSCRIPT=0, or no log to put it beside): run is the run it was."""
        was, SV.TRANSCRIPT = SV.TRANSCRIPT, None
        try:
            body = self.post("/v1/chat/completions", {"model": "m", "max_tokens": 200,
                                                      "messages": [{"role": "user", "content": "hi"}]})
            self.assertIn("8", json.dumps(body))
        finally:
            SV.TRANSCRIPT = was


if __name__ == "__main__":
    unittest.main()
