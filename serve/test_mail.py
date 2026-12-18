"""serve/test_mail.py - messages typed while an answer runs ("at the next step"): the web app's request carries a
key (`strata_mail`), each message is POSTed to /v1/strata/mail, and the next tool round gives it to the model after the
last tool's result; one taken back before then never goes; an answer that ended takes none.

    python -m unittest serve.test_mail -v
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as SRV  # noqa: E402
from serve import websearch as W  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_mcp import ScriptedEngine, call_script  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEY = "mail-test-0001"


class Mail(unittest.TestCase):
    def start(self, *scripts):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts))
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def ask(self, out):
        body = {"model": "m", "messages": [{"role": "user", "content": "find it"}], "stream": True,
                "strata_web": True, "strata_mail": KEY}
        out["code"], out["text"] = self.post("/v1/chat/completions", body)

    def run_with_mail(self, during):
        """An answer whose web_search waits until `during` (the messages sent or taken back) has run."""
        self.start(call_script("web_search", query="x"), "</think>\n\nDone.")
        go, ran = threading.Event(), threading.Event()

        def slow_search(*a, **k):
            ran.set()
            go.wait(10)
            return "results"
        out = {}
        with mock.patch.object(W, "search", side_effect=slow_search):
            t = threading.Thread(target=self.ask, args=(out,))
            t.start()
            self.assertTrue(ran.wait(10))
            during()
            go.set()
            t.join(30)
        self.assertEqual(out["code"], 200, out.get("text"))
        return [json.loads(line[6:]) for line in out["text"].splitlines() if line.startswith("data: {")]

    def test_a_message_goes_to_the_model_at_the_next_step(self):
        def during():
            self.assertEqual(self.post("/v1/strata/mail", {"mail": KEY, "id": "q1", "text": "also check the price"})[0], 200)
            self.assertEqual(self.post("/v1/strata/mail", {"mail": KEY, "id": "q2", "text": "in euro"})[0], 200)
        cs = self.run_with_mail(during)
        ev = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([e["event"] for e in ev], ["start", "call", "result", "mail"])
        self.assertEqual(ev[3]["items"], [{"id": "q1", "text": "also check the price"}, {"id": "q2", "text": "in euro"}])
        self.assertEqual(ev[3]["after"], ev[1]["id"])
        block = SRV.mail_block(["also check the price", "in euro"])
        self.assertIn(f"<tool_response>\nresults\n\n{block}{SRV.LANGUAGE_AGAIN}\n</tool_response>", self.engine.prompt_text(1))
        self.assertNotIn(KEY, SRV.MAILBOXES)                     # gone with its answer
        code, _ = self.post("/v1/strata/mail", {"mail": KEY, "id": "q3", "text": "late"})
        self.assertEqual(code, 404)                              # the page sends it as its next question

    def test_a_message_taken_back_never_goes(self):
        def during():
            self.post("/v1/strata/mail", {"mail": KEY, "id": "q1", "text": "never mind"})
            code, text = self.post("/v1/strata/mail", {"mail": KEY, "id": "q1", "take": True})
            self.assertEqual((code, json.loads(text)), (200, {"taken": True}))
        cs = self.run_with_mail(during)
        self.assertNotIn("mail", [c["strata_mcp"]["event"] for c in cs if "strata_mcp" in c])
        self.assertNotIn("never mind", self.engine.prompt_text(1))

    def test_bad_requests(self):
        self.start("</think>\n\nhi")
        self.assertEqual(self.post("/v1/strata/mail", {"id": "q"})[0], 400)
        self.assertEqual(self.post("/v1/strata/mail", {"mail": "nope-nope", "id": "q", "text": "x"})[0], 404)


if __name__ == "__main__":
    unittest.main()
