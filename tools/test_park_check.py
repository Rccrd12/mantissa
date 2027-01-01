"""park_check tests (no GPU, no model): the three requests against a fake server, what a run records, and the
comparison's verdict on the same and on different answers.
Run: python -m unittest discover -s tools -p test_park_check.py"""
import contextlib
import http.server
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import park_check as pc


class Fake(http.server.BaseHTTPRequestHandler):
    seen: list = []
    salt = ""

    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._json({"data": [{"id": "qwen4-35b-a3b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(body)
        if self.path == "/models/unload":
            return self._json({"success": True})
        n = sum(len(m["content"]) for m in body["messages"])
        self._json({"choices": [{"message": {"content": f"answer {n}{Fake.salt}"}}],
                    "usage": {"prompt_tokens": n // 3, "prompt_tokens_details": {"cached_tokens": n // 6}},
                    "timings": {"prompt_ms": 5.0}})


class ParkCheckTest(unittest.TestCase):
    def setUp(self):
        Fake.seen, Fake.salt = [], ""
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.dir.cleanup()

    def run_once(self, name):
        out = str(Path(self.dir.name) / name)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pc.main(["run", "--url", self.url, "--out", out, "--sys-tokens", "300",
                                      "--turn-tokens", "100", "--max-tokens", "16"]), 0)
        return out

    def test_requests_go_back_to_a(self):
        out = json.loads(Path(self.run_once("a.json")).read_text())
        self.assertEqual(list(out["requests"]), ["A1", "B1", "A2"])
        a1, b1, a2 = Fake.seen
        self.assertEqual(a1["temperature"], 0)
        self.assertEqual(a1["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIn("logit_bias", a1)                                  # Qwen4's end tokens, by the model's name
        self.assertNotEqual(a1["messages"][0], b1["messages"][0])        # nothing shared but the role
        self.assertEqual(a2["messages"][:2], a1["messages"])             # A2 goes on from A1 ...
        self.assertEqual(a2["messages"][2], {"role": "assistant", "content": out["requests"]["A1"]["text"]})
        self.assertEqual(out["requests"]["A2"]["cached"], sum(len(m["content"]) for m in a2["messages"]) // 6)

    def test_unload_instead_of_b(self):
        # --unload: the conversation comes back from its file on the SSD (serve/chat_files.py)
        live, ssd = self.run_once("live.json"), str(Path(self.dir.name) / "ssd.json")
        Fake.seen.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pc.main(["run", "--unload", "--url", self.url, "--out", ssd, "--sys-tokens", "300",
                                      "--turn-tokens", "100", "--max-tokens", "16"]), 0)
            self.assertEqual(pc.main(["compare", live, ssd]), 0)
        a1, un, a2 = Fake.seen
        self.assertEqual((un, a1["strata_keep"]), ({}, a2["strata_keep"]))
        self.assertEqual(list(json.loads(Path(ssd).read_text())["requests"]), ["A1", "A2"])

    def test_compare_same_and_different(self):
        one, two = self.run_once("1.json"), self.run_once("2.json")
        Fake.salt = "!"
        three = self.run_once("3.json")
        b1_only = json.loads(Path(two).read_text())
        b1_only["requests"]["B1"]["sha"] = "other"           # B1 can differ with parking off too: not judged
        four = str(Path(self.dir.name) / "4.json")
        Path(four).write_text(json.dumps(b1_only))
        with contextlib.redirect_stdout(io.StringIO()) as s:
            self.assertEqual(pc.main(["compare", one, two]), 0)
            self.assertEqual(pc.main(["compare", one, four]), 0)
            self.assertEqual(pc.main(["compare", one, three]), 1)
        self.assertIn("DIFFERENT", s.getvalue())


if __name__ == "__main__":
    unittest.main()
