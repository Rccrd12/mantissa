"""serve/read_ahead.py: a picture in the message box read before it is sent, and let go when it leaves the box.

A small program stands in for mantissa-vision: it takes a while for each picture and writes down what it was asked."""
from __future__ import annotations

import base64
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import serve.server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

FAKE = """#!%(python)s
import struct, sys, time
from pathlib import Path
log = Path(%(log)r)
def note(s):
    with log.open("a") as f: f.write(s + "\\n")
note("start")
print("READY 2", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"): break
    _, img, out = line.split()
    data = Path(img).read_bytes()
    note("read " + data[8:].decode())
    time.sleep(%(secs)s)
    Path(out).write_bytes(struct.pack("<5i", 0x31455653, 3, 3, 1, 2) + b"\\0" * 24)
    note("done " + data[8:].decode())
    print("OK 3 3 1 5", flush=True)
"""


def picture(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + name.encode()).decode()


def until(what, secs: float = 10.0) -> bool:
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.01)
    return False


@unittest.skipIf(os.name == "nt", "a script stands in for mantissa-vision")
class Reading(unittest.TestCase):
    SECS = 0.6

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "log"
        self.log.write_text("")
        exe = Path(tmp.name) / "fake-vision"
        exe.write_text(FAKE % {"python": sys.executable, "log": str(self.log), "secs": self.SECS})
        exe.chmod(0o755)
        self.cfg = S.cpu_vision({"exe": str(exe), "mmproj": "m.gguf", "model": "t.gguf"})
        self.v = S.Vision(self.cfg, stay=False)
        self.addCleanup(self.v.close)
        tok = S.ByteTokenizer()
        self.svc = S.Service(S.MockEngine(tok, ["ok"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.v)
        self.ahead = self.svc.read_ahead
        self.ahead.poll_s = 0.02
        self.addCleanup(self.ahead.close)

    def said(self) -> list[str]:
        return self.log.read_text().split("\n")[:-1]

    def idle(self) -> bool:
        return self.ahead.thread is None and self.v.proc is None and not self.svc.fifo.locked()

    def encode(self, *names, cancel=None):
        """What Service.prepare does with a request's pictures."""
        src = [picture(n) for n in names]
        with self.ahead.request(src, cancel), self.svc._turn([False, False], cancel, units=None), self.v.active():
            return [self.v.encode(s) for s in src]

    def prepare(self, cancel):
        msgs, tools, kw = S.openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is it"}, {"type": "image_url", "image_url": {"url": picture("cat")}}]}]})
        self.svc.prepare(msgs, tools, kw, 10, cancel=cancel)

    def test_read_before_it_is_sent(self):
        self.assertEqual(self.ahead.want("a", picture("cat")), "reading")
        self.assertTrue(until(self.idle))                             # (read, and the encoder's RAM is free again)
        self.assertEqual(self.said(), ["start", "read cat", "done cat"])
        self.assertEqual(self.encode("cat")[0][1], 3)
        self.encode("cat")                                            # (the message edited: the same picture)
        self.assertEqual(self.ahead.want("b", picture("cat")), "ready")
        self.assertEqual(self.said().count("start"), 1)
        self.encode("cat", "dog")                                     # (edited with another beside it: only that one)
        self.assertEqual(self.said()[3:], ["start", "read dog", "done dog"])

    def test_sent_while_it_is_read(self):
        self.ahead.want("a", picture("cat"))
        self.assertTrue(until(lambda: "read cat" in self.said()))
        self.encode("cat")
        self.assertEqual(self.said(), ["start", "read cat", "done cat"])
        self.assertTrue(until(self.idle))

    def test_taken_out_of_the_box(self):
        self.ahead.want("a", picture("cat"))
        self.assertTrue(until(lambda: "read cat" in self.said()))
        self.ahead.drop(["a"])
        t0 = time.monotonic()
        self.assertTrue(until(self.idle))
        self.assertLess(time.monotonic() - t0, self.SECS)
        self.assertEqual(self.said(), ["start", "read cat"])
        self.assertEqual(self.v.cache, {})
        self.encode("cat")                                            # (put back: read from the start)
        self.assertEqual(self.said()[2:], ["start", "read cat", "done cat"])

    def test_the_others_are_still_read(self):
        self.ahead.want("a", picture("cat"))
        self.ahead.want("b", picture("dog"))
        self.ahead.want("c", picture("cat"))                          # (in another page's box too)
        self.ahead.drop(["a"])
        self.assertTrue(until(self.idle))
        self.assertEqual(self.said(), ["start", "read cat", "done cat", "read dog", "done dog"])

    def test_another_request_goes_first(self):
        self.ahead.want("a", picture("cat"))
        self.assertTrue(until(lambda: "read cat" in self.said()))
        t0 = time.monotonic()
        with self.svc.fifo:
            self.assertLess(time.monotonic() - t0, self.SECS * 0.8)
            self.assertIsNone(self.v.proc)
            time.sleep(0.1)
            self.assertEqual(self.said(), ["start", "read cat"])      # (nothing is read while a request runs)
        self.assertTrue(until(self.idle))
        self.assertEqual(self.said()[2:], ["start", "read cat", "done cat"])

    def test_given_up_for_good_after_a_few_times(self):
        self.ahead.want("a", picture("cat"))
        for n in range(1, 4):
            self.assertTrue(until(lambda: self.said().count("read cat") == n))
            with self.svc.fifo:
                pass
        self.assertTrue(until(self.idle))
        self.assertEqual(self.said().count("read cat"), 3)
        self.assertNotIn("done cat", self.said())

    def test_a_request_stopped_takes_its_picture_with_it(self):
        self.ahead.want("a", picture("cat"))
        self.assertTrue(until(lambda: "read cat" in self.said()))
        cancel, ended = threading.Event(), []

        def ask():
            with contextlib.suppress(ValueError):
                self.prepare(cancel)
            ended.append(True)
        threading.Thread(target=ask, daemon=True).start()
        self.assertTrue(until(lambda: self.ahead.claimed))
        cancel.set()
        self.assertTrue(until(lambda: ended and self.idle(), self.SECS))
        self.assertNotIn("done cat", self.said())

    def test_a_request_stopped_in_the_middle_of_its_picture(self):
        cancel, got = threading.Event(), []

        def ask():
            try:
                self.prepare(cancel)
            except ValueError as e:
                got.append(str(e))
        threading.Thread(target=ask, daemon=True).start()
        self.assertTrue(until(lambda: "read cat" in self.said()))
        cancel.set()
        self.assertTrue(until(lambda: got and self.idle(), self.SECS))
        self.assertEqual(got, ["image preparation was cancelled"])
        self.encode("cat")                                            # (the encoder starts again)
        self.assertIn("done cat", self.said())

    def test_where_nothing_is_read_ahead(self):
        self.svc.vision = S.Vision(dict(self.cfg, gpu=True), start=False)
        self.assertEqual(self.ahead.want("a", picture("cat")), "off")  # (on the GPU it takes a second or two)
        self.svc.vision = None
        self.assertEqual(self.ahead.want("a", picture("cat")), "off")
        self.assertIsNone(self.ahead.thread)

    def test_the_route(self):
        httpd = S.serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(body, **headers):
            q = urllib.request.Request(base + "/api/pictures", json.dumps(body).encode(),
                                       {"Content-Type": "application/json", **headers})
            try:
                with urllib.request.urlopen(q, timeout=10) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                return e.code, json.load(e)
        with urllib.request.urlopen(base + "/health", timeout=10) as r:
            self.assertTrue(json.load(r)["read_ahead"])
        self.assertEqual(post({"id": "a", "url": picture("cat")}), (200, {"state": "reading"}))
        self.assertEqual(post({"drop": ["a"]}), (200, {"state": "dropped"}))
        for bad in ({"id": "a", "url": "http://127.0.0.1/x.png"}, {"id": "a", "url": str(self.log)}, {"id": "a"}, []):
            self.assertEqual(post(bad)[0], 400, bad)
        self.assertEqual(post({"id": "a", "url": picture("cat")}, Origin="http://elsewhere")[0], 403)
        self.assertTrue(until(self.idle))


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class ThePage(unittest.TestCase):
    def test_what_it_tells_the_server(self):
        from serve.test_dashboard import PAGE_STUBS
        body = PAGE_STUBS + """
const said = [];
globalThis.fetch = async (path, o) => { said.push([path, JSON.parse(o.body)]); return {ok: true, json: async () => ({})}; };
await import(web + "/read-ahead.js");
const {S, emit} = st, settle = () => new Promise((r) => setTimeout(r, 5));
const pic = (n) => ({kind: "image", name: n, url: "data:image/png;base64," + n});
const out = {}, step = async (name) => { emit(); await settle(); out[name] = said.splice(0).map(([p, b]) => b.drop ? {drop: b.drop.length} : [p, b.url.slice(-1)]); };
S.current = {messages: []}; S.health = {read_ahead: false};
S.attachments = [pic("A")]; await step("off");
S.health = {read_ahead: true}; await step("on");
S.attachments = [...S.attachments, pic("B"), {kind: "file", name: "t", text: "x"}]; await step("second");
S.attachments = S.attachments.filter((a) => a.name !== "A"); await step("removed");
S.draft = "typing"; await step("typing");
S.current.messages.push({role: "user", text: "q", images: S.attachments.filter((a) => a.kind === "image")});
S.attachments = []; await step("sent");
S.attachments = [...S.current.messages[0].images, pic("C")]; await step("edited");
S.health = {read_ahead: false}; await step("unloaded");
S.health = {read_ahead: true}; await step("again");
console.log(JSON.stringify(out));"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()], capture_output=True,
                               encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        got = json.loads(r.stdout.strip().splitlines()[-1])
        A, B, C = (["api/pictures", x] for x in "ABC")
        self.assertEqual(got, {"off": [], "on": [A], "second": [B], "removed": [{"drop": 1}], "typing": [], "sent": [],
                               "edited": [B, C], "unloaded": [], "again": [B, C]})


if __name__ == "__main__":
    unittest.main()
