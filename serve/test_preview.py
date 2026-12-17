"""serve/test_preview.py - the Preview beside the chat (serve/preview.py): a chat's files served under a random key, in a
sandbox of their own, only from inside the chat's folder; its list, its stamp, a script's Run.

    python -m unittest serve.test_preview -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import preview as PV  # noqa: E402
from serve import workspace as W  # noqa: E402
from serve.test_sandbox import FAKE  # noqa: E402


class Parts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = W.Workspace(Path(self.tmp.name) / "chat")
        (self.ws.dir / "game").mkdir(parents=True)
        (self.ws.dir / "game" / "index.html").write_text("<script src=game.js></script>")
        (self.ws.dir / "game" / "game.js").write_text("1")
        (self.ws.dir / "plot.py").write_text("print(1)")
        (self.ws.dir / "node_modules").mkdir()
        (self.ws.dir / "node_modules" / "x.js").write_text("")
        (Path(self.tmp.name) / "secret.txt").write_text("no")

    def tearDown(self):
        self.tmp.cleanup()

    def test_keys(self):
        p = PV.Previews()
        a, b = p.key_for("c1"), p.key_for("c1", web=True)
        self.assertEqual(a, p.key_for("c1"))
        self.assertNotEqual(a, b)
        self.assertGreaterEqual(len(a), 20)
        self.assertEqual(p.chat_of(b), ("c1", True))
        p.forget("c1")
        self.assertIsNone(p.chat_of(a))

    def test_only_inside_the_folder(self):
        full, ctype = PV.file_for(self.ws, "game")             # a folder: its index.html
        self.assertEqual(full.name, "index.html")
        self.assertTrue(ctype.startswith("text/html"))
        self.assertTrue(PV.file_for(self.ws, "game/game.js")[1].startswith("text/javascript"))
        for bad in ("../secret.txt", "game/../../secret.txt", "C:\\Windows\\win.ini", "/etc/passwd", "nope.html"):
            with self.assertRaises(W.WorkspaceError, msg=bad):
                PV.file_for(self.ws, bad)

    def test_the_policy(self):
        c = PV.csp("127.0.0.1:8095", "KEY", web=False)
        self.assertTrue(c.startswith("sandbox allow-scripts"))
        self.assertNotIn("allow-same-origin", c)
        self.assertNotIn("allow-popups", c)
        self.assertIn("connect-src 127.0.0.1:8095/preview/KEY/ ", c)
        self.assertIn("frame-ancestors 'self'", c)
        self.assertNotIn("https:", c)
        self.assertIn("https:", PV.csp("127.0.0.1:8095", "KEY", web=True))
        self.assertIn("connect-src 'none'", PV.csp("evil host;", "KEY"))   # (a Host it can't name: nothing)

    def test_the_stamp_follows_the_files(self):
        s = PV.stamp(self.ws, "game/index.html")
        self.assertEqual(s, PV.stamp(self.ws, "game/index.html"))
        (self.ws.dir / "game" / "game.js").write_text("22")
        self.assertNotEqual(s, PV.stamp(self.ws, "game/index.html"))

    def test_the_list(self):
        names = [f["path"] for f in PV.previewable(self.ws)]
        self.assertEqual(sorted(names), ["game/game.js", "game/index.html", "plot.py"])

    def test_a_run(self):
        fake = Path(self.tmp.name) / "fake_helper.py"
        fake.write_text(FAKE)
        p = PV.Previews()
        out = PV.run_script(p, self.ws, "c1", "plot.py", helper=[sys.executable, str(fake)])
        self.assertEqual(out["code"], 0)
        self.assertEqual(out["output"], "hi\n")
        req = json.loads((self.ws.dir.parent / "request.json").read_text())
        self.assertEqual(req["command"], 'python -u "plot.py"')
        self.assertFalse(req["internet"])
        self.assertEqual(p.runs, {})
        with self.assertRaises(W.WorkspaceError):
            PV.run_script(p, self.ws, "c1", "game/game.js", helper=[sys.executable, str(fake)])


class Served(unittest.TestCase):
    """GET /preview/<key>/<path>: the key is the way in; the page comes with its sandbox."""

    def setUp(self):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service, serve
        from serve.test_mcp import ScriptedEngine
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        self.svc = Service(ScriptedEngine(tok, ["hi"]), tok,
                           ChatTemplate(Path(__file__).resolve().parents[1] / "serve/chat_template.jinja"))
        self.svc.workspaces = W.Workspaces(Path(self.tmp.name) / "workspaces")
        d = self.svc.workspaces.of("chat-1").dir
        (d / "my game").mkdir(parents=True)
        (d / "my game" / "index.html").write_text("<h1>hi</h1>")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def call(self, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(self.base + path, data=data, headers={**h, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.headers, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, e.read().decode()

    def test_a_page(self):
        code, _, text = self.call("/api/files/preview", {"chat": "chat-1", "path": "my game/index.html"})
        self.assertEqual(code, 200, text)
        out = json.loads(text)
        self.assertTrue(out["url"].startswith("preview/") and out["url"].endswith("/my%20game/index.html"), out)
        code, headers, body = self.call("/" + out["url"] + "?v=3")
        self.assertEqual(code, 200)
        self.assertEqual(body, "<h1>hi</h1>")
        self.assertIn("sandbox allow-scripts", headers["Content-Security-Policy"])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        code, _, _ = self.call("/" + out["root"] + "my%20game")          # the folder: its index.html
        self.assertEqual(code, 200)
        code, _, _ = self.call("/" + out["root"] + "..%2F..%2Fchat-1.copies.json")
        self.assertEqual(code, 404)
        code, _, _ = self.call("/preview/not-a-key/my%20game/index.html")
        self.assertEqual(code, 404)

    def test_a_sandboxed_page_cant_use_the_api(self):
        # what a page in the frame sends: Origin "null" (its own opaque origin) - refused
        code, _, _ = self.call("/api/files/put_back", {"chat": "chat-1", "path": "x"}, {"Origin": "null"})
        self.assertEqual(code, 403)

    def test_the_list_and_stamp(self):
        code, _, text = self.call("/api/files/list", {"chat": "chat-1"})
        self.assertEqual(code, 200, text)
        self.assertEqual([f["path"] for f in json.loads(text)["files"]], ["my game/index.html"])
        code, _, text = self.call("/api/files/stamp", {"chat": "chat-1", "path": "my game/index.html"})
        self.assertEqual(code, 200, text)
        self.assertTrue(json.loads(text)["stamp"])


if __name__ == "__main__":
    unittest.main()
