"""Long chats kept on the SSD (serve/chat_files.py): which chats get a file, the user's limit, and the engine's SAVE
between requests - a script stands in for the engine."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import chat_files
from serve.chat_files import HEADER, ChatFiles, limit_of, name_of
from serve.frontend import ChatTemplate
from serve.server import APP_OPTIONS, Service, StrataEngine, serve
from serve.test_server import CTX, ROOT, ByteTokenizer, MockEngine

GB = 2**30


def put(folder: Path, name: str, size: int, age: float = 0.0, fmt: int = 7) -> Path:
    """A chat's file of `size` bytes (none of them on the disk but the header), last used `age` seconds ago."""
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{name}.chat"
    with open(f, "wb") as h:
        h.write(HEADER.pack(b"MANTCHAT", 1, 1, fmt))
        h.truncate(size)
    t = time.time() - age
    os.utime(f, (t, t))
    return f


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "chat-memory"
        self.c = ChatFiles(self.root, "mantissa-qwen", 8)
        free = mock.patch.object(ChatFiles, "_free", lambda c: 500 * GB)
        free.start()
        self.addCleanup(free.stop)

    def engine(self, size, reasons=()):
        """ask() of an engine whose conversation takes `size` bytes; the limits it was given go to self.asked."""
        self.asked, why = [], list(reasons)

        def ask(name, most):
            self.asked.append(most)
            if why:
                return 0, 0, why.pop(0)
            if size > most:
                return 0, size, "too large"
            put(self.c.folder, name, size)
            return 9000, size, ""
        return ask

    def names(self):
        return sorted(f"{f.parent.name}/{f.stem}" for f in self.root.glob("*/*.chat"))

    def test_the_longest_unused_chats_make_room_for_every_model(self):
        put(self.root / "mantissa-mistral", "old", 3 * GB, age=300)
        put(self.c.folder, "mid", 3 * GB, age=200)
        put(self.c.folder, "new", 1 * GB, age=100)
        self.assertEqual(self.c.save("me", self.engine(2 * GB)), "saved")
        self.assertEqual(self.names(), ["mantissa-qwen/me", "mantissa-qwen/mid", "mantissa-qwen/new"])
        self.assertEqual(self.asked, [1 * GB, 4 * GB])            # (never over the limit, not even while it writes)
        self.assertLessEqual(self.c.used(), 8 * GB)
        # the same chat again: its own file is no reason to remove another
        self.assertEqual(self.c.save("me", self.engine(3 * GB)), "saved")
        self.assertEqual(self.asked, [4 * GB])
        self.assertEqual(len(self.names()), 3)

    def test_a_chat_over_the_limit_removes_none(self):
        put(self.c.folder, "a", 3 * GB, age=5)
        self.assertEqual(self.c.save("me", self.engine(9 * GB)), "too large")
        self.assertEqual((self.names(), self.asked), (["mantissa-qwen/a"], [5 * GB]))

    def test_the_disk_keeps_its_last_gigabytes(self):
        put(self.c.folder, "a", 2 * GB, age=5)
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=chat_files.DISK_LEFT + GB)):
            mock.patch.stopall()
            self.assertEqual(self.c._free(), GB)

    def test_a_lower_limit_applies_at_once_and_zero_removes_them_all(self):
        for i, n in enumerate("abc"):
            put(self.c.folder, n, 2 * GB, age=100 - i)
        self.c.set_gb(4)
        self.assertEqual(self.names(), ["mantissa-qwen/b", "mantissa-qwen/c"])
        self.assertEqual(self.c.about(), {"gb": 4, "max_gb": 64, "used_gb": 4.0})
        self.c.answered("b", 9000)
        self.c.set_gb(0)
        self.assertEqual((self.names(), self.c.due(0)), ([], []))
        self.assertFalse(self.c.ready({"chat_files": "v7"}))

    def test_only_long_chats_are_saved_and_a_stopped_save_stays_to_do(self):
        self.c.answered("short", chat_files.LEAST - 1)
        self.c.answered("long", chat_files.LEAST)
        self.assertEqual((self.c.due(0), self.c.due()), (["long"], []))
        self.assertEqual(self.c.save("long", self.engine(GB, ["stopped"])), "stopped")
        self.assertEqual(self.c.due(0), ["long"])
        self.assertEqual(self.c.save("long", self.engine(GB, ["not held"])), "not held")
        self.assertEqual(self.c.due(0), [])

    def test_a_deleted_chat_leaves_nothing_even_if_its_answer_ends_later(self):
        n = name_of("chat-1")
        put(self.c.folder, n, 1000)
        put(self.root / "mantissa-mistral", n, 1000)
        self.c.forget("chat-1")
        self.c.answered(n, 9000)
        self.assertEqual((self.names(), self.c.due(0)), ([], []))
        self.c.asked(n)                                            # (Undo, then a new message)
        self.c.answered(n, 9000)
        self.assertEqual(self.c.due(0), [n])

    def test_a_file_being_read_when_its_chat_is_deleted_goes_after(self):
        n = name_of("chat-1")
        put(self.c.folder, n, 1000)
        with mock.patch.object(Path, "unlink", side_effect=PermissionError):      # Windows, while the engine reads it
            self.c.forget("chat-1")
        self.assertEqual(len(self.names()), 1)
        self.c.answered(n, 9000)
        self.assertEqual((self.names(), self.c.due(0)), ([], []))

    def test_files_of_another_engine_version_go(self):
        put(self.c.folder, "a", 1000, fmt=7)
        put(self.c.folder, "b", 1000, fmt=8)
        put(self.root / "mantissa-mistral", "c", 1000, fmt=9)        # (another model's: not this engine's to judge)
        (self.c.folder / "broken.chat").write_bytes(b"x")
        self.assertTrue(self.c.ready({"chat_files": "v0000000000000007"}))
        self.assertEqual(self.names(), ["mantissa-mistral/c", "mantissa-qwen/a"])
        for info in (None, {}, {"chat_files": 7}, {"chat_files": "vx"}):
            self.assertFalse(self.c.ready(info))

    def test_names_and_the_option(self):
        self.assertRegex(name_of("chat-1"), r"^[0-9a-f]{32}$")
        self.assertNotEqual(name_of("chat-1"), name_of("chat-2"))
        self.assertEqual([name_of(x) for x in ("", None, 3, "x" * 201)], [None] * 4)
        self.assertEqual([limit_of(x) for x in (None, "9", True, 0, 12, 1000, -3)], [8, 8, 8, 0, 12, 64, 0])


ENGINE = r'''
import os, queue, struct, sys, threading
folder, q = os.environ["MANTISSA_CHAT_DIR"], queue.Queue()
log = open(os.environ["LOG"], "a", buffering=1)
def read():
    for l in sys.stdin:
        log.write(l)
        q.put(l.strip())
    q.put(None)
threading.Thread(target=read, daemon=True).start()
print("INFO chat_files=v0000000000000007")
print("READY 65536 stop", flush=True)
held = ""
while True:
    l = q.get()
    if l is None or l == "QUIT":
        break
    f = l.split()
    if f[:1] == ["SAVE"]:
        if f[1] != held:
            print("SAVED", f[1], 0, 0, 0, 1, "not held", flush=True)
        elif os.environ.get("SLOW") and q.get() == "STOP":
            print("SAVED", f[1], 0, 0, 0, 1, "stopped", flush=True)
        else:
            with open(os.path.join(folder, f[1] + ".chat"), "wb") as h:
                h.write(struct.pack("<8sIIQ", b"MANTCHAT", 1, 1, 7) + b"x" * 1000)
            print("SAVED", f[1], 9000, 1024, 1024, 1, flush=True)
    elif f[:1] == ["GEN"]:
        held = next((x[5:] for x in f if x.startswith("chat=")), "")
        print("T 66", "DONE 1 9000 1.0 1.0 stop 0 0 0", sep="\n", flush=True)
'''


@unittest.skipUnless(os.name == "posix", "the fake engine is a script with a #! line")
class Engine(unittest.TestCase):
    def start(self, **env):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        exe = d / "engine"
        exe.write_text(f"#!{sys.executable}\n" + ENGINE)
        exe.chmod(0o755)
        self.files = ChatFiles(d / "chat-memory", "mantissa-x", 8)
        self.log = d / "log"
        self.log.touch()
        eng = StrataEngine(str(exe), [], env={**os.environ, "MANTISSA_CHAT_DIR": str(self.files.folder), "LOG": str(self.log), **env})
        eng.chat_files = self.files
        self.addCleanup(lambda: (eng.proc.kill(), eng.proc.wait(), eng.proc.stdin.close(), eng.proc.stdout.close()))
        free = mock.patch.object(ChatFiles, "_free", lambda c: 500 * GB)
        free.start()
        self.addCleanup(free.stop)
        return eng

    def ask(self, eng, chat=None):
        got = [t for t in eng.generate([1, 2, 3], 4, {"_chat": name_of(chat)}, threading.Event()) if t is not None]
        self.assertEqual(got, [66])

    def said(self):
        return [" ".join(x for x in line.split() if x.startswith(("GEN", "SAVE", "STOP", "QUIT", "chat=")) or line.startswith("SAVE"))
                for line in self.log.read_text().splitlines()]

    def saved(self):
        return sorted(f.stem for f in self.files.folder.glob("*.chat"))

    def test_another_chat_saves_the_one_before_it_first(self):
        eng, a, b = self.start(), name_of("a"), name_of("b")
        self.ask(eng, "a")
        self.ask(eng, "a")
        self.assertEqual(self.saved(), [])
        self.ask(eng, "b")
        self.assertEqual(self.saved(), [a])
        self.ask(eng)                                              # (an app's request, or the chat's name)
        self.assertEqual(self.saved(), sorted([a, b]))
        self.assertEqual([s.split()[0] for s in self.said()], ["GEN", "GEN", "SAVE", "GEN", "SAVE", "GEN"])
        self.assertEqual(self.said()[0], f"GEN chat={a}")
        self.assertEqual(self.said()[-1], "GEN")

    def test_a_chat_is_saved_once_it_is_quiet(self):
        eng = self.start()
        self.ask(eng, "b")
        self.assertEqual(self.saved(), [])
        svc = Service(eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.chat_files = self.files
        svc.save_quiet_chats()                                     # (just answered)
        self.assertEqual(self.saved(), [])
        with mock.patch.object(ChatFiles, "due", lambda c, idle_s=0: [name_of("b")]):
            with svc.fifo:                                         # (a request runs)
                svc.save_quiet_chats()
            self.assertEqual(self.saved(), [])
            svc.save_quiet_chats()
        self.assertEqual(self.saved(), [name_of("b")])
        self.assertFalse(svc.fifo.locked())

    def test_a_request_that_comes_stops_the_save(self):
        eng = self.start(SLOW="1")
        self.ask(eng, "a")
        n = iter([0, 0, 1, 1])
        eng.save_chats(self.files.due(0), waiting=lambda: next(n))
        self.assertEqual((self.said()[-1], self.saved()), ("STOP", []))
        self.assertEqual(self.files.due(0), [name_of("a")])
        self.ask(eng, "a")                                         # (the engine goes on)

    def test_the_chat_is_saved_before_the_model_goes(self):
        eng = self.start()
        self.ask(eng, "a")
        eng.close()
        self.assertEqual(self.saved(), [name_of("a")])
        self.assertEqual(self.said()[-1], "QUIT")

    def test_off_nothing_is_named_or_saved(self):
        eng = self.start()
        self.files.set_gb(0)
        self.ask(eng, "a")
        self.ask(eng, "b")
        eng.close()
        self.assertEqual([s for s in self.said() if "chat=" in s or "SAVE" in s], [])


class Api(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "</think>\n\nok", max_context=CTX), self.tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.config_path = str(self.d / "mantissa-x.json")
        self.svc.chat_files = ChatFiles(self.d / "chat-memory", "mantissa-x", 8)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def call(self, path, body=None, **headers):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read()
                return r.status, json.loads(raw) if raw.startswith(b"{") else raw
        except urllib.error.HTTPError as e:
            e.close()
            return e.code, None

    def test_the_slider(self):
        put(self.svc.chat_files.folder, "a", 3 * GB)
        self.assertEqual(self.call("/api/chat-files"), (200, {"gb": 8, "max_gb": 64, "used_gb": 3.0}))
        self.assertEqual(self.call("/api/chat-files", {"gb": 2}), (200, {"gb": 2, "max_gb": 64, "used_gb": 0.0}))
        self.assertEqual(json.loads((self.d / APP_OPTIONS).read_text(encoding="utf-8")), {"chat_disk_gb": 2})
        for bad in (-1, 65, 1.5, True, "8", None):
            self.assertEqual(self.call("/api/chat-files", {"gb": bad})[0], 400, bad)
        self.assertEqual(self.call("/api/chat-files", {"gb": 0}, Origin="http://example.com")[0], 403)
        self.assertEqual(self.svc.chat_files.gb, 2)
        self.svc.chat_files = None                                 # (a server without a run config)
        self.assertEqual(self.call("/api/chat-files"), (200, {"gb": None}))

    def test_deleting_a_chat_removes_its_file(self):
        from serve import workspace
        self.svc.workspaces = workspace.Workspaces(self.d / "workspaces")
        f = put(self.svc.chat_files.folder, name_of("chat-1"), 1000)
        self.assertEqual(self.call("/api/files/forget", {"chat": "chat-1"})[0], 200)
        self.assertFalse(f.exists())

    def test_an_incognito_chat_has_no_name(self):
        seen, real = [], self.svc.engine.generate

        def generate(ids, max_new, sampling, cancel, *a, **k):
            seen.append(sampling.get("_chat"))
            return real(ids, max_new, sampling, cancel, *a, **k)
        self.svc.engine.generate = generate
        body = {"model": "x", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
        for more in ({"strata_keep": "chat-1"}, {"strata_keep": "chat-1", "strata_private": True}, {"_chat": "x"}, {}):
            self.assertEqual(self.call("/v1/chat/completions", {**body, **more})[0], 200)
        self.assertEqual(seen, [name_of("chat-1"), None, None, None])


if __name__ == "__main__":
    unittest.main()
