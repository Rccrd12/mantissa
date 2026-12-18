"""Settings > Use on other devices's Same chats everywhere (serve/chat_sync.py): off by default, the newer copy of a chat
kept, a deleted chat's time kept so other browsers delete it too, the folders' latest list, incognito never; and the
server's /api/sync: turned on only from this PC, refused from another device not signed in."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.chat_sync import ChatSync


def chat(cid="c1", at=1000, text="hi", **kw):
    return {"id": cid, "updated": at, "messages": [{"role": "user", "text": text}], **kw}


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.s = ChatSync(self.tmp)

    def test_off_by_default_and_nothing_kept(self):
        self.assertEqual(self.s.index(), {"on": False})
        with self.assertRaises(PermissionError):
            self.s.put(chat())
        self.assertFalse((self.tmp / "chats-sync").exists())

    def test_the_newer_copy_wins(self):
        self.s.set_on(True)
        self.assertTrue(self.s.put(chat(at=1000))["kept"])
        self.assertFalse(self.s.put(chat(at=900, text="old"))["kept"])
        self.assertTrue(self.s.put(chat(at=1000, edited=1500, text="pinned"))["kept"])
        self.assertEqual(self.s.get("c1")["messages"][0]["text"], "pinned")
        self.assertEqual(self.s.index()["chats"], {"c1": {"updated": 1500}})

    def test_a_deleted_chat_stays_deleted_unless_newer_or_undone(self):
        self.s.set_on(True)
        self.s.put(chat(at=1000))
        self.s.delete("c1", 2000)
        self.assertIsNone(self.s.get("c1"))
        self.assertEqual(self.s.index()["chats"]["c1"], {"deleted": 2000})
        self.assertFalse(self.s.put(chat(at=1000))["kept"])      # (a browser that still had it)
        self.assertTrue(self.s.put(chat(at=1000), force=True)["kept"])   # (Undo)
        self.assertIsNotNone(self.s.get("c1"))

    def test_incognito_and_bad_ids_refused(self):
        self.s.set_on(True)
        for bad in (chat(incognito=True), chat(cid="../x"), {"id": "x"}, chat(at=0)):
            with self.assertRaises(ValueError):
                self.s.put(bad)

    def test_folders_latest_list_wins(self):
        self.s.set_on(True)
        self.s.set_folders([{"id": "f1", "name": "A"}], 100)
        self.s.set_folders([{"id": "f2", "name": "old"}], 50)
        ix = self.s.index()
        self.assertEqual((ix["folders"], ix["folders_at"]), ([{"id": "f1", "name": "A"}], 100))

    def test_rev_moves_with_every_change(self):
        self.assertEqual(self.s.rev(), 0)
        self.s.set_on(True)
        self.s.put(chat(at=1))
        a = self.s.rev()
        os.utime(self.tmp / "chats-sync" / "index.json", ns=(1, 1))   # (a coarse clock: the next write must move it)
        self.s.put(chat(at=2))
        self.assertNotEqual(self.s.rev(), 1)
        self.assertGreater(a, 0)

    def test_off_deletes_the_copies(self):
        self.s.set_on(True)
        self.s.put(chat())
        self.s.set_on(False)
        self.assertFalse((self.tmp / "chats-sync").exists())
        self.assertEqual(self.s.index(), {"on": False})


class Server(unittest.TestCase):
    """The real server with the mock engine: /api/sync on this PC."""

    def setUp(self):
        from serve import test_stop as T
        if not T.FAKE_ENGINE:
            self.skipTest("the pack tokenizer needs the regex package")
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        cfg = T.fake_config(self.tmp)
        self.port = T.free_port()
        self.p = T.Proc(T.server_cmd(cfg, self.port) + ["--start-unloaded"], env=dict(os.environ))
        self.addCleanup(self.p.close)
        self.assertTrue(self.p.until("ready: http", 60), self.p.seen)

    def call(self, path, body=None, headers=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, None

    def test_on_this_pc_then_chats_go_and_come(self):
        self.assertEqual(self.call("/api/sync"), (200, {"on": False, "local": True}))
        self.assertEqual(self.call("/api/sync/chat", {"chat": chat()})[0], 409)
        self.assertEqual(self.call("/api/sync/setting", {"on": True}, {"Origin": "http://example.com"})[0], 403)
        self.assertEqual(self.call("/api/sync/setting", {"on": True}), (200, {"on": True}))
        self.assertEqual(self.call("/api/sync/chat", {"chat": chat(at=5)}), (200, {"kept": True, "updated": 5}))
        code, ix = self.call("/api/sync")
        self.assertEqual((code, ix["chats"]), (200, {"c1": {"updated": 5}}))
        self.assertEqual(self.call("/api/sync/chat?id=c1")[1]["chat"]["messages"][0]["text"], "hi")
        self.assertEqual(self.call("/api/sync/delete", {"id": "c1", "at": 9}), (200, {"deleted": 9}))
        self.assertEqual(self.call("/api/sync/chat?id=c1")[0], 404)
        self.assertTrue((self.tmp / "chats-sync" / "index.json").exists())   # (beside the config)
        self.assertTrue(self.call("/api/access")[1]["sync"])
        self.assertGreater(self.call("/metrics?hw=0")[1]["chats_rev"], 0)   # (the page pulls when it moves)

    def test_another_device_not_signed_in_is_refused(self):
        self.call("/api/sync/setting", {"on": True})
        # (a proxy on this PC brought it: forwarding headers make it remote, from the LAN; no protection chosen)
        code, _ = self.call("/api/sync", headers={"X-Forwarded-For": "192.168.1.20"})
        self.assertIn(code, (401, 403))
        code, _ = self.call("/api/sync/setting", {"on": False}, {"X-Forwarded-For": "192.168.1.20"})
        self.assertIn(code, (401, 403))


if __name__ == "__main__":
    unittest.main()
