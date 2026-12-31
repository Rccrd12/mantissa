"""serve/test_workspace.py - the web app chats' folders of copies (serve/workspace.py), as Lumo's workspace.rs tests
them: what is copied, what stays outside, the reads and changes, the differences and the copy put back.

    python -m unittest serve.test_workspace -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import workspace as W  # noqa: E402


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.home = base / "home"
        (self.home / "Documents").mkdir(parents=True)
        self.doc = self.home / "Documents" / "notes.txt"
        self.doc.write_text("one\ntwo\nthree\n", encoding="utf-8")
        self.own = base / "Mantissa"
        self.own.mkdir()
        (self.own / "remote-access.json").write_text("{}", encoding="utf-8")
        self.spaces = W.Workspaces(base / "Mantissa" / "workspaces", private=(self.own,))

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, name, args, chat="c1", may_copy=True):
        return self.spaces.call(chat, name, args, may_copy)

    def test_copy_read_edit_and_put_back(self):
        r = self.call(W.COPY, {"path": str(self.doc)})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["files"], [["read", "notes.txt", str(self.doc)]])
        self.assertIn("1| one", self.call(W.READ, {"path": "notes.txt"})["text"])
        r = self.call(W.EDIT, {"path": "notes.txt", "old": "two", "new": "TWO"})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["files"][0][:2], ["edited", "notes.txt"])
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "one\ntwo\nthree\n", "the original never changes by itself")
        self.assertIn("(changed)", self.call(W.LIST, {})["text"])
        ws = self.spaces.of("c1")
        d = ws.diff("notes.txt")
        self.assertIn("-two", d["lines"])
        self.assertIn("+TWO", d["lines"])
        self.assertTrue(d["changed"])
        ws.put_back("notes.txt")
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "one\nTWO\nthree\n")
        self.assertFalse(ws.diff("notes.txt")["changed"])
        self.assertIn("Already copied", self.call(W.COPY, {"path": str(self.doc)})["text"])

    def test_put_back_saves_the_original_and_asks_when_it_changed(self):
        self.call(W.COPY, {"path": str(self.doc)})
        self.call(W.EDIT, {"path": "notes.txt", "old": "two", "new": "TWO"})
        ws = self.spaces.of("c1")
        r = ws.put_back("notes.txt")
        self.assertEqual(Path(r["backup"]).read_text(encoding="utf-8"), "one\ntwo\nthree\n")
        self.assertFalse(str(r["backup"]).startswith(str(ws.dir) + os.sep), "the backup is out of the model's folder")
        # the original changed by hand after that: nothing written until the user says so
        self.doc.write_text("one\nmine\nthree\n", encoding="utf-8")
        self.call(W.EDIT, {"path": "notes.txt", "old": "TWO", "new": "2"})
        r = ws.put_back("notes.txt")
        self.assertTrue(r.get("conflict"))
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "one\nmine\nthree\n")
        r = ws.put_back("notes.txt", force=True)
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "one\n2\nthree\n")
        self.assertEqual(Path(r["backup"]).read_text(encoding="utf-8"), "one\nmine\nthree\n")
        self.spaces.forget("c1")
        self.assertFalse(ws.backups.exists())

    def test_paths_stay_inside(self):
        self.call(W.COPY, {"path": str(self.doc)})
        for bad in ("../notes.txt", "a/../../x", str(self.doc), "/etc/passwd", "C:\\Windows\\win.ini",
                    "notes.txt:hidden", "con", "NOTES~1.TXT", "c1.copies.json"):
            r = self.call(W.WRITE, {"path": bad, "content": "x"})
            self.assertFalse(r["ok"], bad)
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "one\ntwo\nthree\n")
        full = str(self.spaces.of("c1").dir / "notes.txt")
        self.assertTrue(self.call(W.READ, {"path": full})["ok"], "the folder's own full path is inside")

    def test_secrets_and_own_data_are_never_copied(self):
        for name in (".ssh/id_rsa", ".env", "my passwords.txt", "server.pem", "recovery-codes.txt"):
            p = self.home / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("secret", encoding="utf-8")
            r = self.call(W.COPY, {"path": str(p)})
            self.assertFalse(r["ok"], name)
            self.assertIn("never opens", r["text"])
        self.assertFalse(self.call(W.COPY, {"path": str(self.own / "remote-access.json")})["ok"])
        self.assertFalse(self.call(W.COPY, {"path": "\\\\server\\share\\a.txt"})["ok"])
        self.assertFalse(self.call(W.COPY, {"path": "relative.txt"})["ok"])

    def test_a_folder_leaves_out_secrets_and_build_output(self):
        proj = self.home / "proj"
        (proj / "src").mkdir(parents=True)
        (proj / "src" / "a.py").write_text("print(1)\n", encoding="utf-8")
        (proj / "node_modules").mkdir()
        (proj / "node_modules" / "x.js").write_text("x", encoding="utf-8")
        (proj / ".env").write_text("KEY=1", encoding="utf-8")
        r = self.call(W.COPY, {"path": str(proj)})
        self.assertTrue(r["ok"], r)
        listing = self.call(W.LIST, {})["text"]
        self.assertIn("proj/src/a.py", listing)
        self.assertNotIn("node_modules", listing)
        self.assertNotIn(".env", listing)
        self.assertIn("proj/src/a.py:1", self.call(W.SEARCH, {"text": "PRINT"})["text"])

    def test_line_numbers_copied_back_go(self):
        r = self.call(W.WRITE, {"path": "new.txt", "content": "1| alpha\n2| beta\n"})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["files"], [["created", "new.txt", None]])
        self.assertEqual((self.spaces.of("c1").dir / "new.txt").read_text(encoding="utf-8"), "alpha\nbeta\n")
        self.assertEqual(W._without_line_numbers("7|Anna|30\n8|Bo|31\n"), None, "data with bars stays as it is")

    def test_a_device_that_may_not_copy(self):
        r = self.call(W.COPY, {"path": str(self.doc)}, may_copy=False)
        self.assertFalse(r["ok"])
        self.assertIn("can't reach", r["text"])

    def test_a_folder_of_the_computer_is_listed_without_copying(self):
        (self.home / "Documents" / "sub").mkdir()
        (self.home / "Documents" / "big.bin").write_bytes(b"x" * 3000)
        (self.home / "Documents" / "my passwords.txt").write_text("s", encoding="utf-8")
        r = self.call(W.LOOK, {"path": str(self.home / "Documents")})
        self.assertTrue(r["ok"], r)
        self.assertIn("1 folder, 2 files", r["text"])
        self.assertIn("sub\\ (folder", r["text"])
        self.assertIn("notes.txt (14 bytes", r["text"])
        self.assertIn("big.bin (2.9 KB", r["text"])
        self.assertNotIn("passwords", r["text"])
        self.assertEqual(r["files"], [])
        self.assertIn("empty", self.call(W.LIST, {})["text"], "nothing is copied")
        self.assertIn("is a file", self.call(W.LOOK, {"path": str(self.doc)})["text"])
        self.assertFalse(self.call(W.LOOK, {"path": str(self.home / ".ssh")})["ok"])
        self.assertFalse(self.call(W.LOOK, {"path": "\\\\server\\share"})["ok"])
        r = self.call(W.LOOK, {"path": str(self.home / "Documents")}, may_copy=False)
        self.assertFalse(r["ok"])
        self.assertIn("can't reach", r["text"])

    def test_a_made_file_is_shown_to_the_page(self):
        self.call(W.WRITE, {"path": "conta.py", "content": "print(1)\n"})
        f = self.spaces.of("c1").content("conta.py")
        self.assertEqual((f["name"], f["text"], f["bytes"]), ("conta.py", "print(1)\n", 9))
        with self.assertRaises(W.WorkspaceError):
            self.spaces.of("c1").content("../x.py")

    def test_chats_have_their_own_folders_and_forget(self):
        self.call(W.COPY, {"path": str(self.doc)}, chat="a")
        self.assertFalse(self.call(W.READ, {"path": "notes.txt"}, chat="b")["ok"])
        self.spaces.forget("a")
        self.assertFalse(self.spaces.of("a").dir.exists())
        self.assertFalse(self.spaces.of("a").manifest_path.exists())

    def test_a_missing_path_says_what_is_there(self):
        r = self.call(W.COPY, {"path": str(self.home / "Documents" / "note.txt")})
        self.assertFalse(r["ok"])
        self.assertIn("notes.txt", r["text"])

    def test_an_answer_written_again_takes_its_files_back(self):
        sp = self.spaces
        self.assertTrue(sp.call("c1", W.COPY, {"path": str(self.doc)}, True, "a1")["ok"])
        sp.call("c1", W.WRITE, {"path": "keep.txt", "content": "first"}, True, "a1")
        folder = sp.of("c1").dir
        # the next answer: two new files, one changed, one deleted
        sp.call("c1", W.WRITE, {"path": "game/one.py", "content": "1"}, True, "a2")
        sp.call("c1", W.WRITE, {"path": "two.py", "content": "2"}, True, "a2")
        sp.call("c1", W.EDIT, {"path": "notes.txt", "old": "two", "new": "TWO"}, True, "a2")
        sp.call("c1", W.DELETE, {"path": "keep.txt"}, True, "a2")
        self.assertEqual(sp.rewind("c1", ["a2"]), 1)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["keep.txt", "notes.txt"])
        self.assertEqual((folder / "notes.txt").read_text(encoding="utf-8"), "one\ntwo\nthree\n")
        self.assertEqual((folder / "keep.txt").read_text(encoding="utf-8"), "first")
        self.assertEqual([e["copy"] for e in sp.of("c1").manifest()], ["notes.txt"])
        # written again three times: only the last one's files stay
        for n in range(3):
            if n:
                sp.rewind("c1", [f"b{n - 1}"])
            sp.call("c1", W.WRITE, {"path": f"try{n}.py", "content": "x"}, True, f"b{n}")
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["keep.txt", "notes.txt", "try2.py"])
        # several at once, the latest undone first
        self.assertEqual(sp.rewind("c1", ["a1", "b2"]), 2)
        self.assertFalse(folder.exists() and any(folder.iterdir()))
        self.assertEqual(sp.of("c1").manifest(), [])

    def test_an_answer_set_aside_comes_back_with_its_files(self):
        sp = self.spaces
        self.assertTrue(sp.call("c1", W.COPY, {"path": str(self.doc)}, True, "a1")["ok"])
        sp.call("c1", W.WRITE, {"path": "keep.txt", "content": "first"}, True, "a1")
        folder = sp.of("c1").dir

        def tree():
            return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in folder.rglob("*") if p.is_file()}
        base = tree()
        # an answer: a new file in a folder, one changed, one deleted, one copied in; and the one after it builds on it
        other = self.doc.with_name("other.txt")
        other.write_text("other", encoding="utf-8")
        sp.call("c1", W.WRITE, {"path": "game/one.py", "content": "1"}, True, "a2")
        sp.call("c1", W.EDIT, {"path": "notes.txt", "old": "two", "new": "TWO"}, True, "a2")
        sp.call("c1", W.DELETE, {"path": "keep.txt"}, True, "a2")
        sp.call("c1", W.COPY, {"path": str(other)}, True, "a2")
        sp.call("c1", W.WRITE, {"path": "game/one.py", "content": "1, later"}, True, "a3")
        first, copies = tree(), [e["copy"] for e in sp.of("c1").manifest()]
        self.assertEqual(sp.rewind("c1", ["a2", "a3"], keep=True), 2)
        self.assertEqual(tree(), base)
        self.assertEqual([e["copy"] for e in sp.of("c1").manifest()], ["notes.txt"])
        # its second version, then back to the first, to the second, and to the first again
        sp.call("c1", W.WRITE, {"path": "game/one.py", "content": "another"}, True, "b2")
        second = tree()
        for _ in range(2):
            self.assertEqual(sp.rewind("c1", ["b2"], keep=True), 1)
            self.assertEqual(sp.restore("c1", ["a2", "a3"]), 2)
            self.assertEqual((tree(), [e["copy"] for e in sp.of("c1").manifest()]), (first, copies))
            sp.rewind("c1", ["a2", "a3"], keep=True)
            self.assertEqual(sp.restore("c1", ["b2"]), 1)
            self.assertEqual(tree(), second)
        # a fork has no version set aside; the question edited: all of them go, the folder as before them
        sp.fork("c1", "f1", {"a1": "n1", "b2": "n2"})
        self.assertEqual(sorted(p.name for p in sp._turns("f1").iterdir()), ["n1", "n2"])
        sp.rewind("c1", ["b2", "a2", "a3"])
        self.assertEqual(tree(), base)
        self.assertEqual([p.name for p in sp._turns("c1").iterdir()], ["a1"])
        self.assertEqual(sp.restore("c1", ["a2", "a3"]), 0)

    def test_a_copy_changed_in_its_answer_goes_when_it_is_written_again(self):
        # copied in and changed by the same answer: written again, the copy goes, so the next one isn't "game (2).html"
        src = Path(self.tmp.name) / "pc" / "game.html"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("dmg:16", encoding="utf-8")
        sp = self.spaces
        sp.call("c3", W.COPY, {"path": str(src)}, True, "a1")
        self.assertTrue(sp.call("c3", W.EDIT, {"path": "game.html", "old": "16", "new": "15"}, True, "a1")["ok"])
        sp.rewind("c3", ["a1"])
        folder = sp.of("c3").dir
        self.assertFalse(folder.exists() and any(folder.iterdir()))
        self.assertEqual(sp.of("c3").manifest(), [])
        r = sp.call("c3", W.COPY, {"path": str(src)}, True, "a2")
        self.assertIn("to game.html", r["text"])

    def test_a_copy_left_behind_is_taken_back(self):
        # a copy an answer written again left without its manifest entry (before 2.1.0): the next copy takes it back
        src = Path(self.tmp.name) / "pc" / "game.html"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("dmg:16", encoding="utf-8")
        ws = self.spaces.of("c4", "a1")
        ws.dir.mkdir(parents=True)
        (ws.dir / "game.html").write_text("dmg:16", encoding="utf-8")
        self.assertIn("to game.html", self.spaces.call("c4", W.COPY, {"path": str(src)}, True, "a1")["text"])
        self.assertEqual([e["copy"] for e in ws.manifest()], ["game.html"])
        self.spaces.rewind("c4", ["a1"])
        self.assertEqual(ws.manifest(), [])
        self.assertTrue((ws.dir / "game.html").is_file())
        # a different file of that name, one the model wrote, stays its own
        (ws.dir / "game.html").write_text("mine", encoding="utf-8")
        self.assertIn("to game (2).html", self.spaces.call("c4", W.COPY, {"path": str(src)}, True, "a2")["text"])

    def test_a_command_is_undone_too(self):
        from unittest import mock
        from serve import sandbox
        self.spaces.call("c9", W.WRITE, {"path": "data.txt", "content": "old"}, True, "a0")

        def fake(command, folder, internet=False, **kw):
            (Path(folder) / "data.txt").write_text("new", encoding="utf-8")
            (Path(folder) / "out").mkdir()
            (Path(folder) / "out" / "x.bin").write_bytes(b"1")
            return sandbox.Ran(command=command, code=0, output="", internet=internet, changed=[("edited", "data.txt")])
        W.ASKS.allowed.add("c9")
        try:
            box = W.ChatTools(None, self.spaces, "c9", True, commands=True, turn="a1")
            with mock.patch.object(sandbox, "run", fake), mock.patch.object(sandbox, "needs_card", lambda *a: False):
                self.assertTrue(box.call(W.RUN, {"command": "python make.py"})["ok"])
        finally:
            W.ASKS.allowed.discard("c9")
        folder = self.spaces.of("c9").dir
        self.spaces.rewind("c9", ["a1"])
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["data.txt"])
        self.assertEqual((folder / "data.txt").read_text(encoding="utf-8"), "old")

    def test_a_junction_is_never_gone_into(self):
        """A junction a command made (to a folder of the PC): os.walk goes into it, as into a folder - the journal
        must not, or writing the answer again deletes and rewrites files there.  (Linux has no junctions: `jn` is a
        folder that _is_link calls a link, as it does a junction on Windows.)"""
        from unittest import mock
        from serve import sandbox
        sp = self.spaces
        sp.call("c8", W.WRITE, {"path": "data.txt", "content": "old"}, True, "a0")
        folder = sp.of("c8").dir
        (folder / "jn").mkdir()
        (folder / "jn" / "victim.txt").write_text("precious", encoding="utf-8")

        def fake(command, folder, internet=False, **kw):
            (Path(folder) / "data.txt").write_text("new", encoding="utf-8")
            (Path(folder) / "jn" / "victim.txt").write_text("the user's edit", encoding="utf-8")   # (on the PC)
            (Path(folder) / "jn" / "new.txt").write_text("the user's new file", encoding="utf-8")
            return sandbox.Ran(command=command, code=0, output="", internet=internet, changed=[("edited", "data.txt")])
        real = W._is_link
        W.ASKS.allowed.add("c8")
        try:
            with mock.patch.object(W, "_is_link", lambda p: Path(p).name == "jn" or real(p)):
                self.assertNotIn("jn/victim.txt", W._everything(folder))
                box = W.ChatTools(None, sp, "c8", True, commands=True, turn="a1")
                with mock.patch.object(sandbox, "run", fake), mock.patch.object(sandbox, "needs_card", lambda *a: False):
                    self.assertTrue(box.call(W.RUN, {"command": "python make.py"})["ok"])
                sp.rewind("c8", ["a1"])
                self.assertEqual((folder / "data.txt").read_text(encoding="utf-8"), "old")
                self.assertEqual((folder / "jn" / "victim.txt").read_text(encoding="utf-8"), "the user's edit")
                self.assertTrue((folder / "jn" / "new.txt").is_file())
                sp.fork("c8", "f8", {})
                self.assertFalse((sp.of("f8").dir / "jn").exists(), "a fork copies no junction's folder")
        finally:
            W.ASKS.allowed.discard("c8")

    def test_an_answer_deleted_on_its_own(self):
        sp = self.spaces
        for turn in ("a1", "a2", "a3"):
            sp.call("c1", W.WRITE, {"path": f"{turn}.py", "content": turn}, True, turn)
        folder = sp.of("c1").dir
        # a2 deleted: its file stays (a3 came after it); a fork after a3 keeps all three
        sp.fork("c1", "f1", {"a1": "b1", "a3": "b3"})
        self.assertEqual(sorted(p.name for p in sp.of("f1").dir.iterdir()), ["a1.py", "a2.py", "a3.py"])
        # a1 written again: a2, deleted before, is undone with it
        self.assertEqual(sp.rewind("c1", ["a1", "a3"], ["a2"]), 3)
        self.assertEqual(list(folder.iterdir()), [])
        # an orphan before the answer written again stays
        for turn in ("x1", "x2"):
            sp.call("c1", W.WRITE, {"path": f"{turn}.py", "content": turn}, True, turn)
        sp.rewind("c1", ["x2"], ["x1"])
        self.assertEqual([p.name for p in folder.iterdir()], ["x1.py"])

    def test_a_fork_takes_the_files_as_they_were(self):
        sp = self.spaces
        sp.call("c1", W.WRITE, {"path": "a.py", "content": "a"}, True, "m2")
        sp.call("c1", W.WRITE, {"path": "b.py", "content": "b"}, True, "m4")
        sp.call("c1", W.WRITE, {"path": "a.py", "content": "a, later"}, True, "m4")
        r = sp.fork("c1", "f1", {"m1": "n1", "m2": "n2"})
        self.assertEqual(r["files"], 1)
        f = sp.of("f1").dir
        self.assertEqual([p.name for p in f.iterdir()], ["a.py"])
        self.assertEqual((f / "a.py").read_text(encoding="utf-8"), "a")
        self.assertEqual(len(list(sp.of("c1").dir.iterdir())), 2)          # the chat's own folder stays
        sp.rewind("f1", ["n2"])                                             # the fork's answer, written again
        self.assertEqual(list(f.iterdir()), [])
        sp.forget("f1")
        self.assertFalse((sp.root / ("f1" + W.TURNS_SUFFIX)).exists())

    def test_chat_tools_route_and_rounds(self):
        box = W.ChatTools(None, self.spaces, "c1", True)
        self.assertEqual(set(box.routes()), set(W.NAMES))
        self.assertIsNone(box.settings["max_rounds"])                  # no limit on rounds of tools
        r = box.call(W.LIST, {})
        self.assertTrue(r["ok"])
        self.assertEqual(box.routes()[W.LIST][0].name, "files")

    def test_a_command_waits_for_the_click(self):
        """Ask: a command in the sandbox runs without a card; one that wants the internet waits for the click.  Run
        never asks, Chat offers no command (serve/agent.py)."""
        import threading
        from unittest import mock
        from serve import sandbox
        ran = []

        def fake(command, folder, internet=False, **kw):
            ran.append((command, internet))
            (Path(folder) / "out.txt").write_text("4", encoding="utf-8")
            return sandbox.Ran(command=command, code=0, output="4", internet=internet, changed=[("created", "out.txt")])
        box = W.ChatTools(None, self.spaces, "c9", True, commands=True)
        self.assertIn(W.RUN, box.routes())
        with mock.patch.object(sandbox, "run", fake):
            r = box.call(W.RUN, {"command": "type a.txt"})       # offline: no card
            self.assertTrue(r["ok"])
            self.assertEqual(r["files"][0][:2], ["created", "out.txt"])
            for answer, runs in (("deny", False), ("once", True)):
                box.begin(f"k-{answer}")
                result = {}
                t = threading.Thread(target=lambda: result.update(
                    box.call(W.RUN, {"command": "npm install x", "reason": "x", "internet": True})))
                t.start()
                for _ in range(100):
                    if box.asking and not box.asking.get("running"):
                        break
                    threading.Event().wait(0.02)
                self.assertEqual(box.asking["command"], "npm install x")
                self.assertTrue(W.ASKS.answer("c9", f"k-{answer}", answer))
                t.join(5)
                self.assertEqual(result["ok"], runs)
                self.assertIsNone(box.asking)
            self.assertEqual(ran, [("type a.txt", False), ("npm install x", True)])
            run = W.ChatTools(None, self.spaces, "c9", True, commands=True, mode="run")
            self.assertTrue(run.call(W.RUN, {"command": "npm install y", "internet": True})["ok"])   # Run: no card
            self.assertFalse(W.ASKS.answer("c9", "nobody", "once"))
        chat = W.ChatTools(None, self.spaces, "c9", True, commands=True, mode="chat")
        self.assertNotIn(W.RUN, chat.routes())
        self.assertNotIn(W.EDIT, chat.routes())
        self.assertIn(W.READ, chat.routes())
        self.assertFalse(chat.call(W.WRITE, {"path": "a.txt", "content": "x"})["ok"])

    def test_commands_stop_after_the_sandbox_refuses_them(self):
        """A model whose pip install the sandbox refused tried again and again, each with its card: after REFUSED_MAX
        refused commands in a row the answer runs none, and asks nothing."""
        from unittest import mock
        from serve import sandbox
        ran = []

        def fake(command, folder, internet=False, **kw):
            ran.append(command)
            out = "ok" if command == "echo ok" else "ERROR: [Errno 13] Permission denied: 'x.whl.metadata'"
            return sandbox.Ran(command=command, code=0 if out == "ok" else 1, output=out, internet=internet)
        box = W.ChatTools(None, self.spaces, "c8", True, commands=True, mode="run")
        with mock.patch.object(sandbox, "run", fake):
            box.call(W.RUN, {"command": "pip install a"})
            box.call(W.RUN, {"command": "echo ok"})                 # one that works starts the count again
            for i in range(W.REFUSED_MAX):
                self.assertIn("refused something", box.call(W.RUN, {"command": f"pip install b{i}"})["text"])
            r = box.call(W.RUN, {"command": "pip install c"})
            self.assertFalse(r["ok"])
            self.assertIn("tell the user", r["text"])
            self.assertIsNone(box.asking)
        self.assertEqual(ran, ["pip install a", "echo ok"] + [f"pip install b{i}" for i in range(W.REFUSED_MAX)])
        fresh = W.ChatTools(None, self.spaces, "c8", True, commands=True, mode="run")   # the next answer runs again
        with mock.patch.object(sandbox, "run", fake):
            self.assertTrue(fresh.call(W.RUN, {"command": "echo ok"})["ok"])

    def test_note(self):
        m = W.with_note([{"role": "user", "content": "hi"}], W.system_note(self.home))
        self.assertEqual(m[0]["role"], "system")
        self.assertIn(f"Documents {self.home / 'Documents'}", m[0]["content"])
        m = W.with_note([{"role": "system", "content": "Be brief."}], "Note.")
        self.assertEqual(m[0]["content"], "Be brief.\n\nNote.")


class ServerLoop(unittest.TestCase):
    """The web app's chat (`"strata_files": true` and its id): the model copies a file of this PC and reads it in the
    server's tool loop, the answer names the copies it changed, and the page writes one over its original."""

    def setUp(self):
        import urllib.request  # noqa: F401
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service, serve
        from serve.test_mcp import ScriptedEngine, call_script
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.doc = base / "home" / "notes.txt"
        self.doc.parent.mkdir()
        self.doc.write_text("alpha\n", encoding="utf-8")
        self.call_script = call_script
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, [call_script(W.COPY, path=str(self.doc)),
                                           call_script(W.WRITE, path="notes.txt", content="beta"),
                                           "</think>\n\nThe copy now says beta."],
                                     max_context=16384)   # (byte tokens: the tools' prompt is long)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).resolve().parents[1] / "serve/chat_template.jinja"))
        self.svc.workspaces = W.Workspaces(base / "workspaces")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def post(self, path, body):
        import urllib.error
        import urllib.request
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def test_copy_change_and_put_back(self):
        code, text = self.post("/v1/chat/completions", {"model": "m", "stream": True, "strata_files": True,
                                                         "strata_chat": "chat-1",
                                                         "messages": [{"role": "user", "content": "fix my notes"}]})
        self.assertEqual(code, 200, text)
        events = [json.loads(l[6:])["strata_mcp"] for l in text.splitlines()
                  if l.startswith("data: {") and "strata_mcp" in json.loads(l[6:])]
        results = [e for e in events if e["event"] == "result"]
        self.assertEqual(len(results), 2, events)
        self.assertTrue(all(r["ok"] for r in results), results)
        self.assertEqual(results[1]["files"], [["edited", "notes.txt", str(self.doc)]])
        first = self.engine.prompt_text(0)
        self.assertIn('"name": "workspace_copy"', first)
        self.assertIn('"name": "computer_list"', first)
        self.assertIn("You can't open or change the user's files yourself", first)
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "alpha\n", "nothing on the PC changes by itself")
        code, text = self.post("/api/files/diff", {"chat": "chat-1", "path": "notes.txt"})
        self.assertEqual(code, 200, text)
        self.assertIn("+beta", json.loads(text)["lines"])
        code, text = self.post("/api/files/put_back", {"chat": "chat-1", "path": "notes.txt"})
        self.assertEqual(code, 200, text)
        self.assertEqual(self.doc.read_text(encoding="utf-8"), "beta")
        code, _ = self.post("/api/files/forget", {"chat": "chat-1"})
        self.assertEqual(code, 200)
        self.assertFalse((Path(self.tmp.name) / "workspaces" / "chat-1").exists())

    def test_clear_forgets_every_chat_over_http(self):
        root = Path(self.tmp.name) / "workspaces"
        for chat in ("chat-7", "chat-8", "chat-9"):
            folder = self.svc.workspaces.of(chat).dir
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "notes.txt").write_text("beta", encoding="utf-8")
        kept = lambda: sorted(p.name for p in root.iterdir() if p.is_dir() and p.name in ("chat-7", "chat-8", "chat-9"))
        self.assertEqual(kept(), ["chat-7", "chat-8", "chat-9"])
        self.assertEqual(self.post("/api/files/forget", {"chats": ["chat-7", "chat-8"]})[0], 200)
        self.assertEqual(kept(), ["chat-9"])
        self.assertEqual(self.post("/api/files/forget", {"chats": []})[0], 200)
        self.assertEqual(self.post("/api/files/forget", {"chats": ["chat-9", 3]})[0], 400)
        self.assertEqual(kept(), ["chat-9"])

    def test_the_page_changes_version_over_http(self):
        self.post("/v1/chat/completions", {"model": "m", "stream": True, "strata_files": True, "strata_chat": "chat-3",
                                            "strata_turn": "a1", "messages": [{"role": "user", "content": "fix my notes"}]})
        copy = self.svc.workspaces.of("chat-3").dir / "notes.txt"
        self.assertEqual(copy.read_text(encoding="utf-8"), "beta")
        code, text = self.post("/api/files/rewind", {"chat": "chat-3", "turns": ["a1"], "keep": True})
        self.assertEqual((code, json.loads(text)), (200, {"undone": 1}))
        self.assertFalse(copy.exists())
        code, text = self.post("/api/files/rewind", {"chat": "chat-3", "turns": [], "keep": True, "back": ["a1"]})
        self.assertEqual((code, json.loads(text)), (200, {"undone": 0, "restored": 1}))
        self.assertEqual(copy.read_text(encoding="utf-8"), "beta")

    def repeat_listing(self, guard: bool):
        from serve import agent as A
        self.svc.loop_guard = guard
        from serve.server import ByteTokenizer
        from serve.test_mcp import ScriptedEngine
        self.engine = self.svc.engine = ScriptedEngine(
            ByteTokenizer(), [self.call_script(W.LIST, path="") for _ in range(10)] + ["</think>\n\nDone."],
            max_context=65536)
        code, text = self.post("/v1/chat/completions", {"model": "m", "stream": True, "strata_files": True,
                                                         "strata_chat": "chat-2", "max_tokens": 400,
                                                         "messages": [{"role": "user", "content": "look"}]})
        self.assertEqual(code, 200, text)
        self.assertNotIn('"error"', text)
        events = [json.loads(l[6:])["strata_mcp"] for l in text.splitlines()
                  if l.startswith("data: {") and "strata_mcp" in json.loads(l[6:])]
        return A, events

    def test_the_same_call_again_and_again(self):
        """The agent's repeat guard (its note is the module's stuck_note: `agent` in the tool loop is the turn's
        Agent, which has none) - and with the loop guard off, the tools stop at agent.GIVE_UP."""
        A, events = self.repeat_listing(False)
        self.assertEqual(sum(e["event"] == "stuck" for e in events), 1, events)
        self.assertIn(A.stuck_note(), self.engine.prompt_text(3))
        self.assertEqual(sum(e["event"] == "call" for e in events), A.GIVE_UP)
        self.assertIn({"event": "limit", "max_rounds": A.GIVE_UP, "why": "repeat"}, events)

    def test_the_same_call_with_the_loop_guard(self):
        A, events = self.repeat_listing(True)                     # (the server's own guard: blocked before GIVE_UP)
        self.assertEqual(sum(e["event"] == "stuck" for e in events), 1, events)
        self.assertLessEqual(sum(e["event"] == "call" for e in events), A.GIVE_UP)

    def test_plain_requests_get_no_folder(self):
        code, text = self.post("/v1/chat/completions", {"model": "m", "stream": False,
                                                         "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200, text)
        self.assertNotIn("workspace_copy", self.engine.prompt_text(0))


if __name__ == "__main__":
    unittest.main()
