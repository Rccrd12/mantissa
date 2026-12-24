"""tools/llamacpp.py: the release's files for each computer, their unpacking (nothing outside the folder), a file that is
not what GitHub listed, a build that does not start, the swap, and the check for a newer version.  No network.

    python -m unittest tools.test_llamacpp
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llamacpp as L  # noqa: E402


class Answer(io.BytesIO):
    status = 200

    def __init__(self, data: bytes):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.home = self.d / "build-llama"

    def build(self, home=None, tag="b100", version="1.0.0"):
        home = home or self.home
        home.mkdir()
        L.exe(home).write_text(tag)
        (home / "BUILD.json").write_text(json.dumps({"tag": tag, "version": version}))


class Release(unittest.TestCase):
    def test_every_computers_files_are_pinned(self):
        for system, machine in (("Windows", "AMD64"), ("Linux", "x86_64"), ("Linux", "aarch64")):
            for n in L.assets(L.TAG, system, machine):
                self.assertRegex(L.DIGESTS.get(n, ""), r"^[0-9a-f]{64}$", n)
        self.assertIn("no CUDA build", L.unsupported("Darwin", "arm64"))
        with self.assertRaises(L.Problem):
            L.assets(L.TAG, "Darwin", "arm64")

    def test_the_latest_stable_names_its_build(self):
        rel = {"tag_name": "v1.3.0", "published_at": "2026-12-20T00:00:00Z"}

        def get(url, timeout=15):
            return Answer(b"b13700\n" if url.endswith("nightly-tag.txt") else json.dumps(rel).encode())
        with mock.patch.object(L, "_get", get):
            got = L.latest()
            self.assertEqual((got["version"], got["tag"]), ("1.3.0", "b13700"))
            rel["tag_name"] = "b13701"
            with self.assertRaises(L.Problem):
                L.latest()

    def test_numbers_and_names(self):
        self.assertGreater(L.number("b13368"), L.number("b9999"))
        self.assertEqual((L.number("x"), L.shown({"tag": "b5"}), L.shown({"tag": "b5", "version": "1.2.0"})), (0, "b5", "v1.2.0"))
        self.assertTrue(L.is_llama(r"C:\x\llama-server.exe") and L.is_llama("/x/llama-server"))
        self.assertFalse(L.is_llama("/x/mantissa"))


class Architectures(Folder):
    def test_a_newer_build_says_what_it_runs(self):
        lib = "llama.dll" if os.name == "nt" else "libllama.so.0.1"
        self.assertTrue(L.runs("llama", self.home))                               # (the pinned release's)
        self.assertFalse(L.runs("newthing", self.home))
        for tag, want in ((L.TAG, False), (f"b{L.number(L.TAG) + 1}", True)):
            home = self.d / tag
            self.build(home, tag)
            (home / lib).write_bytes(b"\0qwen3\0newthing\0xotherthing\0")
            self.assertEqual(L.runs("newthing", home), want)
            self.assertFalse(L.runs("otherthing", home) or L.runs("..", home) or L.runs(None, home))


class Unpack(Folder):
    def test_a_zip_stays_in_its_folder(self):
        z, out = self.d / "a.zip", self.d / "out"
        out.mkdir()
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("llama-server.exe", "x")
            f.writestr("../../evil.txt", "x")
            f.writestr("sub/ggml.dll", "x")
        L._unpack(z, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["evil.txt", "ggml.dll", "llama-server.exe"])
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), ["a.zip", "out"])

    @unittest.skipIf(os.name == "nt", "links and modes")
    def test_a_tar_keeps_its_links_and_none_that_leave(self):
        t, out = self.d / "a.tar.gz", self.d / "out"
        out.mkdir()
        with tarfile.open(t, "w:gz") as f:
            def add(name, link=None, mode=0o644):
                i = tarfile.TarInfo(name)
                i.mode = mode
                if link:
                    i.type, i.linkname = tarfile.SYMTYPE, link
                    f.addfile(i)
                else:
                    i.size = 1
                    f.addfile(i, io.BytesIO(b"x"))
            add("llama-b1/llama-server", mode=0o755)
            add("llama-b1/libggml.so", "libggml.so.1")
            add("llama-b1/libggml.so.1")
            add("llama-b1/bad.so", "/etc/passwd")
            add("llama-b1/bad2.so", "../x")
        L._unpack(t, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["libggml.so", "libggml.so.1", "llama-server"])
        self.assertTrue(os.access(out / "llama-server", os.X_OK) and (out / "libggml.so").read_text() == "x")


class Install(Folder):
    def run_it(self, tamper=False, starts=True):
        """install() of a release made here."""
        files, asked = {}, []
        for n, inside in zip(L.assets(L.TAG), (L.exe_name(), "cuda-runtime")):
            b = io.BytesIO()
            if n.endswith(".zip"):
                with zipfile.ZipFile(b, "w") as z:
                    z.writestr(inside, "x")
            else:
                with tarfile.open(fileobj=b, mode="w:gz") as t:
                    i = tarfile.TarInfo("top/" + inside)
                    i.size = 1
                    t.addfile(i, io.BytesIO(b"x"))
            files[n] = b.getvalue()
        digests = {n: hashlib.sha256(b"other" if tamper else x).hexdigest() for n, x in files.items()}

        def urlopen(req, timeout=None):
            asked.append(req.full_url)
            return Answer(files[req.full_url.rsplit("/", 1)[1]])
        with mock.patch.object(L, "DIGESTS", digests), mock.patch.object(L.urllib.request, "urlopen", urlopen), \
                mock.patch.object(L, "try_out", return_value="CUDA0: x", side_effect=None if starts else L.Problem("does not start")):
            return L.install(self.home), asked

    def test_downloaded_checked_and_there_once(self):
        got, asked = self.run_it()
        self.assertEqual((got["tag"], got["version"], got["cuda"], len(asked)), (L.TAG, L.VERSION, True, 2))
        self.assertEqual([p.name for p in self.d.iterdir()], ["build-llama"])
        self.assertEqual(self.run_it()[1], [])

    def test_a_file_that_is_not_githubs_is_refused(self):
        with self.assertRaises(L.Problem) as e:
            self.run_it(tamper=True)
        self.assertIn("sha256", str(e.exception))
        self.assertIsNone(L.installed(self.home))

    def test_a_build_that_does_not_start_is_not_kept(self):
        with self.assertRaises(L.Problem):
            self.run_it(starts=False)
        self.assertFalse(self.home.exists() or (self.d / "build-llama-new").exists())

    def test_a_swap_that_fails_puts_the_old_one_back(self):
        self.build()
        with mock.patch.object(L.time, "sleep"), self.assertRaises(OSError):
            L.swap(self.d / "not there", self.home, self.d / "old")
        self.assertEqual(L.installed(self.home)["tag"], "b100")


class Newer(Folder):
    OUT = {"version": "1.1.0", "tag": "b120", "url": "u", "published": None}

    def setUp(self):
        super().setUp()
        env = mock.patch.dict(os.environ, {"MANTISSA_UPDATE_CHECK": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_asked_every_six_hours_and_when_told(self):
        self.build()
        u = L.Updates(self.home)
        with mock.patch.object(L, "latest", return_value=self.OUT) as ask:
            self.assertTrue(u.check()["newer"])
            u.check()
            self.assertEqual(ask.call_count, 1)
            u.check(force=True)
            self.assertEqual(ask.call_count, 2)

    def test_not_asked_without_llama_cpp_or_when_off(self):
        with mock.patch.object(L, "latest", side_effect=AssertionError):
            self.assertIsNone(L.Updates(self.home).check()["installed"])
            self.build()
            with mock.patch.dict(os.environ, {"MANTISSA_UPDATE_CHECK": "0"}):
                self.assertFalse(L.Updates(self.home).check()["enabled"])

    def test_offline_is_said_and_asked_again_later(self):
        self.build()
        u = L.Updates(self.home)
        with mock.patch.object(L, "latest", side_effect=urllib.error.URLError("no network")) as ask:
            got = u.check()
            u.check()
        self.assertEqual((got["newer"], "could not be reached" in got["error"], ask.call_count), (False, True, 1))

    def test_an_older_stable_is_not_newer(self):
        self.build(tag="b200")
        u = L.Updates(self.home)
        u.latest = self.OUT
        self.assertFalse(u.newer())
        with self.assertRaises(ValueError):
            u.start(None)


if __name__ == "__main__":
    unittest.main()
