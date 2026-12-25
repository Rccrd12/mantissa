"""tools/llamacpp.py: the release's files for each computer, their unpacking (nothing outside the folder), which release
a new install gets, a file that is not what GitHub listed, a build that does not start, the swap, its options, and the check
for a newer version.  No network.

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
    NEW = {"version": "1.3.0", "tag": "b13700", "url": "u", "published": None}

    def setUp(self):
        super().setUp()
        env = mock.patch.dict(os.environ, {"MANTISSA_UPDATE_CHECK": "1"})
        env.start()
        self.addCleanup(env.stop)

    def run_it(self, tamper=False, starts=(L.TAG, "b13700"), out=None):
        """install() of releases made here: the pinned one and `out`, the latest GitHub names (None: it can't be asked).
        `starts`: the builds that start on this PC."""
        files, asked, tried = {}, [], []
        for tag in (L.TAG, self.NEW["tag"]):
            for n, inside in zip(L.assets(tag), (L.exe_name(), "cuda-runtime")):
                b = io.BytesIO()
                if n.endswith(".zip"):
                    with zipfile.ZipFile(b, "w") as z:
                        z.writestr(inside, tag)
                else:
                    with tarfile.open(fileobj=b, mode="w:gz") as t:
                        i = tarfile.TarInfo("top/" + inside)
                        i.size = len(tag)
                        t.addfile(i, io.BytesIO(tag.encode()))
                files[f"{tag}/{n}"] = b.getvalue()

        def digests(tag):
            return {n: hashlib.sha256(b"other" if tamper else files[f"{tag}/{n}"]).hexdigest() for n in L.assets(tag)}

        def urlopen(req, timeout=None):
            asked.append(req.full_url)
            return Answer(files["/".join(req.full_url.rsplit("/", 2)[1:])])

        def try_out(home):
            tried.append(L.exe(home).read_text())
            if tried[-1] not in starts:
                raise L.Problem("does not start")
            return "CUDA0: x"
        latest = {"return_value": out} if out else {"side_effect": urllib.error.URLError("no network")}
        with mock.patch.object(L, "DIGESTS", digests(L.TAG)), mock.patch.object(L, "digests_of", digests), \
                mock.patch.object(L.urllib.request, "urlopen", urlopen), mock.patch.object(L, "try_out", try_out), \
                mock.patch.object(L, "latest", **latest):
            return L.install(self.home), asked

    def test_downloaded_checked_and_there_once(self):
        got, asked = self.run_it()
        self.assertEqual((got["tag"], got["version"], got["cuda"], len(asked)), (L.TAG, L.VERSION, True, 2))
        self.assertEqual([p.name for p in self.d.iterdir()], ["build-llama"])
        self.assertEqual(self.run_it()[1], [])

    def test_the_latest_stable_is_taken(self):
        got, asked = self.run_it(out=self.NEW)
        self.assertEqual((got["tag"], got["version"], len(asked)), ("b13700", "1.3.0", 2))

    def test_the_tested_one_when_the_latest_does_not_start(self):
        got, asked = self.run_it(out=self.NEW, starts=(L.TAG,))
        self.assertEqual((got["tag"], got["version"], len(asked)), (L.TAG, L.VERSION, 4))
        self.assertEqual([p.name for p in self.d.iterdir()], ["build-llama"])

    def test_the_tested_one_when_it_is_newer_or_github_is_not_asked(self):
        self.assertEqual(self.run_it(out={**self.NEW, "tag": "b13000", "version": "1.1.0"})[0]["tag"], L.TAG)
        with mock.patch.dict(os.environ, {"MANTISSA_UPDATE_CHECK": "0"}), \
                mock.patch.object(L, "latest", side_effect=AssertionError):
            self.assertEqual(L.newest(), {"tag": L.TAG, "version": L.VERSION})

    def test_a_file_that_is_not_githubs_is_refused(self):
        with self.assertRaises(L.Problem) as e:
            self.run_it(tamper=True)
        self.assertIn("sha256", str(e.exception))
        self.assertIsNone(L.installed(self.home))

    def test_a_build_that_does_not_start_is_not_kept(self):
        for out in (None, self.NEW):
            with self.assertRaises(L.Problem):
                self.run_it(starts=(), out=out)
            self.assertFalse(self.home.exists() or (self.d / "build-llama-new").exists())

    def test_a_swap_that_fails_puts_the_old_one_back(self):
        self.build()
        with mock.patch.object(L.time, "sleep"), self.assertRaises(OSError):
            L.swap(self.d / "not there", self.home, self.d / "old")
        self.assertEqual(L.installed(self.home)["tag"], "b100")


class Options(Folder):
    @unittest.skipIf(os.name == "nt", "a script as the program")
    def test_read_from_its_help(self):
        self.home.mkdir()
        self.assertEqual(L.options(self.home), frozenset())
        L.exe(self.home).write_text("#!/bin/sh\ncat <<'E'\n----- common params -----\n\n"
                                    "-t,    --threads N                      number of CPU threads, see --not-this\n"
                                    "                                        (env: LLAMA_ARG_THREADS)\n"
                                    "-fa,   --flash-attn [on|off|auto]       set it\n"
                                    "--mlock, --no-mlock                     keep the model\nE\n")
        L.exe(self.home).chmod(0o755)
        self.assertEqual(L.options(self.home), {"-t", "--threads", "-fa", "--flash-attn", "--mlock", "--no-mlock"})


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
