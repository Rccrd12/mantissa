"""serve/test_zim.py - the offline library (serve/zim.py): .zim files read where they are through libzim, searched with
their own index, their articles cut into passages ranked against the question, named "Wikipedia (ZIM)" with a link to
this server's /zim/ page (shown in a sandbox, no scripts); the files kept in zim.json and added only from this PC; the
tool loop giving offline_search with the web search off, and the library answering web_search when the web can't be
reached.  A tiny ZIM is written for the tests with libzim's own writer; without libzim they are skipped.

    python -m unittest serve.test_zim -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import websearch as W  # noqa: E402
from serve import zim as Z  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_mcp import ScriptedEngine, call_script  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ARTICLES = [
    ("Main_Page", "Main Page", "<p>Welcome to the offline encyclopedia.</p>"),
    ("Albert_Einstein", "Albert Einstein",
     "<script>document.title = 'not text'</script><p>Albert Einstein was a German-born theoretical physicist who "
     "developed the theory of relativity. He received the 1921 Nobel Prize in Physics for the photoelectric "
     "effect.</p><p>He was born in Ulm in 1879 and died in Princeton in 1955.</p>"),
    ("Relativity", "Theory of relativity",
     "<p>The theory of relativity comprises special relativity and general relativity, proposed by Einstein in 1905 "
     "and 1915.</p>"),
    ("Carbonara", "Carbonara",
     "<p>Carbonara is a Roman pasta dish made with eggs, pecorino romano, guanciale and black pepper.</p>"),
]


def write_zim(path: Path, title="Wikipedia"):
    from libzim.writer import Creator, Hint, Item, StringProvider

    class Page(Item):
        def __init__(self, p, t, body):
            self.p, self.t = p, t
            self.body = f"<html><head><title>{t}</title></head><body>{body}</body></html>"

        def get_path(self):
            return self.p

        def get_title(self):
            return self.t

        def get_mimetype(self):
            return "text/html"

        def get_contentprovider(self):
            return StringProvider(self.body)

        def get_hints(self):
            return {Hint.FRONT_ARTICLE: True}

    with Creator(str(path)).config_indexing(True, "eng") as c:
        c.set_mainpath("Main_Page")
        for a in ARTICLES:
            c.add_item(Page(*a))
        c.add_redirection("Einstein", "Einstein", "Albert_Einstein", {Hint.FRONT_ARTICLE: True})
        for k, v in (("Title", title), ("Name", "wikipedia_en_test"), ("Date", "2026-11-01"), ("Language", "eng"),
                     ("Description", "A test"), ("Creator", "Mantissa"), ("Publisher", "Mantissa")):
            c.add_metadata(k, v)


@unittest.skipUnless(Z.available(), "libzim is not installed")
class Library(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.zim = cls.dir / "wikipedia_en_test.zim"
        with mock.patch("sys.stdout"):            # (the writer's own progress lines)
            write_zim(cls.zim)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.saved = self.dir / "zim.json"
        self.saved.unlink(missing_ok=True)
        Z.library = Z.Library(self.saved)
        self.addCleanup(setattr, Z, "library", Z.Library())

    def test_a_file_added_is_kept_with_what_settings_shows(self):
        out = Z.library.add(str(self.zim))
        f = out["files"][0]
        self.assertEqual((f["id"], f["title"], f["date"], f["articles"], f["fulltext"], f["error"]),
                         ("wikipedia_en_test", "Wikipedia", "2026-11-01", 5, True, ""))
        self.assertEqual(json.loads(self.saved.read_text())["files"], [str(self.zim.resolve())])
        again = Z.Library(self.saved)
        self.assertEqual([b.id for b in again.ready()], ["wikipedia_en_test"])
        self.assertEqual(Z.library.remove("wikipedia_en_test")["files"], [])
        self.assertEqual(json.loads(self.saved.read_text())["files"], [])

    def test_what_is_not_a_readable_zim_file_is_refused(self):
        for bad, said in ((str(self.dir / "missing.zim"), "no file"), (str(self.saved.with_suffix(".txt")), "not a .zim"),
                          ("", "path"), ("a\nb.zim", "path")):
            with self.assertRaises(ValueError) as e:
                Z.library.add(bad)
            self.assertIn(said, str(e.exception))
        broken = self.dir / "broken.zim"
        broken.write_bytes(b"not a zim file at all")
        with self.assertRaises(ValueError) as e:
            Z.library.add(str(broken))
        self.assertIn("can't read", str(e.exception))
        Z.library.add(str(self.zim))
        with self.assertRaises(ValueError):
            Z.library.add(str(self.zim))

    def test_a_file_gone_since_is_shown_with_why_and_not_searched(self):
        self.saved.write_text(json.dumps({"files": [str(self.dir / "gone.zim"), str(self.zim)]}))
        lib = Z.Library(self.saved)
        st = lib.state()["files"]
        self.assertTrue(st[0]["error"])
        self.assertEqual([b.title for b in lib.ready()], ["Wikipedia"])

    def test_the_search_gives_ranked_passages_named_as_their_source_with_links(self):
        Z.library.add(str(self.zim))
        text = Z.search("Nobel Prize physics", "http://127.0.0.1:8080")
        self.assertIn("[1] Albert Einstein\nSource: Wikipedia (ZIM)\nhttp://127.0.0.1:8080/zim/wikipedia_en_test/Albert_Einstein", text)
        self.assertIn("1921 Nobel Prize", text)
        self.assertNotIn("not text", text)
        self.assertNotIn("Carbonara", text)

    def test_a_query_with_a_word_too_many_still_finds_the_articles(self):
        Z.library.add(str(self.zim))
        text = Z.search("Einstein relativity 1905", "http://h")
        self.assertIn("Theory of relativity", text)
        self.assertIn("Albert Einstein", text)

    def test_nothing_found_says_so(self):
        Z.library.add(str(self.zim))
        self.assertIn("Nothing in the offline library (Wikipedia (ZIM))", Z.search("zzzqqq", ""))
        with self.assertRaises(Z.ZimError):
            Z.search("", "")

    def test_an_article_is_read_by_its_link_redirects_followed(self):
        Z.library.add(str(self.zim))
        text = Z.read("http://127.0.0.1:8080/zim/wikipedia_en_test/Einstein")
        self.assertTrue(text.startswith("Albert Einstein\nSource: Wikipedia (ZIM)\n"), text)
        self.assertIn("born in Ulm", text)
        self.assertTrue(Z.is_link("http://x:1/zim/wikipedia_en_test/Relativity"))
        self.assertFalse(Z.is_link("https://en.wikipedia.org/wiki/Relativity"))
        with self.assertRaises(Z.ZimError):
            Z.read("http://x/zim/other/Relativity")
        with self.assertRaises(Z.ZimError):
            Z.read("http://x/zim/wikipedia_en_test/Nowhere")

    def test_the_tool_call_answers_as_the_tool_loop_expects(self):
        Z.library.add(str(self.zim))
        r = Z.call(Z.SEARCH, {"query": "carbonara"}, "http://h")
        self.assertTrue(r["ok"])
        self.assertIn("guanciale", r["text"])
        self.assertFalse(Z.call(Z.SEARCH, {}, "")["ok"])
        self.assertIn("(Wikipedia)", Z.tools()[0]["description"])


class Install(unittest.TestCase):
    """Install (Settings): libzim from PyPI on the user's click, a download that isn't the pinned wheel refused."""

    def test_a_download_that_is_not_the_expected_wheel_is_refused(self):
        class Body:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n):
                return b"not the wheel"
        with tempfile.TemporaryDirectory() as site, \
                mock.patch.object(Z, "available", return_value=False), \
                mock.patch.object(Z.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(Z, "installable", return_value=True), \
                mock.patch.object(Z.sys, "path", [site.rstrip("/") + "/site-packages"]), \
                mock.patch.object(Z.urllib.request, "urlopen", return_value=Body()):
            Path(site, "site-packages").mkdir()
            with self.assertRaises(ValueError) as e:
                Z.install()
            self.assertIn("not the expected file", str(e.exception))
            self.assertEqual(list(Path(site, "site-packages").iterdir()), [])


@unittest.skipUnless(Z.available(), "libzim is not installed")
class Server(unittest.TestCase):
    """The tool loop and the HTTP side: offline_search with the web search off, the library answering web_search when
    the web fails, the article pages and Settings' /api/zim."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.zim = Path(cls.tmp.name) / "wikipedia_en_test.zim"
        with mock.patch("sys.stdout"):
            write_zim(cls.zim)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        Z.library = Z.Library()
        Z.library.add(str(self.zim))
        self.addCleanup(setattr, Z, "library", Z.Library())

    def start(self, *scripts):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts))
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body, path="/v1/chat/completions"):
        body = {"model": "m", "messages": [{"role": "user", "content": "who?"}], "stream": True, **body}
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return [json.loads(line[6:]) for line in r.read().decode().splitlines() if line.startswith("data: {")]

    def test_with_the_web_search_off_the_model_searches_the_library(self):
        self.start(call_script("offline_search", query="Nobel physics"), "</think>\n\nEinstein.")
        cs = self.post({"strata_zim": True})
        ev = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([e["event"] for e in ev], ["start", "call", "result"])
        self.assertIn('"name": "offline_search"', self.engine.prompt_text(0))
        self.assertNotIn('"name": "web_search"', self.engine.prompt_text(0))
        self.assertIn("Source: Wikipedia (ZIM)", self.engine.prompt_text(1))
        self.assertIn(f"{self.base}/zim/wikipedia_en_test/Albert_Einstein", self.engine.prompt_text(1))

    def test_with_the_web_search_on_the_library_answers_when_the_web_fails(self):
        self.start(call_script("web_search", query="Nobel physics"), "</think>\n\nEinstein.")
        with mock.patch.object(W, "find", side_effect=W.WebError("The web search engines gave no results (Bing didn't "
                                                                 "answer). Tell the user the web search didn't work")):
            self.post({"strata_web": True, "strata_zim": True})
        self.assertNotIn('"name": "offline_search"', self.engine.prompt_text(0))
        after = self.engine.prompt_text(1)
        self.assertIn("The web search didn't work (The web search engines gave no results (Bing didn't answer).)", after)
        self.assertIn("Source: Wikipedia (ZIM)", after)

    def test_web_fetch_reads_the_librarys_own_links(self):
        link = "http://127.0.0.1:1/zim/wikipedia_en_test/Albert_Einstein"
        self.start(call_script("web_fetch", url=link), "</think>\n\nUlm.")
        self.post({"strata_web": True, "strata_zim": True})
        self.assertIn("born in Ulm", self.engine.prompt_text(1))

    def test_without_asking_no_library_tools(self):
        self.start("</think>\n\nhi")
        self.post({})
        self.assertNotIn("offline_search", self.engine.prompt_text(0))
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            self.assertTrue(json.loads(r.read())["zim"])

    def test_an_article_page_is_served_in_a_sandbox(self):
        self.start("</think>\n\nhi")
        with urllib.request.urlopen(self.base + "/zim/wikipedia_en_test/Einstein", timeout=10) as r:
            self.assertTrue(r.url.endswith("/zim/wikipedia_en_test/Albert_Einstein"), r.url)
            csp = r.headers["Content-Security-Policy"]
            body = r.read().decode()
        self.assertIn("sandbox", csp)
        self.assertIn("script-src 'none'", csp)
        self.assertIn("born in Ulm", body)
        with urllib.request.urlopen(self.base + "/zim/wikipedia_en_test/", timeout=10) as r:
            self.assertTrue(r.url.endswith("/Main_Page"), r.url)
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(self.base + "/zim/nobody/Main_Page", timeout=10)
        self.assertEqual(e.exception.code, 404)

    def test_settings_lists_adds_and_removes_files(self):
        self.start("</think>\n\nhi")
        with urllib.request.urlopen(self.base + "/api/zim", timeout=10) as r:
            st = json.loads(r.read())
        self.assertEqual([f["title"] for f in st["files"]], ["Wikipedia"])

        def post(body):
            req = urllib.request.Request(self.base + "/api/zim", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read())
        self.assertEqual(post({"remove": "wikipedia_en_test"})["files"], [])
        self.assertEqual(post({"add": str(self.zim)})["files"][0]["id"], "wikipedia_en_test")
        with self.assertRaises(urllib.error.HTTPError) as e:
            post({"add": str(self.zim)})
        self.assertEqual(e.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
