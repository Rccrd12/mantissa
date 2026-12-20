"""serve/test_websearch.py - the web app's web search (serve/websearch.py): Bing's and
Bing News' pages read, results that ignore the question told apart, pages turned into ranked passages, only public
addresses opened, the search services with the user's key (asked first, the free search when they fail, the key never
shown to a page), and the tool loop running web_search for a request that asks (`"strata_web"`) with no MCP server.
No network: the engines' pages are samples kept in the tests.

    python -m unittest serve.test_websearch -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import websearch as W  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_mcp import ScriptedEngine, call_script  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def hits(rows):
    return [W.Hit(t, f"https://{len(t)}.example/", s) for t, s in rows]


class Parsing(unittest.TestCase):
    def test_a_compressed_page_is_unpacked_up_to_a_limit(self):
        import gzip
        import zlib
        self.assertEqual(W._decoded(gzip.compress(b"<p>hi</p>"), "gzip"), b"<p>hi</p>")
        self.assertEqual(W._decoded(zlib.compress(b"zlib"), "Deflate"), b"zlib")
        raw = zlib.compressobj(wbits=-15)
        self.assertEqual(W._decoded(raw.compress(b"raw") + raw.flush(), "deflate"), b"raw")
        self.assertEqual(W._decoded(b"plain", "br"), b"plain")
        bomb = gzip.compress(b"\0" * (W.MAX_DECODED * 4))           # (a few hundred KB that unpack to 64 MB)
        self.assertEqual(len(W._decoded(bomb, "gzip")), W.MAX_DECODED)

    def test_bing_results_lead_to_their_pages_through_its_redirects(self):
        html = '''<ol id="b_results"><li class="b_algo" data-id=""><div class="b_tpcn"><a class="tilk" href="https://example.com/news?id=1"><div class="tptt">Example</div></a></div>
<h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=abc&amp;u=a1aHR0cHM6Ly9leGFtcGxlLmNvbS9uZXdzP2lkPTE&amp;ntb=1" h="ID=SERP,1">Shooting in <strong>Kraków</strong></a></h2>
<div class="b_caption"><p class="b_lineclamp2"><span class="news_dt">7 Nov 2026</span> &#0183; Police said two people were hurt.</p></div></li>
<li class="b_algo"><h2><a href="https://b.org/page">B page</a></h2><div class="b_caption"><p>Second one.</p><ul><li>deep link</li></ul></div></li>
<li class="b_ad"><h2><a href="https://ads.example/">Ad</a></h2></li></ol>'''
        found = W.parse_bing(html)
        self.assertEqual([(h.title, h.url) for h in found],
                         [("Shooting in Kraków", "https://example.com/news?id=1"), ("B page", "https://b.org/page")])
        self.assertTrue(found[0].snippet.endswith("Police said two people were hurt."), found[0].snippet)
        self.assertEqual(found[1].snippet, "Second one.")
        self.assertEqual(W.base64url("aGk"), b"hi")
        self.assertIsNone(W.bing_target("https://www.bing.com/ck/a?u=zz"))

    def test_news_come_with_their_article_and_date(self):
        xml = '''<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel><title>Bing</title><link>https://www.bing.com/news</link>
<item><title>Sparatoria a Cracovia, due feriti</title><link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;aid=&amp;tid=x&amp;url=https%3a%2f%2fwww.ansa.it%2fsito%2fnotizie%2fmondo%2f1.html&amp;c=1&amp;mkt=it-it</link><description>La polizia &lt;b&gt;polacca&lt;/b&gt; ha arrestato un uomo.</description><pubDate>Sat, 07 Nov 2026 18:20:00 GMT</pubDate><News:Source>ANSA</News:Source></item>
</channel></rss>'''
        found = W.parse_news_rss(xml)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].title, "Sparatoria a Cracovia, due feriti")
        self.assertEqual(found[0].url, "https://www.ansa.it/sito/notizie/mondo/1.html")
        self.assertEqual(found[0].snippet, "La polizia polacca ha arrestato un uomo.")
        self.assertEqual(found[0].date, "Sat, 07 Nov 2026 18:20:00 GMT")
        text = W.format_search("q", "Bing News", found, [None], [], [])
        self.assertIn("Sparatoria a Cracovia, due feriti (Sat, 07 Nov 2026 18:20:00 GMT) — https://www.ansa.it/", text)

    def test_wikipedia_results_are_read(self):
        body = {"query": {"search": [{"title": "Leonardo da Vinci", "snippet": '<span class="searchmatch">Leonardo</span> was'}]}}
        found = W.parse_wikipedia(body, "it")
        self.assertEqual(found[0].url, "https://it.wikipedia.org/wiki/Leonardo_da_Vinci")
        self.assertEqual(found[0].snippet, "Leonardo was")

    def test_a_page_that_asks_to_prove_one_is_not_a_robot_is_no_results_page(self):
        self.assertTrue(W.is_challenge('<div class="anomaly-modal__title">Bots use it too.</div><form id="challenge-form"></form>'))
        self.assertFalse(W.is_challenge('<li class="b_algo"><h2><a href="https://a.com/">Pasta</a></h2></li>'))
        self.assertFalse(W.is_challenge('<li class="b_algo"><a href="https://example.com/captcha">Captcha</a></li>'))

    def test_a_page_gives_its_title_and_main_text_without_menus_or_scripts(self):
        html = '''<html><head><title>Carbonara &amp; co</title><style>p{}</style></head><body>
<nav><a href="/">Home</a> <a href="/menu">Menu with a lot of words in it</a></nav>
<script>var x = "<p>not text</p>";</script>
<article><h1>Spaghetti alla carbonara</h1>
<p>Carbonara is a Roman pasta dish made with eggs, pecorino romano, guanciale and black pepper.</p>
<p>Share</p>
<!-- a comment that is not text at all -->
<ul><li>Two hundred grams of guanciale, cut in strips</li><li>Four egg yolks and one whole egg</li></ul>
<p>Cook the pasta in salted water and keep a cup of it for the sauce at the end.</p>
<p>Carbonara is a Roman pasta dish made with eggs, pecorino romano, guanciale and black pepper.</p>
<p>Serve at once, with more pecorino and pepper on top, while it is still creamy and hot.</p>
</article><footer>Copyright notice with enough words to be a line</footer></body></html>'''
        title, text = W.extract(html)
        self.assertEqual(title, "Carbonara & co")
        self.assertTrue(text.startswith("Carbonara is a Roman pasta dish"), text)
        self.assertIn("- Two hundred grams of guanciale", text)
        for gone in ("Menu", "not text", "Share", "comment", "Copyright", "p{}"):
            self.assertNotIn(gone, text)
        self.assertEqual(text.count("Roman pasta dish"), 1)

    def test_entities_and_attributes_are_read_as_written(self):
        self.assertEqual(W.decode_entities("a &amp; b &lt;c&gt; &#8364; &#x41; &unknown; & d"), "a & b <c> € A &unknown; & d")
        self.assertEqual(W.attr('<a data-class="x" class=\'result__a big\' href=//x.com/a>', "class"), "result__a big")
        self.assertEqual(W.attr('<a class="c" href=//x.com/a>', "href"), "//x.com/a")
        self.assertIsNone(W.attr('<a class="c">', "href"))


class Topics(unittest.TestCase):
    def test_results_that_ignore_the_question_are_told_from_results_about_it(self):
        good = hits([("Scooter Bros for Android - Free App - AppBrain", "Scooter Bros is a free app developed by Elara Craft."),
                     ("Scooter Bros - YouTube", "120 subscribers Join the official Scooter Bros Discord here"),
                     ("GTA 6: How Scooter Bros Works", "29 ott 2026 · Scooter Bros is a phone app in GTA 6")])
        ignored = hits([("Listino scooter, listino prezzi scooter nuovi - Moto.it", "Tutti i modelli di scooter"),
                        ("Scooter - Gamma - Moto - Honda", "Scopri la gamma di scooter Honda")])
        quoted = W.Topic.of('"Scooter Bros" Elara Craft')
        self.assertEqual((quoted.phrases, quoted.words), (["scooter bros"], ["elara", "craft"]))
        self.assertEqual(quoted.count(good), 3)
        self.assertEqual(quoted.count(ignored), 0)
        self.assertTrue(quoted.enough(3, 5) and not quoted.enough(0, 4))
        self.assertEqual(quoted.said(), '"scooter bros"')
        train = W.Topic.of("quanto costa il biglietto del treno Roma Milano")
        self.assertEqual(train.words, ["costa", "biglietto", "treno", "roma", "milano"])
        self.assertEqual(train.count(hits([("Treni Roma Milano: biglietti dal costo di 19 euro", "")])), 1)
        self.assertTrue(W.Topic.of("come si fa").enough(0, 10))
        self.assertEqual(W.Topic.of('"carbonara ricetta').phrases, [])
        self.assertEqual(W.Topic.of("ricetta carbonara site:giallozafferano.it").words, ["ricetta", "carbonara"])
        self.assertEqual(W.Topic.of("«Scooter Bros» premium").phrases, ["scooter bros"])

    def test_the_news_come_first_for_a_recent_period_and_after_the_first_results_else(self):
        web = [W.Hit(t) for t in ("w1", "w2", "w3", "w4")]
        news = [W.Hit(t) for t in ("n1", "n2")]
        self.assertEqual(" ".join(h.title for h in W.merge(web, news, True)), "n1 n2 w1 w2 w3 w4")
        self.assertEqual(" ".join(h.title for h in W.merge(web, news, False)), "w1 w2 w3 n1 n2 w4")

    def test_bing_asked_again_when_its_answer_ignored_the_question(self):
        bad = hits([("Listino scooter - Moto.it", ""), ("Scooter Honda", "")])
        good = hits([("Scooter Bros app by Elara Craft", ""), ("Scooter Bros - GTA 6", "")])
        with mock.patch.object(W, "bing", side_effect=[bad, good]) as b, mock.patch.object(W, "RETRY_AFTER", 0):
            found, failed, off = W.find_web('"Scooter Bros" Elara', '"Scooter Bros" Elara', "", "en")
        self.assertEqual(b.call_count, 2)
        self.assertEqual((found, failed, off), (good, [], False))


class Passages(unittest.TestCase):
    def test_the_best_passages_go_under_their_page(self):
        pages = [W.Page("Carbonara", "https://a.example/", "Carbonara uses guanciale and pecorino.\nUnrelated line about the weather today."),
                 W.Page("Weather", "https://b.example/", "Sunny with a light breeze and twenty degrees in the afternoon.")]
        hs = [W.Hit("Carbonara", "https://a.example/"), W.Hit("Weather", "https://b.example/", "sunny")]
        chunks = [(i, c) for i, p in enumerate(pages) for c in W.chunk(p.text)]
        picked = W.rank("carbonara guanciale", chunks)
        text = W.format_search("carbonara guanciale", "Bing", hs, pages, chunks, picked)
        self.assertTrue(text.startswith('Web results for "carbonara guanciale" (Bing, pages read on the user\'s computer):'))
        self.assertIn("[1] Carbonara\nhttps://a.example/\nCarbonara uses guanciale and pecorino.", text)
        self.assertIn("Other results:\n- Weather — https://b.example/: sunny", text)

    def test_a_focus_nothing_on_the_page_matches_gives_its_beginning_and_says_so(self):
        chunks = [(0, "first"), (0, "second")]
        self.assertEqual(W.focused("x", chunks, [1, 0]), "second\n\n[…]\n\nfirst\n\n[…]\n\n")
        none = W.focused("a" * 30000, chunks, [])
        self.assertTrue(none.startswith("No passage of this long page matched the focus"))
        self.assertLessEqual(len(none), W.FETCH_MAX + 200)


class OnlyPublic(unittest.TestCase):
    def test_this_machine_and_the_home_network_are_never_opened(self):
        for host in ("127.0.0.1", "10.0.0.2", "192.168.1.1", "169.254.169.254", "[::1]", "localhost", "router.local", "nas"):
            with self.subTest(host=host), self.assertRaises(W.WebError):
                W.check_public(host, 80)
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("192.168.1.7", 80))]):
            with self.assertRaises(W.WebError):                  # a public name that answers a home address
                W.check_public("rebind.example.com", 80)
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.215.14", 443))]):
            self.assertEqual(W.check_public("example.com", 443), ["93.184.215.14"])
        r = W.call(W.FETCH, {"url": "http://127.0.0.1:8095/api/access"})
        self.assertFalse(r["ok"])
        self.assertIn("not a public web address", r["text"])

    def test_web_fetch_wants_a_web_address(self):
        self.assertIn("http or https", W.call(W.FETCH, {"url": "file:///etc/passwd"})["text"])
        self.assertIn("what to search for", W.call(W.SEARCH, {"query": "  "})["text"])


class Fetch(unittest.TestCase):
    """web_fetch reads an API's JSON or plain text as it is, says when a page builds its text with JavaScript, and cuts
    a long answer saying how much is left out."""

    def answer(self, body: bytes, kind: str):
        r = mock.Mock(status=200)
        r.getheader.side_effect = lambda k, d=None: {"Content-Type": kind}.get(k, d)
        r.read.side_effect = lambda n=-1: body if n < 0 else body[:n]
        return mock.patch.object(W, "_open", return_value=(mock.Mock(), r))

    def test_an_apis_json_is_read_as_it_is(self):
        forecast = {"daily": {"time": ["2026-12-18"], "temperature_2m_max": [7.1], "temperature_2m_min": [4.8]}}
        with self.answer(json.dumps(forecast, indent=2).encode(), "application/json; charset=utf-8"):
            text = W.fetch("https://api.open-meteo.example/v1/forecast?latitude=45.07", "")
        self.assertIn('{"daily":{"time":["2026-12-18"],"temperature_2m_max":[7.1],"temperature_2m_min":[4.8]}}', text)
        self.assertNotIn("not a web page", text)
        with self.answer(b"Torino: \xe2\x9b\x85 +6\xc2\xb0C\r\n", "text/plain; charset=utf-8"):
            self.assertTrue(W.fetch("https://wttr.example/Torino?format=3", "").endswith("Torino: ⛅ +6°C"))
        with self.answer(b"\x89PNG", "image/png"), self.assertRaises(W.WebError):
            W.fetch("https://a.example/x.png", "")

    def test_a_long_answer_is_cut_and_says_how_much_is_left(self):
        big = json.dumps({"hourly": list(range(20000))}).encode()
        with self.answer(big, "application/json"):
            text = W.fetch("https://api.example/big", "")
        self.assertLess(len(text), W.FETCH_MAX + 400)
        self.assertRegex(text, r"\[cut here: the JSON goes on, [\d,]+ more characters not shown")
        with self.answer(b"x" * (W.MAX_PAGE + 10), "text/plain"):
            text = W.fetch("https://api.example/huge.txt", "")
        self.assertIn("[cut here: the text goes on", text)

    def test_a_page_built_by_javascript_is_said_so_and_another_source_asked_for(self):
        shell = (b"<html><head><title>Meteo Torino</title><script src=/app.js></script></head>"
                 b"<body><div id=root></div><script>boot()</script></body></html>")
        with self.answer(shell, "text/html"):
            text = W.fetch("https://meteo.example/torino", "")
        self.assertIn("builds its content with JavaScript", text)
        self.assertIn("use another source", text)
        page = ("<html><body><article>" + "".join(f"<p>Ora {h}: a Torino cielo coperto con piogge deboli e {h % 8} gradi.</p>"
                                                  for h in range(10)) + "</article><script>x()</script></body></html>").encode()
        with self.answer(page, "text/html"):
            self.assertNotIn("JavaScript", W.fetch("https://meteo.example/domani", ""))


class SearchServices(unittest.TestCase):
    """Tavily, Brave Search or Exa with the user's key: asked first, the free search the last resort."""

    def test_each_services_answer_becomes_results_like_the_free_searchs(self):
        tavily = W.parse_service("tavily", {"results": [{"title": "A &amp; B", "url": "https://a.example/x#top",
                                                          "content": "about a", "published_date": "2026-12-01"},
                                                         {"title": "no address"}]})
        self.assertEqual([(h.title, h.url, h.snippet, h.date) for h in tavily],
                         [("A & B", "https://a.example/x", "about a", "2026-12-01")])
        brave = W.parse_service("brave", {"web": {"results": [{"title": "B", "url": "https://b.example/",
                                                               "description": "<strong>bold</strong> b", "page_age": "2026"}]}})
        self.assertEqual((brave[0].snippet, brave[0].date), ("bold b", "2026"))
        exa = W.parse_service("exa", {"results": [{"title": "E", "url": "https://e.example/", "text": "all of it",
                                                   "highlights": ["one", "two"]}]})
        self.assertEqual(exa[0].snippet, "one … two")
        self.assertEqual(W.parse_service("brave", {"web": None}), [])
        self.assertEqual(W.parse_service("tavily", ["not", "an", "object"]), [])

    def test_a_refusal_says_whether_the_key_or_the_credits_are_the_reason(self):
        self.assertEqual(W.refusal("Tavily", 401), "Tavily refused the key (401)")
        self.assertEqual(W.refusal("Brave Search", 429), "Brave Search is out of credits or over its limit (429)")
        self.assertEqual(W.refusal("Exa", 500), "Exa answered 500")

    def test_the_choice_and_keys_are_kept_beside_the_config_and_never_shown(self):
        d = tempfile.mkdtemp()
        path = Path(d) / W.SERVICE_FILE
        sv = W.Services(path)
        self.assertEqual(sv.state(), {"service": "", "saved": {"tavily": False, "brave": False, "exa": False}})
        self.assertIsNone(sv.chosen())
        out = sv.set("tavily")
        self.assertEqual(out["service"], "tavily")
        self.assertIsNone(sv.chosen())                         # (no key yet: still the free search)
        out = sv.set(key="  tvly-secret \n")
        self.assertNotIn("tvly-secret", json.dumps(out))
        self.assertEqual(sv.chosen(), ("tavily", "tvly-secret"))
        again = W.Services(path)
        self.assertEqual(again.chosen(), ("tavily", "tvly-secret"))
        if os.name == "posix":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        again.set("")                                          # the free search; the key stays for later
        self.assertIsNone(again.chosen())
        self.assertTrue(again.state()["saved"]["tavily"])
        again.set("tavily", remove=True)
        self.assertEqual(W.Services(path).state()["saved"]["tavily"], False)
        for bad in [dict(service="google"), dict(key=""), dict(key="a\nb"), dict(service="", key="k")]:
            with self.assertRaises(ValueError):
                W.Services().set(**bad)

    def test_the_service_answers_first_and_the_free_search_stands_in_when_it_fails(self):
        sv = W.Services()
        sv.set("brave", key="k")
        free = ("Bing", hits([("Free page", "free text")]), [], False)
        with mock.patch.object(W, "services", sv), mock.patch.object(W, "read_page", side_effect=W.WebError("no")), \
                mock.patch.object(W, "find", return_value=free) as find, \
                mock.patch.object(W, "service_search", return_value=hits([("Paid page", "paid text")])) as paid:
            W._cache.clear()
            text = W.search("question one", "", [], "en")
            self.assertIn("Brave Search", text)
            self.assertIn("Paid page", text)
            find.assert_not_called()
            self.assertEqual(paid.call_args[0][:3], ("brave", "k", "question one"))
            paid.side_effect = W.WebError("Brave Search refused the key (401)")
            text = W.search("question two", "", [], "en")
            self.assertTrue(text.startswith("The search service chosen in Mantissa's settings gave nothing "
                                            "(Brave Search refused the key (401))"), text)
            self.assertIn("Free page", text)
            W.search("question two", "", [], "en")
            self.assertEqual(paid.call_count, 3)               # (an answer it didn't give is not kept: asked again)

    def test_a_page_chooses_the_service_and_saves_a_key_it_never_gets_back(self):
        tok = ByteTokenizer()
        svc = Service(ScriptedEngine(tok, ["hi"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}/api/websearch"
        sv = W.Services()
        self.enterContext(mock.patch.object(W, "services", sv))

        def post(body, origin=None):
            h = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
            req = urllib.request.Request(base, data=json.dumps(body).encode(), headers=h)
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, r.read().decode()
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode()

        self.assertEqual(post({"service": "exa", "key": "exa-secret"})[0], 200)
        with urllib.request.urlopen(base, timeout=10) as r:
            got = r.read().decode()
        self.assertEqual(json.loads(got), {"service": "exa", "saved": {"tavily": False, "brave": False, "exa": True}})
        self.assertNotIn("exa-secret", got)
        self.assertEqual(post({"service": "google"})[0], 400)
        self.assertEqual(post({"service": "brave"}, origin="https://elsewhere.example")[0], 403)
        self.assertEqual(sv.chosen(), ("exa", "exa-secret"))


class ToolLoop(unittest.TestCase):
    """`"strata_web"`: web_search and web_fetch in the prompt, run by the server, with no MCP server at all."""

    def start(self, *scripts):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts))
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body):
        body = {"model": "m", "messages": [{"role": "user", "content": "news?"}], "stream": True, **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return [json.loads(line[6:]) for line in r.read().decode().splitlines() if line.startswith("data: {")]

    def test_the_model_searches_and_answers_with_what_it_found(self):
        self.start(call_script("web_search", query="mantissa engine"), "</think>\n\nFound it.")
        with mock.patch.object(W, "search", return_value="Web results: one page") as s:
            cs = self.post({"strata_web": {"lang": "it-IT"}})
        s.assert_called_once_with("mantissa engine", "", [], "it-IT")
        ev = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([e["event"] for e in ev], ["start", "call", "result"])
        self.assertEqual((ev[1]["server"], ev[1]["tool"], ev[2]["text"]), (None, "web_search", "Web results: one page"))
        self.assertIn('"name": "web_search"', self.engine.prompt_text(0))
        self.assertIn('"name": "web_fetch"', self.engine.prompt_text(0))
        from serve.server import LANGUAGE_AGAIN
        self.assertIn(f"<tool_response>\nWeb results: one page{LANGUAGE_AGAIN}\n</tool_response>", self.engine.prompt_text(1))

    def test_requests_that_do_not_ask_get_no_web_tools(self):
        self.start("</think>\n\nhi")
        self.post({})
        self.assertNotIn("web_search", self.engine.prompt_text(0))
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            self.assertTrue(json.loads(r.read())["web_search"])


if __name__ == "__main__":
    unittest.main()
