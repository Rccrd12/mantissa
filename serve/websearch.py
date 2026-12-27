"""serve/websearch.py - the web search the web app's local models can use: web_search and web_fetch
(src-tauri/src/web_search.rs, the free search: no key, no account, nothing to pay).

Off until the user turns it on (Settings › Tools › Let the model search the web): the web app then asks for it with
`"strata_web": true` (or {"lang": "it-IT"}, the page's language) and the tool loop (server.py run_with_mcp) runs the two
tools here, next to any MCP tools.  Other API clients never get them.

The question goes to Bing, with Bing News' latest next to it; Wikipedia only when neither answers, and the model is told
so (a page asking to prove one isn't a robot is an error, in the log, not an empty search).  Bing at times answers with
results that ignore most of the question: it is asked once more, the answer more about the question is kept, and the
model is told when neither is (Topic).  The pages found are read from this computer, their text pulled out of the HTML,
cut into passages and ranked against the question here (BM25).  The model gets only the best passages, each with its
page's title and link, so a small local context goes a long way.

Only public addresses are opened: never this machine or the home network, redirects included, and the connection goes
to the very addresses checked (a name that answers a public address to the check and 127.0.0.1 to the connection reaches
nothing here).  Standard library only.

With a search service chosen in Settings › Tools (Tavily, Brave Search or Exa, with the user's own key: Services), the
question always goes there first, and the free search is the last resort when it gives nothing (no results, a refused
key, no credits left): the model is told so.  The key stays on this computer, in web-search.json next to the run
config (readable by its owner only), and never goes back to a page.
"""
from __future__ import annotations

import base64
import concurrent.futures
import datetime
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

from serve import injection

SEARCH, FETCH = "web_search", "web_fetch"
NAMES = (SEARCH, FETCH)

TIMEOUT = 6.0                 # a search engine
RETRY_AFTER = 1.5             # before asking Bing again, when its results missed the question
PAGE_TIMEOUT = 3.5            # a page, redirects and all: the search goes on with the pages that came
MAX_PAGE = 2 * 1024 * 1024    # the most of a page that is read
PAGES = 6                     # the results whose pages are read
PASSAGES, PER_PAGE, BUDGET = 8, 3, 9000   # the passages a search gives, the most from one page, their length in all
CHUNK = 700                   # a passage's length, about
FETCH_MAX = 15000             # the most of a page web_fetch gives
FRESH = 600.0                 # the same question within this long is answered from what was found
# what the pages and the engines are told is asking: a browser's words, as the engines block whatever else
AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 "
         "Safari/537.36")

TOOLS = [
    {"name": SEARCH,
     "description": "Search the web. Returns the most relevant passages of the top pages, each with its title and link, "
                    "then other results. Use it for anything current, specific or that you are not sure of: news, "
                    "prices, opening hours, versions, people, places, facts to check. Write the query as you would in "
                    "a search engine, in the language most likely to find good pages.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "What to search for."},
         "time_range": {"type": "string", "enum": ["day", "week", "month", "year"],
                        "description": "Only pages from this recent period."},
         "sites": {"type": "array", "items": {"type": "string"}, "description": "Only these sites, such as wikipedia.org."}},
         "required": ["query"]}},
    {"name": FETCH,
     "description": "Read a web page: its title and main text, without menus or ads. Use it for a link the user gives "
                    "you, or to read more of a page web_search found. With focus, only the passages about it. It also "
                    "reads a public API's JSON or plain-text answer as it is, which is often the quickest way to exact "
                    "numbers, such as a weather forecast.",
     "parameters": {"type": "object", "properties": {
         "url": {"type": "string", "description": "The page's http or https address."},
         "focus": {"type": "string", "description": "What to look for in the page."}},
         "required": ["url"]}},
]

# what the chat's system message says of the two tools (the web app adds it: chats.js WEB_NOTE has the same words)
NOTE = ("Web search: web_search searches the web and gives you the best passages of the top pages with their links; "
        "web_fetch reads a page. Search whenever the answer depends on current or specific facts, instead of guessing, "
        "and search again with other words when the first results don't answer. Base the answer on what you found and "
        "cite the pages you used as Markdown links. If the user shows a link or a web address and the answer depends "
        "on it, open it with web_fetch before concluding.")

_cache: dict = {}
_cache_lock = threading.Lock()


def log(line: str) -> None:
    print(f"[mantissa] web: {line}", flush=True)


class Hit:
    __slots__ = ("title", "url", "snippet", "date")

    def __init__(self, title="", url="", snippet="", date=""):
        self.title, self.url, self.snippet, self.date = title, url, snippet, date

    def __repr__(self):
        return f"Hit({self.title!r}, {self.url!r})"


class Page:
    """kind: "html", "text" or "json" (an API's answer, given as it is); scripts: an HTML page with scripts, which may
    build its text in the browser; cut: the download stopped at MAX_PAGE."""
    __slots__ = ("title", "url", "text", "kind", "scripts", "cut")

    def __init__(self, title, url, text, kind="html", scripts=False, cut=False):
        self.title, self.url, self.text = title, url, text
        self.kind, self.scripts, self.cut = kind, scripts, cut


# ------------------------------------------------------------------------------------------------ the tools
def call(name: str, arguments, lang: str = "en", cancel: threading.Event | None = None) -> dict:
    """One call from the tool loop -> {"ok", "text", "chars", "truncated", "ms", "server", "tool"}, as McpHub.call."""
    t0 = time.monotonic()
    args = arguments if isinstance(arguments, dict) else {}
    text_of_arg = lambda k: str(args.get(k) or "").strip()     # noqa: E731
    try:
        if name == SEARCH:
            sites = [s for s in (site(x) for x in (args.get("sites") or []) if isinstance(x, str)) if s][:5]
            text, ok = search(text_of_arg("query"), text_of_arg("time_range"), sites, lang), True
        elif name == FETCH:
            text, ok = fetch(text_of_arg("url"), text_of_arg("focus"), lang), True
        else:
            text, ok = f"error: there is no tool named {name!r}", False
    except WebError as e:
        text, ok = f"error: {e}", False
    except Exception as e:                                   # (a bug here must not end the chat)
        log(f"{name} failed: {e!r}")
        text, ok = f"error: {e}", False
    return {"server": None, "tool": name, "ok": ok, "text": text, "chars": len(text), "truncated": False,
            "ms": int((time.monotonic() - t0) * 1000)}


class WebError(Exception):
    """What goes back to the model as the tool's error."""


# ------------------------------------------------------------------------------------------------ the services with a key
# a search service the user pays for or signed up to, with their own key: id -> name
SERVICES = {"tavily": "Tavily", "brave": "Brave Search", "exa": "Exa"}
SERVICE_TIMEOUT = 10.0        # they search and answer in one go
SERVICE_FILE = "web-search.json"


class Services:
    """The service chosen in Settings › Tools and the keys saved for each, in web-search.json next to the run config
    (none without one: then only until Mantissa stops).  A key is written, replaced or removed, never read back by a
    page: `state()` says only which ones are saved."""

    def __init__(self, path=None):
        self.path, self.lock = (Path(path) if path else None), threading.Lock()
        self.service, self.keys = "", {}
        if self.path is not None and self.path.is_file():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                keys = d.get("keys") if isinstance(d.get("keys"), dict) else {}
                self.keys = {k: v for k, v in keys.items() if k in SERVICES and isinstance(v, str) and v}
                self.service = d.get("service") if d.get("service") in SERVICES else ""
            except (OSError, ValueError, AttributeError) as e:
                log(f"{self.path.name} could not be read ({e}): the free search until a service is chosen again")

    def state(self) -> dict:
        with self.lock:
            return {"service": self.service, "saved": {k: k in self.keys for k in SERVICES}}

    def chosen(self):
        """(id, key) of the service chosen, None without one or without its key."""
        with self.lock:
            key = self.keys.get(self.service)
            return (self.service, key) if self.service and key else None

    def set(self, service=None, key=None, remove=False) -> dict:
        """Choose a service ("" is the free search), save its key, or remove it."""
        if service is not None and service != "" and service not in SERVICES:
            raise ValueError(f"unknown search service {service!r}: one of {', '.join(SERVICES)}, or \"\" for the free search")
        if key is not None and (not isinstance(key, str) or not key.strip() or len(key) > 500 or any(c in key.strip() for c in "\r\n")):
            raise ValueError("the key must be one line of text")
        with self.lock:
            if service is not None:
                self.service = service
            target = service if service is not None else self.service
            if (key is not None or remove) and not target:
                raise ValueError("choose a search service for the key")
            if key is not None:
                self.keys[target] = key.strip()
            if remove:
                self.keys.pop(target, None)
            self._save()
        return self.state()

    def _save(self):
        if self.path is None:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"service": self.service, "keys": self.keys}, indent=1), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)                      # (the keys are nobody else's business on a shared Linux box)
        except OSError:
            pass
        os.replace(tmp, self.path)


services = Services()       # (server.py puts the one next to the run config here)


def service_search(service: str, secret: str, query: str, asked: str, range_: str, sites: list):
    """The service's results for the question (`asked` has the sites as site: words, as Brave takes them) -> [Hit]."""
    name = SERVICES[service]
    if service == "tavily":
        body = {"query": query, "max_results": 10, "search_depth": "basic"}
        if range_:
            body["time_range"] = range_
        if sites:
            body["include_domains"] = sites
        req = urllib.request.Request("https://api.tavily.com/search", data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {secret}", "Content-Type": "application/json"})
    elif service == "brave":
        params = {"q": asked, "count": "10"}
        fresh = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}.get(range_)
        if fresh:
            params["freshness"] = fresh
        req = urllib.request.Request("https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(params),
                                     headers={"Accept": "application/json", "X-Subscription-Token": secret})
    else:
        # the passages about the question, not each page's whole text
        body = {"query": query, "numResults": 10, "type": "auto", "contents": {"highlights": True}}
        days = {"day": 1, "week": 7, "month": 31, "year": 365}.get(range_)
        if days:
            body["startPublishedDate"] = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
        if sites:
            body["includeDomains"] = sites
        req = urllib.request.Request("https://api.exa.ai/search", data=json.dumps(body).encode(), method="POST",
                                     headers={"x-api-key": secret, "Content-Type": "application/json"})
    req.add_header("User-Agent", "Mantissa")
    try:
        with urllib.request.urlopen(req, timeout=SERVICE_TIMEOUT) as r:
            raw = r.read(MAX_PAGE)
    except urllib.error.HTTPError as e:
        raise WebError(refusal(name, e.code))
    except (OSError, ValueError, http.client.HTTPException):
        raise WebError(f"{name} didn't answer")
    try:
        data = json.loads(raw)
    except ValueError:
        raise WebError(f"{name} gave an answer Mantissa can't read")
    return parse_service(service, data)


def refusal(name: str, status: int) -> str:
    """Why a service said no, in words the model can pass on."""
    if status in (401, 403):
        return f"{name} refused the key ({status})"
    if status in (402, 429, 432, 433):
        return f"{name} is out of credits or over its limit ({status})"
    return f"{name} answered {status}"


def parse_service(service: str, data) -> list:
    """A service's answer as the free search's results."""
    def results(*path):
        v = data
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        return [r for r in v if isinstance(r, dict)] if isinstance(v, list) else []

    def hit(r, snippet, date):
        url = page_url(r["url"]) if isinstance(r.get("url"), str) else None
        if not url:
            return None
        field = lambda k: inline_text(r[k]) if isinstance(r.get(k), str) else ""   # noqa: E731
        return Hit(field("title"), url, field(snippet)[:600], field(date))

    if service == "tavily":
        hits = [hit(r, "content", "published_date") for r in results("results")]
    elif service == "brave":
        hits = [hit(r, "description", "page_age") for r in results("web", "results")]
    else:
        hits = []
        for r in results("results"):
            h = hit(r, "text", "publishedDate")
            highlights = [x for x in (r.get("highlights") or []) if isinstance(x, str)] if isinstance(r.get("highlights"), list) else []
            if h and highlights:
                h.snippet = inline_text(" … ".join(highlights))[:600]
            hits.append(h)
    return [h for h in hits if h]


def fell_back_note(why, text: str) -> str:
    """The answer, with a word first for the model when the chosen service gave nothing and the free search answered
    instead, so it can tell the user (a key refused, no credits left)."""
    if not why:
        return text
    return (f"The search service chosen in Mantissa's settings gave nothing ({why}): these come from the free search "
            f"instead. If it says the key was refused or the credits ran out, tell the user.\n\n{text}")


# ------------------------------------------------------------------------------------------------ search
def search(query: str, range_: str, sites: list, lang: str = "en") -> str:
    query = query[:400]
    if not query:
        raise WebError("Write what to search for in query.")
    range_ = range_ if range_ in ("day", "week", "month", "year") else ""
    chosen = services.chosen()
    key = f"{query}\x01{range_}\x01{','.join(sites)}\x01{lang}\x01{chosen[0] if chosen else ''}"
    found = cached(key)
    if found is not None:
        return found
    asked = f"{query} {' OR '.join('site:' + s for s in sites)}" if sites else query
    # the service the user chose, with their key: always first
    fell_back, found = None, None
    if chosen:
        try:
            hits = service_search(chosen[0], chosen[1], query, asked, range_, sites)
            if hits:
                found = (SERVICES[chosen[0]], hits, [], False)
            else:
                fell_back = f"{SERVICES[chosen[0]]} found nothing"
        except WebError as e:
            fell_back = str(e)
        if fell_back:
            log(f"{fell_back}; the free search instead")
    if found is None:
        try:
            found = find(asked, query, range_, lang)
        except WebError as e:
            raise WebError(fell_back_note(fell_back, str(e)))
    engine, hits, failed, off_topic = found
    hits = dedupe(hits)[:10]
    if not hits:
        return fell_back_note(fell_back, f'No web results for "{query}". Try other words.')
    with concurrent.futures.ThreadPoolExecutor(max_workers=PAGES) as pool:   # the top pages, read at once
        jobs = [pool.submit(read_page, h.url, lang, PAGE_TIMEOUT) for h in hits[:PAGES]]
        pages = []
        for j in jobs:
            try:
                pages.append(j.result(timeout=PAGE_TIMEOUT + 1))
            except Exception:
                pages.append(None)
    chunks = []
    for i, page in enumerate(pages):
        read = chunk(page.text) if page else []
        if not read:
            # too slow, blocked or built by JavaScript: the engine's snippet stands for the page
            if hits[i].snippet:
                chunks.append((i, hits[i].snippet))
        else:
            chunks += [(i, c) for c in read]
    picked = rank(query, chunks)
    text = format_search(query, engine, hits, pages, chunks, picked)
    if off_topic:
        text = (f"Few of these results are about {Topic.of(query).said()}: the search engine seems to have ignored part "
                "of the question, even when asked twice. Use what answers it; otherwise search again with other words, "
                "or read with web_fetch a page you already know of. Don't conclude it doesn't exist: if nothing "
                f"answers, tell the user the web search didn't find it this time.\n\n{text}")
    if engine == "Wikipedia":
        text = (f"Only Wikipedia answered: the web search engines gave nothing ({'; '.join(failed)}). These are "
                "encyclopedia articles, not the web or the news: if they don't answer, tell the user the web search "
                f"didn't work this time, and don't say nothing exists.\n\n{text}")
    elif not off_topic and not fell_back:
        # (nor an answer the chosen service didn't give: it is asked again next time)
        remember(key, text)
    return fell_back_note(fell_back, text)


def find(asked: str, query: str, range_: str, lang: str):
    """The results from the first engine that gives any, with the news of the last days next to them (Bing News, read
    at the same time) -> (engine, hits, why each engine gave nothing, whether the hits are off the question)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        news_job = pool.submit(bing_news, asked, range_, lang)
        web, failed, off_topic = find_web(asked, query, range_, lang)
        try:
            news = news_job.result()
        except WebError as e:
            failed.append(str(e))
            news = []
    for e in failed:
        log(e)
    recent = range_ in ("day", "week", "month")
    if web or news:
        engine = "Bing News" if not web else "Bing" if not news else "Bing and Bing News"
        return engine, merge(web, news, recent), failed, off_topic
    if range_ not in ("day", "week"):                        # (Wikipedia knows nothing of the last days)
        try:
            hits = wikipedia(query, lang)
            if hits:
                return "Wikipedia", hits, failed, False
        except WebError as e:
            failed.append(str(e))
    if failed and not any(e.endswith("gave no results") for e in failed):
        raise WebError(f"The web search engines gave no results ({'; '.join(failed)}). Tell the user the web search "
                       "didn't work this time, not that nothing exists.")
    return "", [], failed, False


def find_web(asked: str, query: str, range_: str, lang: str):
    """Bing's results, why it gave none, and whether they are off the question: when they ignore it, Bing is asked
    once more after a moment and the answer more about the question is kept (the first when they are as good)."""
    try:
        first = bing(asked, range_, lang, again=False)
    except WebError as e:
        return [], [str(e)], False
    if not first:
        return [], ["Bing gave no results"], False
    topic = Topic.of(query)
    found = topic.count(first)
    if topic.enough(found, len(first)):
        return first, [], False
    time.sleep(RETRY_AFTER)
    try:
        again = bing(asked, range_, lang, again=True)
    except WebError:
        again = []
    found_again = topic.count(again)
    log(f"Bing's results missed the question ({found} of {len(first)} about it), asked again: {found_again} of {len(again)}")
    hits, found = (again, found_again) if found_again > found else (first, found)
    return hits, [], not topic.enough(found, len(hits))


# words too common to say what a question is about
COMMON = set("""the and for with what who how why when where which are was were does did from that this about into than
then there their have has can you your not but all any its che chi per con del della delle dei degli dello nel nella nei
una uno gli come cosa quando dove perché quale quali sono alla alle allo agli dal dalla sul sulla tra fra non più anche
questo questa quanto quanta quanti quante much many los las por para como que qué une des les pour avec dans est qui quoi
comment sur uma com não der die das und mit für wie ist ein eine""".split())


class Topic:
    """What a question is about, to tell results about it from results that ignore it: the phrases it quotes, else its
    words (the common ones left out), each matched by its stem so "treno" finds "treni"."""

    def __init__(self, phrases, words_):
        self.phrases, self.words = phrases, words_

    @classmethod
    def of(cls, query: str) -> "Topic":
        query = re.sub("[“”«»]", '"', query)
        parts = query.split('"')
        phrases, rest = [], []
        for i, part in enumerate(parts):
            if i % 2 == 1 and len(parts) > i + 1:            # between quotes (an unclosed quote quotes nothing)
                phrase = " ".join(words(part))
                if phrase and not parts[i - 1].endswith("-"):
                    phrases.append(phrase)
            else:
                rest.append(part)
        toks = [t for t in " ".join(rest).split() if ":" not in t and not t.startswith("-") and t not in ("OR", "AND")]
        seen, ws = set(), []
        for w in words(" ".join(toks)):
            if (len(w) >= 3 or any(is_cjk(c) for c in w)) and w not in COMMON and w not in seen:
                seen.add(w)
                ws.append(w)
        return cls(phrases, ws)

    @staticmethod
    def stem(word: str) -> str:
        n = len(word)
        return word[:min(n, max(4, n - 2))]

    def about(self, hit: Hit) -> bool:
        snippet = hit.snippet
        if " · " in snippet:                                  # Bing's snippets start with the page's date
            date, rest = snippet.split(" · ", 1)
            if len(date) <= 24 and any(c.isdigit() for c in date):
                snippet = rest
        found = words(f"{hit.title} {snippet}")
        if self.phrases:
            joined = f" {' '.join(found)} "
            return all(f" {p} " in joined for p in self.phrases)
        matched = sum(1 for w in self.words if any(f.startswith(Topic.stem(w)) for f in found))
        return matched * 2 >= len(self.words)

    def count(self, hits) -> int:
        return sum(1 for h in hits if self.about(h))

    def enough(self, found: int, of: int) -> bool:
        return (not self.phrases and not self.words) or found >= min(of, 2)

    def said(self) -> str:
        return ", ".join(f'"{p}"' for p in (self.phrases or self.words))


def merge(web, news, recent: bool):
    """For a recent period the news first, else the first web results, then the news, then the rest."""
    if recent:
        return news + web
    return web[:3] + news[:3] + web[3:]


def _lang(lang: str) -> str:
    short = (lang or "en").split("-")[0].lower()
    return short if re.fullmatch(r"[a-z]{2,3}", short) else "en"


def _accept_language(lang: str) -> str:
    short = _lang(lang)
    return "en" if short == "en" else f"{lang},{short};q=0.9,en;q=0.6"


MAX_DECODED = 8 * MAX_PAGE      # the most a compressed page is unpacked to (2 MB of gzip can hold gigabytes)


def _decoded(body: bytes, encoding: str) -> bytes:
    """A page's body unpacked (gzip, deflate), MAX_DECODED at most; the body as it came when it is not."""
    encoding = (encoding or "").strip().lower()
    if encoding not in ("gzip", "deflate"):
        return body
    for wbits in ((16 + zlib.MAX_WBITS,) if encoding == "gzip" else (zlib.MAX_WBITS, -zlib.MAX_WBITS)):
        try:                                     # (deflate: zlib's wrapper, or the raw stream some servers send)
            return zlib.decompressobj(wbits).decompress(body, MAX_DECODED)
        except zlib.error:
            continue
    return body


def engine_page(url: str, lang: str) -> str:
    """A search engine's page, as text: only a page of results, never one that asks to prove one isn't a robot."""
    host = urllib.parse.urlsplit(url).hostname or ""
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "text/html",
                                               "Accept-Language": _accept_language(lang), "Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            status = r.status
            body = _decoded(r.read(MAX_PAGE), r.headers.get("Content-Encoding", ""))
    except urllib.error.HTTPError as e:
        status = e.code
        body = b""
    except (OSError, ValueError, http.client.HTTPException):
        raise WebError(f"{host} didn't answer")
    if status != 200:
        robot = " (it took Mantissa for a robot)" if status in (202, 403, 429) else ""
        raise WebError(f"{host} answered {status}{robot}")
    page = body.decode("utf-8", "replace")
    if is_challenge(page):
        raise WebError(f"{host} asked to prove it's not a robot")
    return page


CHALLENGE = ("anomaly-modal", 'id="challenge-form', 'class="g-recaptcha', 'class="h-captcha', 'id="cf-challenge',
             'class="cf-challenge', 'src="/cdn-cgi/challenge-platform', 'action="/captcha', 'src="/captcha', 'id="captcha')


def is_challenge(page: str) -> bool:
    head = page[:200000].lower()
    return any(m in head for m in CHALLENGE)


def bing(query: str, range_: str, lang: str, again: bool = False):
    params = [("q", query), ("setlang", _lang(lang))]
    if again:
        params.append(("form", "QBLH"))                      # (as Bing's own box: not the first answer from a cache)
    flt = {"day": 'ex1:"ez1"', "week": 'ex1:"ez2"', "month": 'ex1:"ez3"'}.get(range_)
    if flt:
        params.append(("filters", flt))
    return parse_bing(engine_page("https://www.bing.com/search?" + urllib.parse.urlencode(params), lang))


def bing_news(query: str, range_: str, lang: str):
    params = [("q", query), ("format", "rss"), ("setlang", _lang(lang))]
    interval = {"day": "7", "week": "8", "month": "9"}.get(range_)
    if interval:
        params.append(("qft", f'interval="{interval}"'))
    try:
        page = engine_page("https://www.bing.com/news/search?" + urllib.parse.urlencode(params), lang)
    except WebError as e:
        raise WebError(f"Bing News: {e}")
    return parse_news_rss(page)[:6]


def wikipedia(query: str, lang: str):
    short = _lang(lang)
    params = {"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": "6", "utf8": "1"}
    page = engine_page(f"https://{short}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params), lang)
    try:
        body = json.loads(page)
    except ValueError:
        raise WebError("Wikipedia gave no results")
    return parse_wikipedia(body, short)


def parse_bing(html: str):
    """Bing's results: each `b_algo` block, its link in the h2, its snippet in the first paragraph."""
    hits = []
    for block in html.split('class="b_algo')[1:]:
        h2 = next(iter(tags(block, "h2")), None)
        if not h2:
            continue
        _, s, e = h2
        a = next(iter(tags(block[s:e], "a")), None)
        if not a:
            continue
        tag, a_s, a_e = a
        href = attr(tag, "href")
        url = bing_target(decode_entities(href)) if href else None
        if not url:
            continue
        title = inline_text(block[s:e][a_s:a_e])
        p = next(iter(tags(block[e:], "p")), None)
        snippet = inline_text(block[e:][p[1]:p[2]]) if p else ""
        hits.append(Hit(title, url, snippet))
    return hits


def bing_target(href: str):
    """The page a Bing result leads to: its links may go through bing.com/ck/a, the address in `u` as "a1" + base64."""
    try:
        u = urllib.parse.urlsplit(href)
    except ValueError:
        return None
    host = (u.hostname or "").lower()
    if host.endswith("bing.com") or host.endswith("microsoft.com"):
        q = dict(urllib.parse.parse_qsl(u.query))
        v = q.get("u", "")
        if not v.startswith("a1"):
            return None
        raw = base64url(v[2:])
        if raw is None:
            return None
        try:
            return page_url(raw.decode("utf-8"))
        except UnicodeDecodeError:
            return None
    return page_url(href)


def base64url(text: str):
    """Base64 in its URL alphabet (or the usual one), padding or not."""
    t = text.rstrip("=").replace("-", "+").replace("_", "/")
    if not re.fullmatch(r"[A-Za-z0-9+/]*", t):
        return None
    try:
        return base64.b64decode(t + "=" * (-len(t) % 4))
    except ValueError:
        return None


def parse_news_rss(xml: str):
    """Each item's title, the article it leads to, and its date before its summary."""
    def field(item, name):
        t = next(iter(tags(item, name)), None)
        if not t:
            return None
        raw = item[t[1]:t[2]].strip()
        if raw.startswith("<![CDATA[") and raw.endswith("]]>"):
            raw = raw[9:-3]
        return inline_text(decode_entities(raw))
    hits = []
    for _, s, e in tags(xml, "item"):
        item = xml[s:e]
        link = field(item, "link")
        if not link:
            continue
        target = link
        try:
            u = urllib.parse.urlsplit(link)
            if (u.hostname or "").lower().endswith("bing.com"):
                target = dict(urllib.parse.parse_qsl(u.query)).get("url", link)
        except ValueError:
            pass
        url = page_url(target)
        if not url:
            continue
        hits.append(Hit(field(item, "title") or "", url, field(item, "description") or "", field(item, "pubdate") or ""))
    return hits


def parse_wikipedia(body, lang: str):
    out = []
    for r in ((body or {}).get("query") or {}).get("search") or []:
        title = r.get("title") if isinstance(r, dict) else None
        if not isinstance(title, str):
            continue
        url = f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="()_,'!:")
        out.append(Hit(title, url, inline_text(str(r.get("snippet") or ""))))
    return out


def page_url(raw: str):
    """An http(s) address of a page, without its fragment; None for anything else."""
    try:
        u = urllib.parse.urlsplit(raw.strip())
    except ValueError:
        return None
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
        return None
    return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path or "/", u.query, ""))


def site(raw: str):
    """A site the model limits the search to: a bare host name."""
    raw = re.sub(r"^https?://", "", raw.strip())
    host = raw.split("/")[0].strip().lower()
    return host if host and len(host) <= 100 and "." in host and re.fullmatch(r"[a-z0-9.-]+", host) else None


def dedupe(hits):
    seen, out = set(), []
    for h in hits:
        k = h.url.rstrip("/")
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


def cached(key: str):
    with _cache_lock:
        v = _cache.get(key)
        return v[1] if v and time.monotonic() - v[0] < FRESH else None


def remember(key: str, text: str) -> None:
    with _cache_lock:
        now = time.monotonic()
        for k in [k for k, (at, _) in _cache.items() if now - at >= FRESH]:
            del _cache[k]
        if len(_cache) >= 50:
            _cache.clear()
        _cache[key] = (now, text)


# ------------------------------------------------------------------------------------------------ pages
THIN = 300                    # less text than this from a page with scripts: it builds its content in the browser
JS_NOTE = ("This page builds its content with JavaScript, which web_fetch doesn't run, so almost nothing of it can be "
           "read here. Don't try other pages of this site or similar sites built the same way: use another source, "
           "or a public API that answers in JSON or plain text.")


def json_text(raw: str) -> str:
    """An API's JSON answer for the model: compact, keys in their order, so more of it fits; as it came when it isn't
    whole or valid JSON."""
    try:
        return json.dumps(json.loads(raw), ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        return raw.strip()


def fetch(raw: str, focus: str, lang: str = "en") -> str:
    url = page_url(raw)
    if not url:
        raise WebError("Give an http or https address in url.")
    page = read_page(url, lang, TIMEOUT)
    head = f"{page.title}\n{page.url}\n\n"
    text = page.text.strip()
    if page.kind == "html" and page.scripts and len(text) < THIN:
        return f"{head}{JS_NOTE}" + (f"\n\nWhat could be read:\n{text}" if text else "")
    if not text:
        return f"{head}The page has no text Mantissa can read (it may be an image or a file)."
    if page.kind != "html":
        # an API's answer, as it came: never re-ranked, only cut, and the model told how much is left out
        what = "JSON" if page.kind == "json" else "text"
        if len(text) <= FETCH_MAX and not page.cut:
            return f"{head}{text}"
        left = f"{len(text) - FETCH_MAX:,} more characters" if len(text) > FETCH_MAX else "more"
        return (f"{head}{text[:FETCH_MAX]}\n\n[cut here: the {what} goes on, {left} not shown. Ask the API for less, "
                "such as fewer fields or days, to see all of it.]")
    focus = focus.strip()
    if not focus or len(text) <= FETCH_MAX:
        body = clip(page.text, FETCH_MAX)
        if page.cut and len(page.text) <= FETCH_MAX:
            body += "\n\n[…the page goes on]"
    else:
        chunks = [(0, c) for c in chunk(page.text)]
        body = focused(page.text, chunks, rank(focus, chunks))
    return f"{head}{body.rstrip()}"


def focused(text: str, chunks, picked) -> str:
    """The passages of a long page picked for the focus, best first, up to FETCH_MAX; none that matches: the page's
    beginning, saying so, so the model doesn't take the page for empty."""
    out = ""
    for i in picked[:12]:
        if len(out) + len(chunks[i][1]) > FETCH_MAX:
            break
        out += chunks[i][1] + "\n\n[…]\n\n"
    if not out:
        out = ("No passage of this long page matched the focus, so here is its beginning. Try other words in focus, or "
               f"none for the start of the page.\n\n{clip(text, FETCH_MAX)}")
    return out


def is_public(ip) -> bool:
    """Only addresses on the internet: never this machine or the local network."""
    try:
        ip = ipaddress.ip_address(ip)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def check_public(host: str, port: int):
    """The addresses `host` names, all of them public, to connect to those and no others."""
    h = host.strip("[]")
    try:
        ipaddress.ip_address(h)
        literal = True
    except ValueError:
        literal = False
    if literal:
        if not is_public(h):
            raise WebError(f"{host} is not a public web address.")
        return [h]
    low = h.lower()
    if low == "localhost" or low.endswith((".localhost", ".local", ".internal")) or "." not in low:
        raise WebError(f"{host} is not a public web address.")
    try:
        infos = socket.getaddrinfo(h, port, type=socket.SOCK_STREAM)
    except OSError:
        raise WebError(f"{host} was not found.")
    addrs = list(dict.fromkeys(i[4][0] for i in infos))
    if not addrs or not all(is_public(a) for a in addrs):
        raise WebError(f"{host} is not a public web address.")
    return addrs


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host, port, addr, timeout):
        super().__init__(host, port, timeout=timeout)
        self._addr = addr

    def connect(self):
        self.sock = socket.create_connection((self._addr, self.port), self.timeout)


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, port, addr, timeout):
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._addr = addr

    def connect(self):
        sock = socket.create_connection((self._addr, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _open(url: str, lang: str, timeout: float):
    """One request to a public address (no proxy: a proxy would connect to the host itself, past the addresses checked)
    -> (status, headers, connection's response)."""
    u = urllib.parse.urlsplit(url)
    port = u.port or (443 if u.scheme == "https" else 80)
    addrs = check_public(u.hostname or "", port)
    conn_cls = _PinnedHTTPS if u.scheme == "https" else _PinnedHTTP
    conn = conn_cls(u.hostname, port, addrs[0], timeout)
    path = urllib.parse.urlunsplit(("", "", u.path or "/", u.query, ""))
    conn.request("GET", path, headers={"User-Agent": AGENT, "Accept-Encoding": "gzip",
                                       "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,text/plain;q=0.9,*/*;q=0.5",
                                       "Accept-Language": _accept_language(lang)})
    return conn, conn.getresponse()


def read_page(raw: str, lang: str = "en", timeout: float = TIMEOUT) -> Page:
    """A page read from this computer: only a public address, redirects too."""
    url = raw
    end = time.monotonic() + timeout
    for _ in range(6):
        left = end - time.monotonic()
        if left <= 0:
            raise WebError(f"{urllib.parse.urlsplit(url).hostname} didn't answer: too slow")
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise WebError(f"{url} is not a public web address.")
        try:
            conn, r = _open(url, lang, left)
        except WebError:
            raise
        except (OSError, http.client.HTTPException, ValueError) as e:
            slow = isinstance(e, (socket.timeout, TimeoutError))
            raise WebError(f"{urllib.parse.urlsplit(url).hostname} didn't answer: {'too slow' if slow else 'no connection'}")
        try:
            if 300 <= r.status < 400:
                loc = r.getheader("Location")
                if not loc:
                    raise WebError("The page sent a broken redirect.")
                url = urllib.parse.urljoin(url, loc)
                continue
            if not 200 <= r.status < 300:
                raise WebError(f"{url} answered {r.status}.")
            kind = (r.getheader("Content-Type") or "").lower()
            mime = kind.split(";")[0].strip()
            is_json = mime.endswith("json") or mime.endswith("+json")
            if kind and not is_json and not any(k in kind for k in ("html", "text/", "xml")):
                raise WebError(f"{url} is not a web page ({mime}).")
            try:
                raw = r.read(MAX_PAGE + 1)
                cut = len(raw) > MAX_PAGE
                body = _decoded(raw[:MAX_PAGE], (r.getheader("Content-Encoding") or "").lower())
            except (OSError, http.client.HTTPException):
                raise WebError(f"{urllib.parse.urlsplit(url).hostname} didn't answer: too slow")
            m = re.search(r"charset=([\w-]+)", kind)
            try:
                page = body.decode(m.group(1) if m else "utf-8", "replace")
            except LookupError:
                page = body.decode("utf-8", "replace")
            host, where = urllib.parse.urlsplit(url).hostname or "", page_url(url) or url
            if is_json:
                return Page(host, where, json_text(page), "json", cut=cut)
            if mime.startswith("text/") and "html" not in mime and "xml" not in mime:
                return Page(host, where, page.replace("\r\n", "\n"), "text", cut=cut)
            title, text = extract(page)
            return Page(title or host, where, text, "html", scripts=bool(re.search(r"<script\b", page, re.I)), cut=cut)
        finally:
            conn.close()
    raise WebError("The page redirects too many times.")


# ------------------------------------------------------------------------------------------------ HTML
SKIP = {"script", "style", "noscript", "svg", "template", "iframe", "nav", "footer", "aside", "form", "button", "select",
        "canvas", "dialog", "head"}
BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table", "section", "article",
         "main", "blockquote", "pre", "dd", "dt", "figcaption", "hr", "header", "td", "th"}
INLINE = {"a", "b", "i", "em", "strong", "span", "u", "small", "sup", "sub", "code", "mark", "abbr", "time", "font", "s",
          "q", "cite", "label", "kbd", "var", "bdi", "wbr"}


def extract(html: str):
    """The page's title and its main text, one paragraph a line: its <article> (or <main>) when that holds enough, else
    the whole body, without scripts, menus, footers and the short lines around them, nor orders to the model hidden from
    the page's readers (serve/injection.py)."""
    html = injection.visible(html)
    t = next(iter(tags(html, "title")), None)
    title = inline_text(html[t[1]:t[2]]) if t else ""
    lower = html.lower()
    for name in ("article", "main"):
        start, end = lower.find(f"<{name}"), lower.rfind(f"</{name}>")
        if 0 <= start < end:
            text = text_of(html[start:end])
            if len(text) >= 500:
                return title, text
    return title, text_of(html)


_NAME = re.compile(r"[a-z0-9]*")


def text_of(html: str) -> str:
    """The text of an HTML fragment, one line per block."""
    lower = html.lower()
    out, i, text_from, n = [], 0, 0, len(html)
    while True:
        i = html.find("<", i)
        if i < 0:
            break
        out.append(decode_entities(html[text_from:i]))
        if lower.startswith("<!--", i):
            e = lower.find("-->", i)
            i = n if e < 0 else e + 3
            text_from = i
            continue
        close = lower.find(">", i)
        if close < 0:
            text_from = n
            break
        tag = lower[i + 1:close]
        closing = tag.startswith("/")
        name = _NAME.match(tag.lstrip("/")).group(0)
        nxt = close + 1
        if not closing and name in SKIP and not tag.endswith("/"):
            e = lower.find(f"</{name}", nxt)
            c = lower.find(">", e) if e >= 0 else -1
            nxt = n if c < 0 else c + 1
        elif name in BLOCK:
            out.append("\n- " if name == "li" and not closing else "\n")
        elif name not in INLINE:
            out.append(" ")
        i = text_from = nxt
    if text_from < n:
        out.append(decode_entities(html[text_from:]))
    return clean_lines("".join(out))


def clean_lines(text: str) -> str:
    """Lines of real text: spaces collapsed, the short ones (menus, buttons, "Share") and the repeated ones dropped."""
    seen, out = set(), []
    for line in text.splitlines():
        line = " ".join(line.split())
        nwords = sum(1 for w in line.split(" ") if any(c.isalnum() for c in w))
        if not line or line == "-" or (nwords < 4 and len(line) < 40):
            continue
        if line not in seen:
            seen.add(line)
            out.append(line)
    return "\n".join(out)


def inline_text(html: str) -> str:
    """The text inside a tag, on one line."""
    t = text_of(f"<p>{html}</p>").replace("\n", " ").strip()
    if t:
        return t
    return " ".join(decode_entities(re.sub(r"<[^>]*>?", "", html)).split())   # (a short text: taken as it is)


def tags(html: str, name: str):
    """Every <name ...>...</name> in html: the opening tag's text, and where its content starts and ends."""
    lower = html.lower()
    op, cl = f"<{name}", f"</{name}>"
    out, at = [], 0
    while True:
        start = lower.find(op, at)
        if start < 0:
            break
        after = lower[start + len(op):start + len(op) + 1] or ">"
        if not (after == ">" or after.isspace()):
            at = start + len(op)
            continue
        gt = lower.find(">", start)
        if gt < 0:
            break
        content = gt + 1
        end = lower.find(cl, content)
        end = len(lower) if end < 0 else end
        out.append((html[start:content], content, end))
        at = max(end, content)
    return out


def attr(tag: str, name: str):
    """An attribute's value in an opening tag."""
    m = re.search(r"\s" + re.escape(name) + r"""\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", tag, re.I)
    if not m:
        return None
    return next(g for g in m.groups() if g is not None)


ENTITIES = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'", "#39": "'", "nbsp": " ", "ndash": "–",
            "mdash": "—", "hellip": "…", "laquo": "«", "raquo": "»", "rsquo": "'", "lsquo": "'", "rdquo": '"',
            "ldquo": '"', "euro": "€", "copy": "©"}


def _entity(m) -> str:
    name = m.group(1)
    if name in ENTITIES:
        return ENTITIES[name]
    try:
        n = int(name[2:], 16) if name[:2].lower() == "#x" else int(name[1:]) if name[:1] == "#" else None
        if n is not None:
            return chr(n)
    except (ValueError, OverflowError):
        pass
    return m.group(0)


def decode_entities(text: str) -> str:
    return re.sub(r"&(#?[A-Za-z0-9]{1,8});", _entity, text) if "&" in text else text


def clip(text: str, max_: int) -> str:
    return text if len(text) <= max_ else f"{text[:max_]}\n\n[…the page goes on]"


# ------------------------------------------------------------------------------------------------ passages
def chunk(text: str):
    """The page's text in passages of about CHUNK characters, at line ends (sentence ends inside a long line)."""
    out, cur = [], ""
    for line in text.splitlines():
        for piece in (sentences(line) if len(line) > CHUNK * 2 else [line]):
            if cur and len(cur) + len(piece) > CHUNK:
                out.append(cur)
                cur = ""
            cur = f"{cur}\n{piece}" if cur else piece
    if cur.strip():
        out.append(cur)
    return out[:200]


def sentences(line: str):
    out, cur = [], ""
    for word in line.split(" "):
        cur += word + " "
        if (len(cur) >= CHUNK and word.endswith((".", "!", "?"))) or len(cur) >= CHUNK * 2:
            out.append(cur.rstrip())
            cur = ""
    if cur.strip():
        out.append(cur.rstrip())
    return out


def is_cjk(c: str) -> bool:
    o = ord(c)
    return 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF


def words(text: str):
    """The words BM25 counts; a run of CJK letters is cut into every pair of letters next to each other."""
    out = []
    for w in re.split(r"[^\w]+|_", text.lower()):
        if any(is_cjk(c) for c in w):
            out += [w[i:i + 2] for i in range(len(w) - 1)]
        elif len(w) >= 2:
            out.append(w)
    return out


def bm25(query: str, chunks):
    terms = list(dict.fromkeys(words(query)))
    docs = [words(c) for _, c in chunks]
    n = max(len(docs), 1)
    avg = max(sum(len(d) for d in docs), 1) / n
    df = [sum(1 for d in docs if t in d) for t in terms]
    scores = []
    for d in docs:
        ln, s = len(d), 0.0
        for t, f in zip(terms, df):
            tf = d.count(t)
            if tf:
                idf = math.log((n - f + 0.5) / (f + 0.5) + 1.0)
                s += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * ln / avg))
        scores.append(s)
    return scores


def rank(query: str, chunks):
    """The passages in order of how well they answer, best first: BM25 and a little for the engine's own order."""
    if not chunks:
        return []
    lexical = bm25(query, chunks)
    top = max(max(lexical), 1e-9)
    scores = [s / top + 0.15 * (1.0 - page / PAGES) for s, (page, _) in zip(lexical, chunks)]
    order = [i for i in range(len(chunks)) if lexical[i] > 0 or scores[i] > 0.5]
    order.sort(key=lambda i: -scores[i])
    return order


def format_search(query, engine, hits, pages, chunks, picked) -> str:
    """What the model gets: the best passages under their page, then the other results."""
    chosen, per_page, used = [], {}, 0
    for i in picked:
        page, text = chunks[i]
        if per_page.get(page, 0) >= PER_PAGE or used + len(text) > BUDGET:
            continue
        per_page[page] = per_page.get(page, 0) + 1
        used += len(text)
        chosen.append(i)
        if len(chosen) >= PASSAGES:
            break
    out = [f'Web results for "{query}" ({engine}, pages read on the user\'s computer):\n']
    shown, n = set(), 0
    for p, hit in enumerate(hits):
        mine = [chunks[i][1] for i in chosen if chunks[i][0] == p]
        if not mine:
            continue
        n += 1
        shown.add(p)
        page = pages[p] if p < len(pages) else None
        title = (page.title if page and page.title else "") or hit.title
        date = f"Published: {hit.date}\n" if hit.date else ""
        out.append(f"\n[{n}] {title}\n{page.url if page else hit.url}\n{date}")
        out += [f"{passage}\n…\n" for passage in mine]
    others = [h for p, h in enumerate(hits) if p not in shown]
    if others:
        out.append("\nResults (their pages could not be read; web_fetch one to read it):\n" if n == 0 else "\nOther results:\n")
        for h in others:
            snippet = f": {clip(h.snippet, 300)}" if h.snippet else ""
            date = f" ({h.date})" if h.date else ""
            out.append(f"- {h.title}{date} — {h.url}{snippet}\n")
    return "".join(out)


def lang_of(req_value) -> str:
    """The language a request's `strata_web` asks pages in (the page's own): "en" when it names none."""
    lang = req_value.get("lang") if isinstance(req_value, dict) else None
    return lang if isinstance(lang, str) and re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*", lang) else "en"
