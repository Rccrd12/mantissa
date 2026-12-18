"""serve/zim.py - the offline library: ZIM files (Kiwix's Wikipedia, Stack Overflow, documentation...) the web app's
local models can search, an extra nobody needs (Settings › Tools › Offline library).

The user adds .zim files already on this computer; they are read where they are, through python-libzim (its full-text
index, or the titles' when a file has none): nothing is extracted or copied.  libzim is GPL-3.0, so Mantissa's builds
don't carry it: Settings' Install downloads it from PyPI on the user's click (`install`), and without it the library
only offers that (/health "zim": whether it can be had at all).

What the model gets:
- web search off, library on: offline_search and offline_read, the articles' passages ranked against the question here
  (BM25, as the web search's pages), each under its title, its source ("Wikipedia (ZIM)") and its link;
- web search on: web_search and web_fetch alone, the library answering web_search when the web can't be reached (the
  model is told so), and web_fetch reading the library's own links.

The links are this server's: GET /zim/<book>/<article> shows the article from the file, in a sandbox where none of its
scripts run.  The list of files is kept in zim.json next to the run config.  Standard library and libzim only.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from serve import websearch as W

Archive = Query = Searcher = SuggestionSearcher = None


def _load() -> bool:
    """libzim, when installed (GPL-3.0, so not in Mantissa's builds: Settings' Install downloads it, `install`)."""
    global Archive, Query, Searcher, SuggestionSearcher
    try:
        from libzim.reader import Archive
        from libzim.search import Query, Searcher
        from libzim.suggestion import SuggestionSearcher
    except ImportError:
        return False
    return True


_load()

SEARCH, READ = "offline_search", "offline_read"
NAMES = (SEARCH, READ)
FILE = "zim.json"
PER_BOOK = 6                  # the articles a search reads from each file
MAX_ARTICLE = 4 * 1024 * 1024  # the most of an article that is read
MAX_FILES = 32

NOTE = ("Offline library: offline_search searches the ZIM files on the user's computer, such as an offline Wikipedia, "
        "and gives you the best passages of the best articles with their links; offline_read reads an article. Search "
        "whenever the answer depends on specific facts, instead of guessing, and search again with other words when "
        "the first results don't answer. Base the answer on what you found and cite the articles you used as Markdown "
        "links named as the results name their source, such as [Wikipedia (ZIM)](link).")


def available() -> bool:
    """libzim is installed: the library can be used."""
    return Archive is not None


# libzim on the user's click (Settings › Tools › Offline library › Install): pip where Mantissa has one (a setup's .venv),
# else - Windows' embeddable Python - this wheel from PyPI, its hash checked, unpacked into python/Lib/site-packages
PIN = "libzim==4.1.0"
WHEEL = ("https://files.pythonhosted.org/packages/62/80/de104dc819d7bb3aa33c896e8bbac624ad2dfc60e44eabf63621e8e11beb/"
         "libzim-4.1.0-cp311-abi3-win_amd64.whl",
         "dca423764a70bfe9420f0f5f4697ed6d9f2615f63b7bd37a75c0e616522d988e")
_install_lock = threading.Lock()


def installable() -> bool:
    """Whether Install can bring libzim here: pip, or the wheel above for 64-bit Windows."""
    return importlib.util.find_spec("pip") is not None or (
        os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64") and sys.version_info >= (3, 11))


def install() -> None:
    if available():
        return
    if not _install_lock.acquire(blocking=False):
        raise ValueError("the ZIM reader is already being installed")
    try:
        if importlib.util.find_spec("pip") is not None:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", PIN],
                               capture_output=True, text=True, timeout=900)
            if r.returncode:
                raise ValueError(f"pip could not install libzim: {(r.stderr or r.stdout).strip()[-300:]}")
        elif installable():
            site = next((p for p in sys.path if p.lower().rstrip("\\/").endswith("site-packages") and os.path.isdir(p)
                         and os.access(p, os.W_OK)), None)
            if site is None:
                raise ValueError("Mantissa's Python has no site-packages folder it can write to")
            url, digest = WHEEL
            log(f"downloading {url.rsplit('/', 1)[1]}")
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mantissa"}), timeout=60) as r:
                    data = r.read(64 * 1024 * 1024)
            except OSError as e:
                raise ValueError(f"the download from PyPI failed: {e}")
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("the download from PyPI is not the expected file")
            tmp = Path(site) / ".libzim-download.whl"
            tmp.write_bytes(data)
            try:
                with zipfile.ZipFile(tmp) as z:
                    for name in z.namelist():
                        if name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/") or ":" in name:
                            raise ValueError(f"the download holds an unexpected file: {name}")
                    z.extractall(site)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            raise ValueError("there is no ZIM reader for this system")
        importlib.invalidate_caches()
        if not _load():
            raise ValueError("libzim was installed but can't be loaded: restart Mantissa")
        log("libzim installed")
    finally:
        _install_lock.release()


def log(line: str) -> None:
    print(f"[mantissa] zim: {line}", flush=True)


class ZimError(Exception):
    """What goes back to the model (or the settings page) as the error."""


# ------------------------------------------------------------------------------------------------ the files
class Book:
    """One .zim file: its archive, opened once, and what Settings shows of it."""

    def __init__(self, path: str, id_: str):
        self.path, self.id = path, id_
        self.archive, self.error = None, ""
        self.title = self.name = self.date = self.language = self.description = ""
        self.articles, self.size, self.fulltext = 0, 0, False
        self.lock = threading.Lock()
        try:
            if Archive is None:
                raise ZimError("libzim is not installed")
            a = Archive(Path(path))
            self.archive = a
            self.title = meta(a, "Title") or Path(path).stem
            self.name, self.date = meta(a, "Name"), meta(a, "Date")
            self.language, self.description = meta(a, "Language"), meta(a, "Description")
            self.articles, self.size = int(a.article_count), int(a.filesize)
            self.fulltext = bool(a.has_fulltext_index)
            if not self.fulltext and not a.has_title_index:
                self.error = "no search index"
        except Exception as e:                          # a missing, moved or broken file: shown, not fatal
            self.archive, self.error = None, (str(e) or e.__class__.__name__)[:200]

    @property
    def source(self) -> str:
        """The source the answers name: "Wikipedia (ZIM)"."""
        return f"{self.title} (ZIM)"

    def state(self) -> dict:
        return {"id": self.id, "path": self.path, "title": self.title, "date": self.date, "language": self.language,
                "articles": self.articles, "size": self.size, "fulltext": self.fulltext, "error": self.error}


def meta(archive, key: str) -> str:
    try:
        return bytes(archive.get_metadata(key)).decode("utf-8", "replace").strip()
    except Exception:
        return ""


def book_id(path: str, taken) -> str:
    """A short name for the file in links: its stem, in letters, digits, - and _, kept apart from the others'."""
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(path).stem).strip("-")[:60] or "zim"
    out, n = base, 2
    while out in taken:
        out, n = f"{base}-{n}", n + 1
    return out


class Library:
    """The .zim files added in Settings › Tools, in zim.json next to the run config (none without one: then only until
    Mantissa stops)."""

    def __init__(self, path=None):
        self.path, self.lock = (Path(path) if path else None), threading.Lock()
        self.books: list[Book] = []
        files = []
        if self.path is not None and self.path.is_file():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                files = [f for f in d.get("files") or [] if isinstance(f, str)][:MAX_FILES]
            except (OSError, ValueError, AttributeError) as e:
                log(f"{self.path.name} could not be read ({e}): no offline library until a file is added again")
        for f in files:                                  # (without libzim each says so, and stays for when it is there)
            self.books.append(Book(f, book_id(f, {b.id for b in self.books})))

    def ready(self) -> list[Book]:
        with self.lock:
            return [b for b in self.books if b.archive is not None and not b.error]

    def usable(self) -> bool:
        return bool(self.ready())

    def book(self, id_: str):
        with self.lock:
            return next((b for b in self.books if b.id == id_ and b.archive is not None), None)


    def state(self) -> dict:
        with self.lock:
            books = [b.state() for b in self.books]
        return {"available": available(), "installable": installable(), "files": books, "found": [f for f in found() if f not in {b["path"] for b in books}]}

    def add(self, raw) -> dict:
        if not available():
            raise ValueError("install the ZIM reader first")
        if not isinstance(raw, str) or not raw.strip() or len(raw) > 1000 or any(c in raw for c in "\r\n\0"):
            raise ValueError("give the path of a .zim file")
        p = Path(os.path.expandvars(os.path.expanduser(raw.strip().strip('"')))).resolve()
        if p.suffix.lower() != ".zim":
            raise ValueError("this is not a .zim file")
        if not p.is_file():
            raise ValueError(f"there is no file at {p}")
        with self.lock:
            if any(Path(b.path) == p for b in self.books):
                raise ValueError("this file is already in the library")
            if len(self.books) >= MAX_FILES:
                raise ValueError(f"the library holds {MAX_FILES} files at most")
            book = Book(str(p), book_id(str(p), {b.id for b in self.books}))
            if book.archive is None:
                raise ValueError(f"Mantissa can't read this file: {book.error}")
            self.books.append(book)
            self._save()
        log(f"added {book.title} ({p.name}, {book.articles} articles, {'full-text' if book.fulltext else 'titles'} index)")
        return self.state()

    def reopen(self) -> None:
        """Open again the files that could not be (libzim just installed)."""
        with self.lock:
            self.books = [Book(b.path, b.id) if b.archive is None else b for b in self.books]

    def remove(self, id_) -> dict:
        with self.lock:
            self.books = [b for b in self.books if b.id != id_]
            self._save()
        return self.state()

    def _save(self):
        if self.path is None:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"files": [b.path for b in self.books]}, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)


library = Library()         # (server.py puts the one next to the run config here)


def found() -> list:
    """.zim files in the places they are usually downloaded to (Kiwix's own folder, Downloads, Documents), not in the
    library yet: Settings offers them."""
    home = Path.home()
    dirs = [home / "Downloads", home / "Documents", home / "Documents" / "kiwix-desktop",
            home / ".local" / "share" / "kiwix-desktop", home / "Library" / "Application Support" / "kiwix-desktop"]
    out = []
    for d in dirs:
        try:
            out += sorted(str(f) for f in d.glob("*.zim") if f.is_file())
        except OSError:
            pass
    return out[:20]


# ------------------------------------------------------------------------------------------------ the tools
def tools() -> list[dict]:
    """offline_search and offline_read in the chat template's form, naming the files the library has."""
    names = ", ".join(dict.fromkeys(b.title for b in library.ready())) or "none"
    return [
        {"name": SEARCH,
         "description": f"Search the offline library on the user's computer ({names}). Returns the most relevant "
                        "passages of the best articles, each with its title, source and link. Use it for facts to "
                        "check, people, places, history, science, definitions. Write the query as a few key words.",
         "parameters": {"type": "object", "properties": {
             "query": {"type": "string", "description": "What to search for."}}, "required": ["query"]}},
        {"name": READ,
         "description": "Read an article of the offline library: its link from offline_search. With focus, only the "
                        "passages about it.",
         "parameters": {"type": "object", "properties": {
             "url": {"type": "string", "description": "The article's link."},
             "focus": {"type": "string", "description": "What to look for in the article."}},
             "required": ["url"]}},
    ]


def call(name: str, arguments, origin: str = "", cancel=None) -> dict:
    """One call from the tool loop, as websearch.call."""
    t0 = time.monotonic()
    args = arguments if isinstance(arguments, dict) else {}
    arg = lambda k: str(args.get(k) or "").strip()      # noqa: E731
    try:
        if name == SEARCH:
            text, ok = search(arg("query"), origin), True
        elif name == READ:
            text, ok = read(arg("url"), arg("focus")), True
        else:
            text, ok = f"error: there is no tool named {name!r}", False
    except ZimError as e:
        text, ok = f"error: {e}", False
    except Exception as e:                               # (a bug here must not end the chat)
        log(f"{name} failed: {e!r}")
        text, ok = f"error: {e}", False
    return {"server": None, "tool": name, "ok": ok, "text": text, "chars": len(text), "truncated": False,
            "ms": int((time.monotonic() - t0) * 1000)}


def found_paths(book: Book, query: str) -> list:
    """The articles the file's index finds for the question, best first: those with every word, then those with one
    of them (a model's query often has a word too many), then by title."""
    a, out = book.archive, []
    terms = sorted({w for w in re.split(r"\W+", query) if len(w) > 2}, key=len, reverse=True)[:4]
    with book.lock:                                      # (one search at a time in a file)
        # (libzim's queries have no OR: the words one at a time, the longest first)
        asked = ([query] + (terms if len(terms) > 1 else [])) if book.fulltext else []
        for q in asked:
            out += results(Searcher(a).search(Query().set_query(q)))
            if len(set(out)) >= PER_BOOK:
                break
        if len(set(out)) < PER_BOOK:
            out += results(SuggestionSearcher(a).suggest(query))
    return list(dict.fromkeys(out))[:PER_BOOK]


def results(search) -> list:
    """The first PER_BOOK paths (libzim 4 says get_results and gives results with a path, 3 getResults and paths)."""
    get = getattr(search, "get_results", None) or search.getResults
    return [r if isinstance(r, str) else r.path for r in get(0, PER_BOOK)]


def article(book: Book, path: str):
    """(title, path, text) of an article, its redirects followed; None for what isn't one (an image, a missing path)."""
    a = book.archive
    try:
        entry = a.get_entry_by_path(path)
    except KeyError:
        return None
    for _ in range(5):
        if not entry.is_redirect:
            break
        entry = entry.get_redirect_entry()
    item = entry.get_item()
    if not item.mimetype.startswith("text/html"):
        return None
    html = bytes(item.content)[:MAX_ARTICLE].decode("utf-8", "replace")
    title, text = W.extract(html)
    return (entry.title or title or entry.path), entry.path, text


def link(origin: str, book: Book, path: str) -> str:
    return f"{origin}/zim/{book.id}/{urllib.parse.quote(path)}"


def search(query: str, origin: str = "") -> str:
    query = query[:400]
    if not query:
        raise ZimError("Write what to search for in query.")
    books = library.ready()
    if not books:
        raise ZimError("The offline library has no files Mantissa can read.")
    per_book = []
    for b in books:
        try:
            per_book.append([(b, p) for p in found_paths(b, query)])
        except Exception as e:
            log(f"{b.title}: the search failed ({e!r})")
    found_ = []                                          # the files' results in turn: the best of each first
    for i in range(PER_BOOK):
        found_ += [r[i] for r in per_book if i < len(r)]
    articles, seen = [], set()
    for b, p in found_:
        got = article(b, p)
        if got and (b.id, got[1]) not in seen:
            seen.add((b.id, got[1]))
            articles.append((b, got))
    if not articles:
        return f'Nothing in the offline library ({", ".join(b.source for b in books)}) for "{query}". Try other words.'
    chunks = []
    for i, (_, (_, _, text)) in enumerate(articles):
        chunks += [(i, c) for c in W.chunk(text)]
    picked = rank(query, chunks, len(articles))
    return format_search(query, articles, chunks, picked, origin)


def rank(query: str, chunks, n: int):
    """As the web search's: BM25, and a little for the index's own order."""
    if not chunks:
        return []
    lexical = W.bm25(query, chunks)
    top = max(max(lexical), 1e-9)
    scores = [s / top + 0.15 * (1.0 - page / max(n, 1)) for s, (page, _) in zip(lexical, chunks)]
    order = [i for i in range(len(chunks)) if lexical[i] > 0]
    order.sort(key=lambda i: -scores[i])
    return order


def format_search(query, articles, chunks, picked, origin) -> str:
    chosen, per, used = [], {}, 0
    for i in picked:
        a, text = chunks[i]
        if per.get(a, 0) >= W.PER_PAGE or used + len(text) > W.BUDGET:
            continue
        per[a] = per.get(a, 0) + 1
        used += len(text)
        chosen.append(i)
        if len(chosen) >= W.PASSAGES:
            break
    out = [f'Offline library results for "{query}" (ZIM files on the user\'s computer):\n']
    shown, n = set(), 0
    for a, (book, (title, path, _)) in enumerate(articles):
        mine = [chunks[i][1] for i in chosen if chunks[i][0] == a]
        if not mine:
            continue
        n += 1
        shown.add(a)
        out.append(f"\n[{n}] {title}\nSource: {book.source}\n{link(origin, book, path)}\n")
        out += [f"{p}\n…\n" for p in mine]
    others = [(book, t, p) for a, (book, (t, p, _)) in enumerate(articles) if a not in shown]
    if others:
        out.append("\nOther articles (offline_read one to read it):\n" if n else "\nArticles found:\n")
        out += [f"- {t} ({book.source}) — {link(origin, book, p)}\n" for book, t, p in others]
    return "".join(out)


LINK = re.compile(r"(?:^|/)zim/([A-Za-z0-9_-]+)/(.+)$")


def is_link(raw: str) -> bool:
    """A link to the library's article (this server's /zim/...), as web_fetch may be given one."""
    return bool(LINK.search(urllib.parse.urlsplit(raw.strip()).path or ""))


def read(raw: str, focus: str = "") -> str:
    m = LINK.search(urllib.parse.urlsplit(raw.strip()).path or "")
    if not m:
        raise ZimError("Give the article's link from offline_search in url.")
    book = library.book(m.group(1))
    if book is None:
        raise ZimError("That file is no longer in the offline library.")
    got = article(book, urllib.parse.unquote(m.group(2)))
    if got is None:
        raise ZimError("There is no article at that link.")
    title, _, text = got
    head = f"{title}\nSource: {book.source}\n{raw.strip()}\n\n"
    if not text.strip():
        return head + "The article has no text."
    focus = focus.strip()
    if not focus or len(text) <= W.FETCH_MAX:
        return head + W.clip(text, W.FETCH_MAX).rstrip()
    chunks = [(0, c) for c in W.chunk(text)]
    return head + W.focused(text, chunks, W.rank(focus, chunks)).rstrip()


def fallback_note(why: str, text: str) -> str:
    """web_search's answer when the web can't be reached and the library answered instead."""
    return (f"The web search didn't work ({why}), so these come from the offline library on the user's computer. "
            "Cite them as Markdown links named as their source, such as [Wikipedia (ZIM)](link), and tell the user "
            f"the answer comes from the offline library.\n\n{text}")


# ------------------------------------------------------------------------------------------------ the article pages
# what the browser may do with an article: show it and its pictures, run none of its scripts, reach nothing else
PAGE_CSP = ("sandbox allow-popups allow-popups-to-escape-sandbox; default-src 'self' data:; script-src 'none'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-src 'none'; "
            "form-action 'none'; base-uri 'none'")


def entry_for(id_: str, path: str):
    """(status, mimetype or redirect, bytes) for GET /zim/<id>/<path>: an article, its pictures and styles; the file's
    main page for no path (a redirect, so its links resolve)."""
    book = library.book(id_)
    if book is None:
        return 404, "text/plain", b"This file is not in the offline library."
    a = book.archive
    if not path:
        if not a.has_main_entry:
            return 404, "text/plain", b"This file has no main page."
        main = a.main_entry
        for _ in range(5):
            if not main.is_redirect:
                break
            main = main.get_redirect_entry()
        return 302, f"/zim/{book.id}/{urllib.parse.quote(main.path)}", b""
    try:
        entry = a.get_entry_by_path(path)
    except KeyError:
        return 404, "text/plain", b"Not in this file."
    if entry.is_redirect:
        target = entry.get_redirect_entry()
        return 302, f"/zim/{book.id}/{urllib.parse.quote(target.path)}", b""
    item = entry.get_item()
    return 200, item.mimetype, bytes(item.content)
