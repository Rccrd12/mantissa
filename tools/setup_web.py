"""The setup in Mantissa's own window (Mantissa for Windows: Mantissa.exe, packaging/windows/app) instead of a console:
the steps, what runs now with its progress, the questions as cards with buttons, a failure with Try again.

mantissa.py uses it when Mantissa.exe started it (MANTISSA_APP=1 with MANTISSA_APP_READY, the window's note): the setup
is the same code as on the terminal's screen (tools/setup_tui.py) - setup.py's output functions hand everything to a
Bridge (setup_bridge.py) - and this module turns the Bridge's events into a board the window's page reads.  A small HTTP
server on 127.0.0.1 (a port the OS picks) serves the page (tools/setup_page/, Mantissa's fonts and icon from serve/web)
and the board; the window's note names its address, and Mantissa.exe shows it as it shows the server's page later.

* GET /api/state?rev=N   the board, once it has changed since N (a long poll: 20 s at most)
* GET /api/out?step=S&from=K   a step's output lines from K on
* POST /api/answer {"id", "value"}   the answer to the question on the board
* POST /api/stop-search   the search for the model on the board stops (what it found so far is kept)
* POST /api/open-log   the setup's whole output (mantissa-setup.log) in Notepad
* POST /api/app/quit   (Mantissa.exe, with its secret: its window was closed) the setup stops; what is done is kept
* GET /health   200 while this runs (Mantissa.exe checks the page it shows is still there)

The API wants this start's token (in the page's address, then a header), and only 127.0.0.1 as the Host: another
site open in a browser cannot read the board nor answer for the user.

Once the setup is done the board says Mantissa starts (the model loads) until the server's own page replaces it in the
window; this server then ends.  A failure stays on the page with its hint until it is read: Try again starts the setup
again (exit RETRY_EXIT for Mantissa.exe), Close ends Mantissa.

    python tools/setup_web.py --demo      the page with a made-up setup, in the browser (no GPU, nothing installed)
"""
from __future__ import annotations

import copy
import hmac
import json
import os
import queue
import re
import secrets
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))       # (setup.py)
import pc_fit  # noqa: E402
import pick_path  # noqa: E402
from setup_bridge import Bridge, curl_meter, describe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent / "setup_page"
WEB = ROOT / "serve" / "web"
# mantissa.py's steps (setup.step), as the terminal's screen names them
STEPS = {1: "This PC", 2: "Choices", 3: "Download", 4: "Download", 5: "Download", 6: "Preparing", 7: "Preparing",
         8: "Preparing", 9: "Speed test"}     # (the page lists the steps of one name as one)
TUNE_LABEL = "Tune Mantissa for this PC at the end"      # the choices card's box (mantissa.py's pc_tuning)
TUNE_ABOUT = ("5 to 8 minutes, with the PC busy: Mantissa measures a few engine settings on this PC (the CPU "
              "threads, and for some models the CPU lane or the PCIe share) and keeps one only when it is faster. "
              "Without it, the settings measured on the PC Mantissa is made on.")
CAN_PICK = os.name == "nt"          # Browse...: Windows' own folder dialog (--demo shows it anywhere)
DEMO_PICK = ""                      # (--demo: the folder Browse... "picks")
RETRY_EXIT = 77                     # the setup failed and Try again was pressed: Mantissa.exe starts it again
OUT_KEEP = 2000                     # a step's output lines the page can show (the log keeps all of them)
POLL_S = 20.0                       # GET /api/state's longest wait for a change
NINJA = re.compile(r"\[(\d+)/(\d+)\] ")               # ninja's "[412/1033] Building CUDA object ..."
PAIR = re.compile(r"\b(\w+) = ([^,()]+?)\s*(?=,|\(|$)")   # "m = measure, y = draft with it, n = no drafting (m/y/n)"
COMMAND = re.compile(r"^(curl|mkdir|wget|hf|huggingface-cli|git|pip|python\S*|cmake|\S+\.(?:bat|exe|sh))\b")
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".png": "image/png", ".svg": "image/svg+xml", ".woff2": "font/woff2"}


def paragraphs(lines: list) -> list:
    """Lines printed for a terminal (cut to its width, two spaces in) -> what a page shows: {"text"} paragraphs, the
    lines of one sentence joined, and {"code"} for a command or a path set further in."""
    out: list = []
    for raw in lines:
        if not raw.strip():
            out.append(None)                            # (a blank line ends a paragraph)
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        text = raw.strip()
        if text.startswith("> "):
            text = text[2:]
        code = indent >= 4 or bool(COMMAND.match(text))
        last = out[-1] if out else None
        if code:
            out.append({"code": text})
        elif last and "text" in last:
            last["text"] += " " + text
        else:
            out.append({"text": text})
    return [p for p in out if p]


PAREN = re.compile(r"\s*\([^()]*\)")
TECH = re.compile(r"\s*\([^()]*(?:--|\.bat\b|\.sh\b|sudo |\bpip\b)[^()]*\)")


def plain(text: str) -> str:
    """A step's title or what runs now, as the page says it: no parentheses ("the pack (the engine's index of the
    model file) and the MTP drafter" -> "the pack and the MTP drafter")."""
    t = text
    while PAREN.search(t):
        t = PAREN.sub("", t)
    return t.strip() or text.strip()


def brief(kind: str, text: str) -> str:
    """A check under a step, as the page shows it: an ok line up to its first " - " or "; ", without parentheses
    ("model: X - unsloth's GGUF of ... (Apache License 2.0, ...)" -> "model: X"); a warning whole (its reason is what
    it is for), less what is for a terminal (an option, a script, a command)."""
    if kind == "warn":
        return TECH.sub("", text).strip()
    return plain(re.split(r" - |; ", text, maxsplit=1)[0])


def window_hint(hint: str, me: str) -> str:
    """A failure's hint on the page: its parts that are not a command to type ("let the download finish, or delete the
    file and run START-MANTISSA.bat --download-model" -> "let the download finish") - the page has Try again, which is
    what "run START-MANTISSA.bat again" is there."""
    hint = re.sub(rf"\brun {re.escape(me)} again(?=$|[.;,])", "try again", hint or "")
    if hint == "try again":
        return ""
    parts = re.split(r",? or |, then |; ", hint)
    keep = [x for x in parts if me not in x and " --" not in x and not x.lstrip().startswith("--")]
    return ", or ".join(x.strip() for x in keep if x.strip())


def question_of(text: str, choices: list, default: str) -> tuple:
    """setup.ask's question and its answers -> (title, [(label, value)], default index): y/n as Yes / No, "m = measure,
    y = ..." as those words; the "(y/n)" at the end goes."""
    q = re.sub(r"\s*\((?:\w+/)+\w+\)\s*$", "", text.strip()).replace(" with these commands?", "?")
    if [c.lower() for c in choices] == ["y", "n"]:
        return q, [("Yes", choices[0]), ("No", choices[1])], choices.index(default) if default in choices else 0
    named = {k.lower(): v.strip() for k, v in PAIR.findall(q)}
    if named and all(c.lower() in named for c in choices):
        q = PAIR.sub("", q).strip(" ,:;-")
        labels = [(named[c.lower()][:1].upper() + named[c.lower()][1:], c) for c in choices]
    else:
        labels = [(c, c) for c in choices]
    return q, labels, choices.index(default) if default in choices else 0


class WindowBridge(Bridge):
    """The Bridge with what only the window asks (setup.UI.in_window): a folder, a yes or no with its facts, the
    search for the model with its Stop button."""
    in_window = True

    def __init__(self, log_path: Path | None):
        super().__init__(log_path)
        self.search_stop = threading.Event()            # set by the page's Stop: the search ends at its next folder

    def searching(self, spec: dict | None) -> bool:
        """The search for the model, on the page as it goes (mantissa.py's look_on_pc): {"whole": every drive or the
        usual places, "t0", "places": [{"label", "path", "state": wait | run | none | found | missing | skip | stopped,
        "folders"}], "folders", "where", "frac", "stopping"}; None: it ended."""
        return self._emit(("search", copy.deepcopy(spec)))

    def stop(self) -> None:
        self.search_stop.set()                          # (the window closed: a search ends at its next folder too)
        super().stop()

    def plan(self, steps: dict) -> bool:
        """The steps this setup has, {n: short name}, when they are not STEPS (Inkling 2 Mini has fewer)."""
        return self._emit(("plan", {int(k): str(v) for k, v in steps.items()}))

    def confirm(self, question: str, facts: list, yes: str = "Yes", no: str = "No"):
        """A question with a few facts under it ([(name, value)]) and two buttons: True for `yes`."""
        if not self._here():
            return None
        answer = self._wait("confirm", question.strip(), [(str(k), str(v)) for k, v in facts], yes, no)
        self._note("answer", f"  {question.strip()} " + " · ".join(f"{k}: {v}" for k, v in facts) +
                   f" -> {yes if answer else no}")
        return bool(answer)

    def choices(self, spec: dict):
        """Every choice on one card (Board.ev_choices: the models, their quants and contexts, the folder, the speed
        test), Install sends them: {"model": its id, "quant": the quant's id, "context": tokens, "folder": a path,
        "measure": bool}."""
        if not self._here():
            return None
        got = self._wait("choices", spec)
        self._note("answer", "  Your choices: " + " · ".join(f"{k}: {v}" for k, v in got.items()))
        return got

    def locate(self, question: str, intro: list, download: str, whole: str = "", there: dict | None = None):
        """The model not found on this PC: where the user has it (a folder or the file, on this PC), None for
        `download` (the button that downloads it), True for `whole` (the search of the whole PC; "": not offered), or
        {"model": its path} for one of the models of the folder shown before (there: mantissa.py's models_in)."""
        if not self._here():
            return None
        where = self._wait("locate", question.strip(), list(intro), download, whole, there)
        said = whole if where is True else where["model"] if isinstance(where, dict) else where or download
        self._note("answer", f"  {question.strip()} -> {said}")
        return True if where is True else where or None

    def folder(self, question: str, intro: list, default, need_gb: float, sub: str = ""):
        """Where the models go: the path typed or picked on the page (checked there: writable, room for the model)."""
        if not self._here():
            return None
        path = self._wait("folder", question.strip(), list(intro), str(default), float(need_gb), sub)
        self._note("answer", f"  {question.strip()} {path}")
        return path


class Board:
    """What the page shows, made from the Bridge's events (one thread: pump) - the steps with their checks and output,
    what runs now, the progress bar, the question waiting for an answer - and the page's answers back to the setup."""

    def __init__(self, bridge: Bridge, version: str, me: str, log_path: Path | None):
        self.bridge, self.version, self.me = bridge, version, me
        self.log_path = log_path
        self.cv = threading.Condition()
        self.rev = 0
        self.model = ""
        self.plan = dict(STEPS)                         # the steps the page lists (setup.UI.plan: another set)
        self.steps: dict = {0: self._step(0, "Starting")}
        self.cur = 0
        self.doing, self.doing_since, self.said_doing = "", time.time(), False
        self.bar = None                                  # (share done, what it says)
        self.bar_since = 0.0
        self.last = ""
        self.said: list = []                            # the lines said since the last question: the next one's context
        self.question = None                            # what the page shows
        self.search = None                              # the search for the model while it runs (WindowBridge.searching)
        self.looked: dict = {}                          # (another model checked on the choices' card: its verdicts)
        self.pending = None                             # (its id, the Future the setup waits on, the values)
        self.qid = 0
        self.phase = "setup"                            # setup -> starting | failed | stopped
        self.failure = None
        self.retry = False

    @staticmethod
    def _step(n: int, title: str) -> dict:
        return {"n": n, "title": title, "state": "wait", "t0": None, "t1": None, "notes": [], "out": deque(maxlen=OUT_KEEP),
                "lines": 0}

    # ---------------------------------------------------------------------------------------- the Bridge's events
    def pump(self) -> None:
        while True:
            event = self.bridge.events.get()
            if event[0] == "quit":
                return
            with self.cv:
                getattr(self, "ev_" + event[0], self.ev_other)(*event[1:])
                self.rev += 1
                self.cv.notify_all()

    def ev_other(self, *args) -> None:
        """(an event this page has no use for: the terminal's dashboard's)"""
        for a in args:
            if isinstance(a, Future) and not a.done():
                a.set_result(None)

    def out(self, kind: str, text: str) -> None:
        s = self.steps[self.cur]
        s["out"].append((kind, text))
        s["lines"] += 1

    def ev_model(self, name: str) -> None:
        self.model = name

    def ev_search(self, spec: dict | None) -> None:
        self.search = spec
        if spec is not None:
            self.bar = None                             # (a file's check after it: the bar under the places)

    def stop_search(self) -> bool:
        """The page's Stop: the search ends at its next folder (False: none runs)."""
        with self.cv:
            if self.search is None:
                return False
            self.bridge.search_stop.set()
            self.search["stopping"] = True
            self.rev += 1
            self.cv.notify_all()
        return True

    def ev_plan(self, steps: dict) -> None:
        """Another set of steps: one that ran already and is not in it keeps its name (3, when the model changes at 5)."""
        self.plan = {n: name for n, name in self.plan.items() if n in self.steps} | dict(steps)

    def ev_say(self, msg: str) -> None:
        self.out("say", msg)
        line = msg.strip()
        self.said.append(msg)
        indent = len(msg) - len(msg.lstrip(" "))
        if line.endswith("..."):                        # "Compiling the engine for sm_86 (...) ...": what runs now
            self.doing, self.doing_since, self.said_doing = plain(line.rstrip(". ")), time.time(), True
            self.last, self.said = "", []
        elif line and not line.startswith(">") and indent < 4 and not COMMAND.match(line):
            self.last = plain(line)                     # (a command, a path set in: not what the card says)

    def ev_step(self, n: int, title: str) -> None:
        self.end_step()
        title = plain(title)
        s = self.steps[n] = self._step(n, title[:1].upper() + title[1:])
        s["state"], s["t0"] = "run", time.time()
        self.cur = n
        self.doing, self.bar, self.last, self.said = "", None, "", []

    def end_step(self, state: str | None = None) -> None:
        s = self.steps.get(self.cur)
        if s and s["state"] == "run":
            s["t1"] = time.time()
            s["state"] = state or ("warn" if any(k == "warn" for k, _ in s["notes"]) else "done")

    def ev_ok(self, msg: str) -> None:
        self.steps[self.cur]["notes"].append(("ok", brief("ok", msg)))
        self.out("ok", msg)
        self.last = brief("ok", msg)
        self.said = []

    def ev_warn(self, msg: str) -> None:
        self.steps[self.cur]["notes"].append(("warn", brief("warn", msg)))
        self.out("warn", msg)
        self.last = brief("warn", msg)

    def ev_out(self, line: str) -> None:
        self.out("out", line)
        m = NINJA.match(line)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            if self.bar is None:
                self.bar_since = time.time()
            took = time.time() - self.bar_since
            left = (f" · about {clock(took * (total - done) / done)} left"
                    if took > 15 and done > total * 0.03 else "")
            self.bar = (done / total, f"{done} of {total}{left}")

    ev_live = ev_out

    def ev_status(self, line: str) -> None:
        meter = curl_meter(line)
        if meter:
            self.bar = meter
        elif line.strip():
            self.last = line.strip()

    def ev_progress(self, msg, frac) -> None:
        if msg is None:
            self.bar = None
        elif frac is not None:
            self.bar = (frac, re.sub(r"\s*\(\d+%\)", "", msg))   # (the page puts the share in front itself)
        else:
            self.last = plain(msg)

    def ev_run(self, cmd: list) -> None:
        if not self.said_doing or Path(cmd[0]).stem.lower() == "curl":
            self.doing, self.doing_since, self.said_doing = describe(cmd), time.time(), False
        self.bar = None

    def ev_ran(self, rc: int) -> None:
        self.bar = None
        self.doing, self.said_doing = "", False

    def ask_page(self, kind: str, fut: Future, question: str, intro: list, options: list, values: list, default: int,
                 outro: list, context: list) -> None:
        self.qid += 1
        self.pending = (self.qid, fut, values)
        self.question = {"id": self.qid, "kind": kind, "question": question, "intro": intro, "outro": outro,
                         "context": context, "default": default, "values": list(values),
                         "options": [{"label": lab, "note": note, "about": about} for lab, note, about in options]}

    def ev_ask(self, question: str, choices: list, default: str, fut: Future) -> None:
        title, labels, d = question_of(question, choices, default)
        context = [p for p in paragraphs(self.said) if "text" in p]    # (no commands: they are in the log)
        if not title and context and "text" in context[0]:
            title = context.pop(0)["text"]
        self.ask_page("yn" if choices == ["y", "n"] else "ask", fut, title or "Your choice", [], [(lab, None, None) for
                      lab, _ in labels], [v for _, v in labels], d, [], context)

    def ev_choose(self, question, intro, options, default, outro, fut: Future) -> None:
        self.ask_page("choose", fut, question.strip(), [" ".join(x.strip() for x in intro)], list(options),
                      list(range(len(options))), default, [" ".join(x.strip() for x in outro)] if outro else [], [])

    def ev_confirm(self, question: str, facts: list, yes: str, no: str, fut: Future) -> None:
        """A yes or no with its facts (what, how much, where): nothing said before it (that is in the log)."""
        self.ask_page("confirm", fut, question, [], [(yes, None, None), (no, None, None)], [True, False], 0, [], [])
        self.question["facts"] = [{"name": k, "value": v} for k, v in facts]

    def ev_choices(self, spec: dict, fut: Future) -> None:
        """The choices' card: spec = {"question", "intro", "models": [{"id", "label", "note", "about", "measure",
        "quants": [{"id", "label", "size_gb", "need_gb", "sub", "note", "about", "memory": [a text per context]}],
        "quant", "contexts": [{"value", "label", "note"}], "context"}], "model", "path", "measure_label",
        "measure_about", "tune_label", "tune_about", "warnings": [{"text", "tip"}]} - the page keeps what is chosen;
        answer() checks it.  tune_label: a box (off at first) for the tuning for this PC at the end, whatever the
        model; warnings: what this PC runs into whatever is chosen."""
        self.ask_page("choices", fut, spec.get("question") or "Your choices", list(spec.get("intro") or []), [], [], 0,
                      [], [])
        self.question.update({k: spec[k] for k in ("models", "model", "path", "measure_label", "measure_about",
                                                   "tune_label", "tune_about", "add_contexts", "add_context",
                                                   "add_families", "add_own", "warnings") if k in spec})
        self.looked = {}
        self.question["can_pick"] = CAN_PICK

    def ev_locate(self, question: str, intro: list, download: str, whole: str, there: dict | None, fut: Future) -> None:
        """Where the model is, typed or picked (Browse...), `download` ("" for it), `whole` (the search of the whole
        PC: {"whole": true} for it, when it is offered) or one of the models `there` that can run ({"model": its path})."""
        self.ask_page("locate", fut, question, [" ".join(x.strip() for x in intro)], [(download, None, None)], [""], 0,
                      [], [])
        self.question.update(can_pick=CAN_PICK, whole=whole, there=there)

    def chosen(self, value) -> dict | None:
        """The choices' card's answer as the setup takes it, or None when it is not one the card offered."""
        q = self.question
        try:
            m = q["models"][int(value["model"])]
            qu = m["quants"][int(value["quant"])]
            ctx = m["contexts"][int(value["context"])]
        except (KeyError, IndexError, TypeError, ValueError):
            return None
        info = folder_info(str(value.get("folder") or ""), float(qu["need_gb"]), qu["sub"])
        if info["error"]:
            return None
        return {"model": m["id"], "quant": qu["id"], "context": int(ctx["value"]), "folder": info["path"],
                "measure": bool(m.get("measure")) and bool(value.get("measure")),
                "tune": bool(q.get("tune_label")) and bool(value.get("tune"))} | \
            ({"verdict": self.looked.get(qu["id"])} if m["id"] == "add" else {})

    def look(self, source: str, quant: str | None = None, opener=None) -> dict:
        """Another model typed on the choices' card (tools/model_add.py, its header only): {"verdict"}, and for one that
        runs here the card's models with it added (id "add", the one added last replacing it) and its "index" - Install
        then sets it up as --add-model would -, or, for a repository's file the card has already, the "index" of its
        model and its "quant".  ValueError: not a model, or not on Hugging Face; OSError: no answer."""
        import model_add as MA
        v = MA.look(source, quant or None, opener)
        with self.cv:
            q = self.question
            if not q or q.get("kind") != "choices" or not q.get("add_contexts"):
                raise ValueError("Nothing to choose now.")
            if v["kind"] == "file" and v["ok"] and v["family"] not in (q.get("add_families") or (v["family"],)):
                v = dict(v, ok=False, problems=[f"the {v['engine']} doesn't run on this PC's GPU"])
            if v["kind"] == "folder":
                for r in v["files"]:
                    if r["ok"] and r["family"] not in (q.get("add_families") or (r["family"],)):
                        r.update(ok=False, problems=[f"the {r['engine']} doesn't run on this PC's GPU"])
                v["files"].sort(key=lambda r: r["ok"] is False)
            if v["kind"] != "file" or not v["ok"]:
                return {"verdict": v}
            on = next(((i, j) for i, m in enumerate(q["models"]) if m["id"] == v["family"]
                       for j, x in enumerate(m["quants"]) if x["id"] == v["listed"]), None) if v.get("listed") else None
            if on:
                return {"verdict": v, "models": q["models"], "index": on[0], "quant": on[1]}
            models = [m for m in q["models"] if m["id"] != "add"] + [added_model(v, q)]
            q["models"] = models
            self.looked[v["source"]] = v
        return {"verdict": v, "models": models, "index": len(models) - 1}

    def ev_folder(self, question: str, intro: list, default: str, need_gb: float, sub: str, fut: Future) -> None:
        """Where the models go: a path, typed or picked (Browse... : Windows' own folder dialog)."""
        self.ask_page("folder", fut, question, [" ".join(x.strip() for x in intro)], [], [], 0, [], [])
        self.question.update({"path": default, "need_gb": need_gb, "sub": sub, "can_pick": CAN_PICK,
                              "info": folder_info(default, need_gb, sub)})

    def ev_fail(self, msg: str, hint, fut: Future) -> None:
        self.end_step("fail")
        self.doing, self.bar = "", None
        self.failure = {"msg": msg, "hint": hint or ""}
        self.phase = "failed"
        hint = window_hint(hint, self.me)
        self.ask_page("fail", fut, msg, [hint] if hint else [], [("Try again", None, None), ("Close", None, None)],
                      ["retry", "close"], 0, [], [])

    def ev_end(self, end: tuple) -> None:
        kind = end[0]
        self.end_step("fail" if kind in ("fail", "error") else None)
        self.doing, self.bar, self.question, self.pending, self.search = "", None, None, None, None
        if kind == "done":
            self.phase = "starting" if end[1] is not None else "nothing"
            self.doing, self.doing_since = "Starting Mantissa", time.time()
        elif kind == "stopped":
            self.phase = "stopped"
        else:
            self.phase = "failed"
            if self.failure is None:
                self.failure = {"msg": str(end[1]) if kind == "error" else f"the setup ended ({end[1]})", "hint": ""}

    # ---------------------------------------------------------------------------------------- the page's side
    def state(self) -> dict:
        steps = []
        for n, s in sorted(self.steps.items()):
            if n == 0:
                continue
            steps.append({k: s[k] for k in ("n", "title", "state", "t0", "t1", "lines")} |
                         {"short": self.plan.get(n, s["title"]), "notes": [{"kind": k, "text": t} for k, t in s["notes"]]})
        known = {s["n"] for s in steps}
        for n, title in self.plan.items():          # (the steps still to come, as the terminal's tabs show them)
            if n not in known and n > self.cur:
                steps.append({"n": n, "title": title, "short": title, "state": "wait", "t0": None, "t1": None,
                              "lines": 0, "notes": []})
        steps.sort(key=lambda s: s["n"])
        return {"rev": self.rev, "now": time.time(), "version": self.version, "model": self.model, "phase": self.phase,
                "cur": self.cur, "steps": steps, "doing": self.doing, "doing_since": self.doing_since,
                "bar": {"frac": max(0.0, min(1.0, float(self.bar[0]))), "info": self.bar[1]} if self.bar else None,
                "last": self.last, "question": self.question, "failure": self.failure, "search": self.search,
                "log": str(self.log_path) if self.log_path else ""}

    def wait(self, rev: int, timeout: float = POLL_S) -> dict:
        with self.cv:
            self.cv.wait_for(lambda: self.rev != rev, timeout=timeout)
            return self.state()

    def lines(self, step: int, start: int) -> dict:
        with self.cv:
            s = self.steps.get(step)
            if s is None:
                return {"lines": [], "next": 0}
            out, total = list(s["out"]), s["lines"]
        first = total - len(out)                        # (the oldest still kept)
        start = max(start, first)
        return {"lines": [{"kind": k, "text": t} for k, t in out[start - first:]], "next": total}

    def answer(self, qid: int, value) -> bool:
        with self.cv:
            if self.pending is None or self.pending[0] != qid:
                return False
            _, fut, values = self.pending
            if self.question and self.question["kind"] == "choices":
                value = self.chosen(value) if isinstance(value, dict) else None
                if value is None:
                    return False
            elif self.question and self.question["kind"] == "locate":
                if isinstance(value, dict) and value.get("whole") is True:
                    if not self.question.get("whole"):
                        return False
                    value = True
                elif isinstance(value, dict):
                    there = (self.question.get("there") or {}).get("models") or []
                    if value.get("model") not in [r["path"] for r in there if r["ok"] is not False]:
                        return False
                    value = {"model": value["model"]}
                elif value != "":
                    place = model_place(value if isinstance(value, str) else "")
                    if not place["exists"]:
                        return False
                    value = place["path"]
            elif self.question and self.question["kind"] == "folder":
                q = self.question
                info = folder_info(value if isinstance(value, str) else "", q["need_gb"], q["sub"])
                if info["error"]:
                    return False
                value = info["path"]
            elif value not in values:
                return False
            self.pending, self.question = None, None
            if value == "retry":
                self.retry = True
            self.said, self.last = [], ""                # (what led to the question is not what runs after it)
            self.rev += 1
            self.cv.notify_all()
        fut.set_result(value)
        return True

    def stop(self) -> None:
        """The window was closed: the setup stops (what is finished is kept, and continues next time)."""
        self.bridge.stop()
        with self.cv:
            pending, self.pending, self.question = self.pending, None, None
            self.phase = "stopped"
            self.rev += 1
            self.cv.notify_all()
        if pending is not None and not pending[1].done():
            pending[1].set_exception(KeyboardInterrupt())


def clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


# -------------------------------------------------------------------------------------------- the page's server
class Handler(BaseHTTPRequestHandler):
    server_version = "MantissaSetup"
    board: Board
    token: str
    app_token: str
    port: int

    def log_message(self, *args) -> None:               # (the setup's output is the log, not every request)
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json", cache: bool = False) -> None:
        try:
            self._write(code, body, ctype, cache)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                                        # (the page went away mid-answer: a reload, the window closed)

    def _write(self, code: int, body: bytes, ctype: str, cache: bool) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                                                        "style-src 'self'; script-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, value, code: int = 200) -> None:
        self._send(code, json.dumps(value).encode("utf-8"))

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in (f"127.0.0.1:{self.port}", f"localhost:{self.port}")

    def _token_ok(self) -> bool:
        return hmac.compare_digest(self.headers.get("X-Setup-Token", ""), self.token)

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._send(403, b"{}")
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        if u.path == "/health":
            return self._json({"ok": True, "setup": True})
        if u.path.startswith("/api/"):
            if not self._token_ok():
                return self._json({"error": "token"}, 403)
            try:
                if u.path == "/api/state":
                    return self._json(self.board.wait(int(q.get("rev", "-1"))))
                if u.path == "/api/folder":             # (what the page says under the path as it is typed)
                    asked = self.board.question or {}
                    need, sub = float(asked.get("need_gb") or 0), str(asked.get("sub") or "")
                    if asked.get("kind") == "choices":  # (the quant chosen: one the card offers)
                        qu = next((x for m in asked["models"] for x in m["quants"] if x["sub"] == q.get("sub")), None)
                        need, sub = (float(qu["need_gb"]), qu["sub"]) if qu else (0.0, "")
                    return self._json(folder_info(q.get("path", ""), need, sub))
                if u.path == "/api/look":               # (another model typed on the choices' card)
                    try:
                        return self._json(self.board.look(q.get("source", ""), q.get("quant")))
                    except ValueError as e:
                        return self._json({"error": str(e)})
                    except OSError:
                        return self._json({"error": "Hugging Face doesn't answer. Check the connection."})
                if u.path == "/api/have":               # (where the user says the model is: there or not)
                    return self._json(model_place(q.get("path", "")))
                if u.path == "/api/out":
                    return self._json(self.board.lines(int(q.get("step", "0")), int(q.get("from", "0"))))
            except ValueError:
                return self._json({"error": "bad request"}, 400)
            return self._json({"error": "not found"}, 404)
        f = static(u.path)
        if f is None:
            return self._send(404, b"not found", "text/plain")
        self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"), cache=f.suffix == ".woff2")

    do_HEAD = do_GET

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._json({"error": "host"}, 403)
        u = urlparse(self.path)
        try:
            n = min(int(self.headers.get("Content-Length") or 0), 1 << 16)
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json({"error": "bad request"}, 400)
        if u.path == "/api/app/quit":                   # (Mantissa.exe: its window was closed)
            if not (self.app_token and hmac.compare_digest(self.headers.get("X-Mantissa-App", ""), self.app_token)):
                return self._json({"error": "forbidden"}, 403)
            if self.board.phase == "starting":          # (the setup is done: the window ends what runs now itself)
                return self._json({"error": "the setup is over"}, 409)
            self._json({"ok": True})
            self.board.stop()
            return None
        if not self._token_ok():
            return self._json({"error": "token"}, 403)
        if u.path == "/api/answer":
            try:
                ok = self.board.answer(int(body.get("id")), body.get("value"))
            except (TypeError, ValueError):
                ok = False
            return self._json({"ok": ok}, 200 if ok else 409)
        if u.path == "/api/stop-search":
            return self._json({"ok": self.board.stop_search()})
        if u.path == "/api/pick-folder":                # (Browse...: Windows' own folder dialog)
            return self._json({"path": pick_folder(str(body.get("start") or ""))})
        if u.path == "/api/pick-model":                 # (Browse...: a model's file, or the folder it is in)
            return self._json({"path": DEMO_PICK or pick_path.model(str(body.get("start") or ""))})
        if u.path == "/api/open-log":
            return self._json({"ok": open_file(self.board.log_path)})
        return self._json({"error": "not found"}, 404)


def added_model(v: dict, q: dict) -> dict:
    """Another model that runs here (tools/model_add.py's verdict) as the choices' card shows a model: its one file,
    the contexts of its family's card when the card has it, else the ones it was trained for."""
    same = next((m for m in q["models"] if m["id"] == v["family"]), None) or (q.get("add_own") or {}).get(v["family"])
    if same is not None:
        contexts, context = same["contexts"], same["context"]
    else:
        trained = int(v.get("context_trained") or 0)
        contexts = [c for c in q["add_contexts"] if not trained or int(c["value"]) <= trained] or q["add_contexts"][:1]
        want = int(q.get("add_context") or contexts[0]["value"])
        context = max((i for i, c in enumerate(contexts) if int(c["value"]) <= want), default=0)
    local = bool(v.get("path"))
    extra = float((same or v).get("extra_gb" if same else "drafter_gb") or 0)   # (what comes with it: a drafter, an image encoder)
    size = float(v.get("size_gb") or 0) + (0 if local else extra)
    pc = q.get("pc") or {}
    short = pc and v.get("experts_gib") and pc_fit.warning(v["family"], float(v.get("size_gb") or 0), pc["ram_gib"], pc["vram_gb"], v["experts_gib"])
    return {"id": "add", "label": v["name"], "note": None, "measure": False, "on_pc": local,
            "about": " ".join(v.get("notes") or []), "warnings": [*(v.get("warnings") or []), *([short] if short else [])],
            "quants": [{"id": v["source"], "label": v.get("quant") or Path(v["path"]).name, "size_gb": size,
                        "left_gb": extra if local else round(size, 1), "need_gb": round((extra if local else size) + 1, 1),
                        "sub": "" if local else v["repo"].replace("/", "--"), "note": None, "about": "",
                        "memory": None, "on_pc": local}],
            "quant": 0, "contexts": contexts, "context": context}


def model_place(raw: str) -> dict:
    """Where the user says the model already is (a folder, or the file): the path it means, whether it is there."""
    raw = str(raw or "").strip().strip('"')
    p = Path(os.path.expandvars(raw)).expanduser() if raw else None
    ok = bool(p and p.is_absolute() and p.exists())
    return {"path": str(p) if p else "", "exists": ok}


def folder_info(raw: str, need_gb: float, sub: str = "") -> dict:
    """A models folder typed or picked on the page: the path it means, the free space there, and why it cannot be
    used (empty when it can).  need_gb: what the model needs, less what is already in <path>/<sub> (a download begun
    there before)."""
    import shutil
    raw = str(raw or "").strip().strip('"')
    out = {"path": raw, "free_gb": None, "need_gb": round(need_gb, 1), "error": ""}
    if not raw:
        out["error"] = "Write the folder's whole path, or choose it with Browse."
        return out
    p = Path(os.path.expandvars(raw)).expanduser()
    if not p.is_absolute() or (os.name == "nt" and not p.drive):
        out["error"] = r"Write the folder's whole path, for example D:\Mantissa-models."
        return out
    out["path"] = str(p)
    base = p
    while not base.exists() and base.parent != base:
        base = base.parent
    if not base.is_dir():
        out["error"] = f"{base} is a file, not a folder." if base.exists() else f"{p.anchor} is not a drive on this PC."
        return out
    if not os.access(base, os.W_OK):
        out["error"] = "Mantissa cannot write there: choose a folder of yours."
        return out
    have = 0
    if sub and (p / sub).is_dir():
        have = sum(f.stat().st_size for f in (p / sub).glob("*.gguf") if f.is_file()) / 1e9
    need = max(0.0, need_gb - have)
    free = shutil.disk_usage(base).free / 1e9
    out.update(free_gb=round(free, 1), need_gb=round(need, 1))
    if free < need:
        out["error"] = f"Only {free:.0f} GB free there: the model needs about {need:.0f} GB."
    return out


PICK_PS = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$d = New-Object System.Windows.Forms.FolderBrowserDialog
$d.Description = 'Where Mantissa keeps its models (each in a folder of its own)'
$d.ShowNewFolderButton = $true
if ($env:MANTISSA_PICK_START -and (Test-Path $env:MANTISSA_PICK_START)) { $d.SelectedPath = $env:MANTISSA_PICK_START }
$owner = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true; ShowInTaskbar = $false }
if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($d.SelectedPath) }
"""


def pick_folder(start: str = "") -> str:
    """Windows' own folder dialog, in front of the window: the folder chosen, or "" (cancelled, or not Windows)."""
    if DEMO_PICK:
        return DEMO_PICK
    if os.name != "nt":
        return ""
    import base64
    import subprocess
    base = Path(start)
    while start and not base.exists() and base.parent != base:
        base = base.parent
    cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
           base64.b64encode(PICK_PS.encode("utf-16-le")).decode("ascii")]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=3600, env=dict(os.environ, MANTISSA_PICK_START=str(base)),
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.decode("utf-8", "replace").strip()


def static(path: str) -> Path | None:
    """The page's files: tools/setup_page/, and Mantissa's fonts and icon from serve/web."""
    if path in ("/", "/index.html"):
        return PAGE / "index.html"
    if path == "/icon.png":
        return WEB / "icon-192.png"
    name = path.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[\w.-]+", name) or name.startswith("."):
        return None
    for base, prefix in ((PAGE, "/"), (WEB / "fonts", "/fonts/")):
        if path == prefix + name and (base / name).is_file() and (base / name).suffix in TYPES:
            return base / name
    return None


def open_file(path: Path | None) -> bool:
    if path is None or not Path(path).is_file():
        return False
    try:
        if os.name == "nt":
            os.startfile(str(path))                     # noqa: S606 - the setup's own log, in its default app
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def write_note(note_path: str | None, note: dict) -> None:
    """The window's note (MANTISSA_APP_READY), written whole: a temporary file, then renamed."""
    if not note_path:
        return
    try:
        tmp = f"{note_path}.{os.getpid()}.tmp"
        Path(tmp).write_text(json.dumps(note), encoding="utf-8")
        os.replace(tmp, note_path)
    except OSError:
        pass


def read_note(note_path: str | None) -> dict:
    try:
        return json.loads(Path(note_path).read_text(encoding="utf-8")) if note_path else {}
    except (OSError, ValueError):
        return {}


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        """(a connection the page dropped is no error worth a traceback in the setup's output)"""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class Page:
    """The page's server, in a thread of its own, for as long as the window may show it."""

    def __init__(self, board: Board, port: int = 0, app_token: str = "", token: str | None = None):
        self.token = token or secrets.token_urlsafe(24)
        handler = type("BoundHandler", (Handler,), {"board": board, "token": self.token, "app_token": app_token})
        self.httpd = QuietServer(("127.0.0.1", port), handler)
        self.httpd.daemon_threads = True
        handler.port = self.httpd.server_address[1]
        self.port = handler.port
        self.url = f"http://127.0.0.1:{self.port}/?t={self.token}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="setup-page", daemon=True)

    def start(self) -> "Page":
        self.thread.start()
        return self

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def linger(page: Page, note_path: str | None, longest_s: float = 3 * 3600) -> None:
    """After the setup: the page keeps saying Mantissa starts until the window shows the server's page (its note names
    another address) or says why it stopped; then this server ends."""
    def watch():
        end = time.time() + longest_s
        while time.time() < end:
            note = read_note(note_path)
            url = str(note.get("url") or "")
            if (url and not url.startswith(f"http://127.0.0.1:{page.port}/")) or note.get("state") == "failed" or \
                    not note_path:
                time.sleep(15)                          # (the window moves on first)
                break
            time.sleep(1)
        page.close()
    threading.Thread(target=watch, name="setup-page-linger", daemon=True).start()


def run(body, version: str, log_path: Path | None, me: str, note_path: str | None = None, app_token: str = "",
        port: int = 0, on_ready=None):
    """body() - mantissa.py's set_up - with the window's page in front of it: returns what it returns (the config, or
    None when the model was not downloaded).  A failure stays on the page until it is read; Try again exits with
    RETRY_EXIT (Mantissa.exe starts the setup again), Close ends Mantissa.  A stop (the window closed) is a
    KeyboardInterrupt here.  log_path: the setup's whole output."""
    import setup as S
    bridge = WindowBridge(log_path)
    board = Board(bridge, version, me, log_path)
    page = Page(board, port, app_token).start()
    pump = threading.Thread(target=board.pump, name="setup-board", daemon=True)
    pump.start()
    S.UI = bridge                                       # (in_window - setup.fail: the page says why, not the splash)
    ends: queue.SimpleQueue = queue.SimpleQueue()

    def work():
        try:
            end = ("done", body())
        except KeyboardInterrupt:
            end = ("stopped", None)
        except SystemExit as e:
            end = ("fail", bridge.failure or (f"the setup ended (exit {e.code})", None))
        except BaseException as e:                      # noqa: BLE001 - a bug: raised again below
            end = ("error", e)
        bridge.events.put(("end", end))
        ends.put(end)

    worker = threading.Thread(target=work, name="setup", daemon=True)
    bridge.thread = worker
    write_note(note_path, {"state": "setup", "url": page.url, "pid": os.getpid()})
    print(f"The setup runs in Mantissa's window: {page.url.split('?')[0]}", flush=True)
    if on_ready:
        on_ready(page.url)
    worker.start()
    try:
        while True:
            try:
                end = ends.get(timeout=0.5)
                break
            except queue.Empty:
                continue
    except KeyboardInterrupt:
        board.stop()
        end = ("stopped", None)
    bridge.closed = True
    with board.cv:                                      # (the board has taken the end before anything else happens)
        board.cv.wait_for(lambda: board.phase != "setup", timeout=5)
    kind, value = end
    if kind == "done" and value is None and board.phase == "nothing":
        kind, value = again_or_close(board)
    S.UI = None
    for line in bridge.summary(whole=kind != "done" or value is None):
        print(line)
    if log_path:
        print(f"\n  The setup's whole output: {log_path}", flush=True)
    bridge.log.close()
    if kind == "done":
        linger(page, note_path)
        return value
    page.close()
    if kind == "again":
        print("  Starting the setup again.", flush=True)
        raise SystemExit(RETRY_EXIT)
    if kind == "closed":
        raise SystemExit(0)
    if kind == "fail":
        msg, hint = value
        print(f"\n  [X]  {msg}" + (f"\n       {hint}" if hint else ""), flush=True)
        if board.retry:
            print("  Starting the setup again.", flush=True)
            raise SystemExit(RETRY_EXIT)
        raise SystemExit(0)                             # (read and closed on the page: Mantissa ends)
    if kind == "error":
        raise value
    print(f"  Stopped: everything finished so far is kept, and {me} continues where it stopped.", flush=True)
    raise KeyboardInterrupt


def again_or_close(board: Board) -> tuple:
    """The model was not downloaded (the answer was No): the page says so, and asks whether to set up again."""
    fut: Future = Future()
    with board.cv:
        board.ask_page("nothing", fut, "Nothing was downloaded",
                       ["Mantissa needs the model's files to run. Set up again when you are ready to download them; "
                        "everything finished so far is kept."],
                       [("Set up again", None, None), ("Close", None, None)], ["retry", "close"], 0, [], [])
        board.rev += 1
        board.cv.notify_all()
    try:
        return ("again", None) if fut.result() == "retry" else ("closed", None)
    except KeyboardInterrupt:
        return "stopped", None


# -------------------------------------------------------------------------------------------- --demo
def demo_there(where: str) -> dict:
    """--demo: a folder of the user's own models, as mantissa.py's models_in gives it."""
    import model_add as MA

    def row(name, gb, family=None, problem=None):
        return {"name": name, "where": "", "path": f"{where}/{name}.gguf", "size_gb": gb, "files": 1,
                "ok": problem is None, "family": family, "engine": MA.ENGINE_SHOWN.get(family),
                "problems": [problem] if problem else []}
    return {"folder": where, "partial": False, "note": MA.NOT_MEASURED, "models": [
        row("Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL", 17.7, "moe"), row("Ministral-3-14B-Instruct-Q5_K_M", 9.6, "llama"),
        row("gemma-4-26B-A4B-it-UD-Q6_K", 22.1, problem="it is incomplete, 22.1 GB of 23.3"),
        row("GLM-4.7-Flash-Q8_0", 31.8, problem="GLM-4.7-Flash-Q8_0-00002-of-00002.gguf is missing")]}


def demo_body(fast: float = 1.0):
    """A made-up setup with each kind of event (no GPU, nothing installed): the page's look, in a browser."""
    import setup as S

    def nap(s):
        time.sleep(s * fast)

    S.model_named("Qwen4-35B-A3B")
    S.say("v2.0.0 - Qwen4-35B-A3B on your own GPU(s).")
    S.step(1, "this PC")
    S.say("  Looking at this PC ...")
    nap(1.0)
    S.ok("Python 3.12.10 (C:\\Users\\you\\AppData\\Local\\Programs\\Mantissa\\python)")
    nap(.4)
    S.ok("RAM: 31 GB, 16 GB available now - more RAM keeps more experts close and is faster")
    nap(.4)
    S.ok("CPU: Intel(R) Core(TM) Ultra 9 285H (AVX2, 16 threads)")
    nap(.4)
    S.ok("GPU 0: NVIDIA GeForce RTX 5070 Laptop GPU, 8.0 GB, compute 12.0, driver 581.15")
    S.ok("the engine comes compiled for this GPU (sm_120): no CUDA toolkit or compiler needed")
    S.step(2, "your choices")
    rows = [("GSQ-RCO-IQ3_XXS", 27.1, "recommended for this PC",
             "11.3 GiB of experts in RAM; IQ1_M-IQ3_S experts chosen layer by layer (GSQ-RCO), BF16 token embedding"),
            ("UD-IQ3_XXS", 28.7, None, "12.6 GiB of experts in RAM; unsloth's dynamic 3-bit"),
            ("UD-IQ3_S", 29.8, None, "13.5 GiB of experts in RAM; unsloth's dynamic 3-bit"),
            ("UD-Q3_K_XL", 30.9, None, "14.5 GiB of experts in RAM; unsloth's dynamic 3-bit, larger"),
            ("UD-IQ4_XS", 32.0, None, "15.5 GiB of experts in RAM; unsloth's dynamic 4-bit"),
            ("UD-IQ4_NL", 33.1, None, "16.5 GiB of experts in RAM; unsloth's dynamic 4-bit"),
            ("UD-Q4_K_S", 34.2, None, "17.5 GiB of experts in RAM; unsloth's dynamic 4-bit, measured the most"),
            ("UD-Q4_K_M", 35.2, None, "18.4 GiB of experts in RAM"),
            ("UD-Q4_K_XL", 36.2, None, "19.3 GiB of experts in RAM; the closest to the full model")]
    sizes = [("16K", "0.1 GB of VRAM"), ("32K", "0.2 GB of VRAM"), ("64K", "0.4 GB of VRAM"), ("128K", "0.8 GB of VRAM"),
             ("256K", "0.2 GB of VRAM + 2.7 GB of RAM"), ("512K", "0.2 GB of VRAM + 5.6 GB of RAM"),
             ("1M", "0.2 GB of VRAM + 11.3 GB of RAM")]
    ctx = lambda ks, rec: [{"value": int(k[:-1]) * (1048576 if k.endswith("M") else 1024), "label": k,   # noqa: E731
                            "note": "recommended for this PC" if k == rec else None} for k in ks]
    got = S.UI.choices({
        "question": "How should Mantissa be set up?",
        "intro": ["All set to what fits this PC best. Change what you like, then Install."],
        "models": [{"id": "qwen", "label": "Qwen4-35B-A3B", "note": "recommended", "measure": True,
                    "about": "The larger model: 35B parameters, reads pictures, contexts up to 1M. Its experts sit in "
                             "RAM and the most used in VRAM.",
                    "quants": [{"id": q, "label": q, "size_gb": gb + 1.7, "need_gb": gb + 4.7,
                                "sub": f"Qwen4-35B-A3B-{q}", "note": note, "about": about + ".",
                                "memory": [f"{v} for its memory" for _, v in sizes]} for q, gb, note, about in rows],
                    "quant": 0, "contexts": ctx([k for k, _ in sizes], "64K"), "context": 2},
                   {"id": "ik2", "label": "Inkling 2 Mini", "note": None, "measure": False,
                    "about": "The smaller one: a smaller download, text only here. On a 24 GB card all of it fits in "
                             "VRAM and it is very fast; on a smaller one its experts sit in RAM.",
                    "quants": [{"id": "", "label": "UD-Q4_K_XL", "size_gb": 17.6, "need_gb": 18.6,
                                "sub": "Inkling-2-Mini", "note": None, "about": "", "memory": None}],
                    "quant": 0, "contexts": ctx(["16K", "32K", "64K", "128K"], "64K"), "context": 2}],
        "model": 0, "path": str(Path.home() / "Mantissa-data" / "models"),
        "measure_label": "Measure the speed at the end",
        "tune_label": TUNE_LABEL, "tune_about": TUNE_ABOUT,
        "add_contexts": ctx(["8K", "16K", "32K", "64K", "128K", "256K"], None), "add_context": 32768,
        "add_families": ["qwen", "ik2", "gemma4", "moe", "llama"],
        "measure_about": "1-2 minutes: Mantissa checks which drafter makes answers faster on this PC. Without it, "
                         "it uses DFlash 2."})
    if got is None:
        return None
    S.ok(f"model: {got['model']} {got['quant']}")
    S.ok(f"context: {got['context'] // 1024}K tokens")
    S.ok(f"model folder: {got['folder']}")
    measure = got["measure"]
    if not measure:
        S.UI.plan({k: v for k, v in STEPS.items() if k != 9})
    S.step(3, "Python packages")
    S.say("  Checking the Python packages ...")
    nap(1.2)
    S.ok("the Python packages are in place")
    S.step(4, "the engine")
    S.ok("prebuilt engine for sm_120: nothing to compile")
    S.step(5, "the model (Qwen4-35B-A3B · ISTA-DASLab GSQ-RCO-IQ3_XXS)")
    S.say("  Looking for the model on this PC ...")
    me = "C:\\Users\\you"
    demo_search([("Mantissa's models", f"{me}\\Mantissa-data\\models", "none"),
                 ("Hugging Face", f"{me}\\.cache\\huggingface\\hub", "wait"),
                 ("LM Studio", f"{me}\\.lmstudio\\models", "missing"), ("Downloads", f"{me}\\Downloads", "wait"),
                 ("Desktop", f"{me}\\Desktop", "wait"), ("Documents", f"{me}\\Documents", "wait")], False, nap)
    S.say("  Not found on this PC.")
    intro = "Mantissa looked in Mantissa's models, Hugging Face, Downloads, Desktop and Documents."
    whole, there = "Search the whole PC", None
    while True:
        where = S.UI.locate(f"The model is not {'in the usual places' if whole else 'on this PC'}", [intro],
                            "Download it (29 GB)", whole, there)
        if where is True:
            if demo_search([("C:", "C:\\", "wait"), ("D:", "D:\\", "wait")], True, nap):
                intro = "You stopped the search. Search again, choose the folder, or download it."
            else:
                whole, intro = "", "Mantissa searched every drive. Choose the folder it is in, or download it."
            continue
        if not where:
            break
        if isinstance(where, dict):
            S.ok(f"the model: {where['model']}, used where it is")
            break
        S.say(f"  Looking for the model in {where} ...")
        nap(1.0)
        if "qwen" in where.lower():
            S.ok(f"the model: found in {where} - linked, not downloaded")
            break
        intro = f"It is not in {where}. Use a model that is there, choose another folder, or download it."
        there = demo_there(where)
    S.say("  Downloading the model ...")
    for i in range(0, 101, 2):
        left = max(1, (100 - i) // 20)
        S.progress(f"{i * 0.271:.1f} / 27.1 GB · 197 MB/s · {left} min left", i / 100)
        nap(.08)
    S.progress(None)
    S.ok("model-00001-of-00002.gguf downloaded")
    S.ok("model-00002-of-00002.gguf downloaded")
    S.step(6, "the pack (the engine's index of the model file) and the MTP drafter")
    S.say("  Building the pack (the engine's index of the model files) ...")
    for i in range(1, 41):
        S.progress(f"layer {i} of 40", i / 40)
        nap(.05)
    S.progress(None)
    S.ok("pack built")
    S.step(7, "images")
    S.warn("the vision files are not published for this quant yet: text only for now")
    S.step(8, "the configuration")
    S.ok("Ready")
    if measure:
        S.step(9, "measuring the drafter")
        S.say("  Measuring the speed on this PC (a few minutes) ...")
        for i in range(1, 6):
            S.progress(f"round {i} of 5", i / 5)
            nap(.6)
        S.progress(None)
        S.ok("Drafter: DFlash 2, 1.6x as fast as the MTP drafter on this PC")
    if os.environ.get("MANTISSA_DEMO_FAIL"):
        S.fail("not enough free space in D:\\Mantissa-data\\models: about 30 GB are needed",
               "free some space, or put the model on another drive")
    return Path("mantissa-qwen4-35b.json")


def demo_search(places: list, whole: bool, nap) -> bool:
    """(--demo) a search for the model on the page, place by place: [(name, path, its state at first)]; True when the
    page stopped it."""
    import setup as S
    stop = S.UI.search_stop
    stop.clear()
    rows = [{"label": n, "path": p, "state": st, "folders": 0} for n, p, st in places]
    spec = {"whole": whole, "t0": time.time(), "places": rows, "folders": 0, "where": "", "frac": None, "stopping": False}
    sub = ["models--unsloth--Qwen4-35B-A3B-GGUF", "old", "Projects\\site\\assets", "Games\\saves", "photos\\2024"]
    try:
        for i, row in enumerate(rows):
            if row["state"] != "wait":
                continue
            if stop.is_set():
                row["state"] = "skip"
                continue
            row["state"] = "run"
            for k in range(1, (60 if whole else 14) + 1):
                if stop.is_set():
                    break
                row["folders"] = k * (2400 if whole else 37)
                spec["where"] = f"{row['path'].rstrip(chr(92))}\\{sub[k % len(sub)]}"
                spec["frac"] = (i + k / 60) / len(rows) if whole else None
                spec["stopping"] = stop.is_set()
                S.UI.searching(spec)
                nap(.12)
            row["state"] = "stopped" if stop.is_set() else "none"
            spec["folders"] += row["folders"]
            S.UI.searching(spec)
    finally:
        S.UI.searching(None)
    return stop.is_set()


def main(argv: list) -> int:
    if "--demo" not in argv:
        print(__doc__)
        return 2
    import webbrowser
    global CAN_PICK, DEMO_PICK
    CAN_PICK, DEMO_PICK = True, os.environ.get("MANTISSA_DEMO_PICK", "")
    port = 8093
    if "--port" in argv[:-1]:
        port = int(argv[argv.index("--port") + 1])
    done = run(lambda: demo_body(float(os.environ.get("MANTISSA_DEMO_PACE", "1"))), "2.0.0", None,
               "START-MANTISSA.bat", port=port,
               on_ready=(lambda u: print("demo page:", u, flush=True)) if "--no-browser" in argv else webbrowser.open)
    print("demo setup ended:", done, flush=True)
    if done is not None and "--no-browser" not in argv:
        time.sleep(30)                                  # (the page's last card: Mantissa starts)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
