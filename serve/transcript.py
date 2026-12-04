"""Every answer's text as it is written: the thinking and the answer, live, in a file of its own.

server.log has a line a request (`done: N tokens ... (stop, ...)`), not what the model wrote: an answer that thinks for
ten minutes - a loop, or just a long road - can't be read until it ends, and its thinking never.  transcript.log is
that text, token by token as the engine makes it (flushed every token, so `Get-Content -Wait` / `tail -f` follow it):

    ===== #12 start 20:06:15 · anthropic · prompt 18234 tokens · thinking on · max 32000 =====
    (the prompt ends: ...the last 300 characters of the prompt...)
    --- #12 thinking ---
    The user wants ...
    --- #12 answer ---
    Here is ...<tool_call>...
    --- #12 server: the loop guard blocked `read_file` (2. time): a note, the thinking steered on ---
    ===== #12 end 20:11:37 · stop · 12073 tokens (9802 thinking) · 322 s =====

The text is the raw text of the tokens (a tool call's markup too, as the model writes it), split by where the output
parser is: "thinking" while it reads reasoning, "answer" after (Inkling 2: by the segment the model writes - its
thinking, its text, a tool call).  Two requests at once (fair slices) interleave: each
switch writes the section's header again with its request's number.

Where: MANTISSA_TRANSCRIPT (or "transcript" in the config) = a path, or 0/off; by default transcript.log beside the
config's "log" (Lumo: %LOCALAPPDATA%\\com.rccrd12.lumo\\maya\\transcript.log).  At the server's start the run before's
is kept as transcript.previous.log, and a file that grows past MANTISSA_TRANSCRIPT_MAX_MB (64) moves there too."""
from __future__ import annotations

import itertools
import os
import threading
import time

OFF = ("", "0", "off", "no", "false", "none")
DEFAULT_MAX_MB = 64
PROMPT_TAIL = 300                       # characters of the prompt's end in the start header


def _off(v) -> bool:
    return str(v).strip().lower() in OFF


def path_from(cfg: dict | None, env=None) -> str | None:
    """MANTISSA_TRANSCRIPT, else the config's "transcript", else transcript.log beside the config's "log" (else
    MANTISSA_SERVER_LOG's); None: off."""
    env = os.environ if env is None else env
    cfg = cfg or {}
    for v in (env.get("MANTISSA_TRANSCRIPT"), cfg.get("transcript")):
        if v is not None:
            return None if _off(v) else os.path.abspath(str(v))
    for v in (cfg.get("log"), env.get("MANTISSA_SERVER_LOG")):
        if v is not None and not _off(v):
            return os.path.join(os.path.dirname(os.path.abspath(str(v))), "transcript.log")
    return None


def max_bytes_from(env=None) -> int:
    env = os.environ if env is None else env
    try:
        mb = float(env.get("MANTISSA_TRANSCRIPT_MAX_MB") or DEFAULT_MAX_MB)
    except ValueError:
        mb = DEFAULT_MAX_MB
    return max(1, int(mb * 2**20))


def previous_path(path: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}.previous{ext or '.log'}"


class Transcript:
    """The file, shared by every request (a lock); Turn is one request's writer."""

    def __init__(self, path: str, max_bytes: int | None = None, keep_last: bool = True):
        self.path = path
        self.max_bytes = max_bytes or max_bytes_from()
        self.lock = threading.Lock()
        self.ids = itertools.count(1)
        self.where = None               # (request number, section) the file's last text belongs to
        self.at_line_start = True
        self.broken = False
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if keep_last and os.path.isfile(path) and os.path.getsize(path) > 0:
            self._rotate()
        self.handle = open(path, "a", encoding="utf-8", errors="replace", newline="\n")
        self.size = self.handle.tell()

    def _rotate(self):
        """The file so far becomes transcript.previous.log (a reader holding it on Windows can refuse the rename: then
        it is emptied in place)."""
        prev = previous_path(self.path)
        try:
            if os.path.exists(prev):
                os.remove(prev)
            os.replace(self.path, prev)
        except OSError:
            try:
                open(self.path, "w", encoding="utf-8").close()
            except OSError:
                pass

    def turn(self, **header) -> "Turn":
        return Turn(self, next(self.ids), header)

    def write(self, rid: int, section: str | None, text: str):
        """text under `section` of request `rid` (a header first when the file was elsewhere); section None: a line of
        its own (a header itself)."""
        if self.broken or not text:
            return
        with self.lock:
            try:
                out = []
                if section is None:
                    if not self.at_line_start:
                        out.append("\n")
                    out.append(text if text.endswith("\n") else text + "\n")
                    self.where = (rid, None)
                else:
                    if self.where != (rid, section):
                        if not self.at_line_start:
                            out.append("\n")
                        out.append(f"--- #{rid} {section} ---\n")
                        self.where = (rid, section)
                    out.append(text)
                s = "".join(out)
                self.handle.write(s)
                self.handle.flush()
                self.at_line_start = s.endswith("\n")
                self.size += len(s.encode("utf-8", "replace"))
                if self.size >= self.max_bytes and section is None and text.startswith("====="):
                    self._roll()
            except (OSError, ValueError) as e:
                self.broken = True
                print(f"[mantissa] the transcript ({self.path}) stopped: {e}", flush=True)

    def _roll(self):
        """Past its size: the file moves to .previous (at a request's start or end line, never mid-text)."""
        self.handle.close()
        self._rotate()
        self.handle = open(self.path, "a", encoding="utf-8", errors="replace", newline="\n")
        self.size = self.handle.tell()
        self.where, self.at_line_start = None, True

    def close(self):
        with self.lock:
            try:
                self.handle.close()
            except OSError:
                pass


class Turn:
    """One request's text: start(), text() a token's text at a time, note() the server's own steps, end()."""

    def __init__(self, tr: Transcript, rid: int, header: dict):
        self.tr, self.rid, self.header = tr, rid, header
        self.t0 = time.time()
        self.ended = False
        self.section = None

    def start(self, prompt_tail: str = ""):
        h = self.header
        bits = [f"#{self.rid} start {time.strftime('%Y-%m-%d %H:%M:%S')}"]
        if h.get("api"):
            bits.append(str(h["api"]))
        if h.get("prompt_tokens") is not None:
            bits.append(f"prompt {h['prompt_tokens']} tokens")
        if h.get("thinking") is not None:
            bits.append(f"thinking {'on' if h['thinking'] else 'off'}")
        if h.get("max_new"):
            bits.append(f"max {h['max_new']}")
        if h.get("tools"):
            bits.append(f"{h['tools']} tools")
        line = f"===== {' · '.join(bits)} ====="
        if prompt_tail:
            tail = prompt_tail[-PROMPT_TAIL:].replace("\r", "")
            line += f"\n(the prompt ends: {'...' if len(prompt_tail) > PROMPT_TAIL else ''}{tail!r})"
        self.tr.write(self.rid, None, line)

    def text(self, section: str | None, s: str):
        """A token's text under `section` ("thinking", "answer", "tool call"; None: where the text before went)."""
        if s:
            section = section or self.section or "answer"
            self.section = section
            self.tr.write(self.rid, section, s)

    def note(self, s: str):
        self.tr.write(self.rid, None, f"--- #{self.rid} server: {s} ---")

    def end(self, finish: str, tokens: int | None = None, reasoning: int | None = None, error: str | None = None):
        if self.ended:
            return
        self.ended = True
        bits = [f"#{self.rid} end {time.strftime('%H:%M:%S')}", finish]
        if tokens is not None:
            bits.append(f"{tokens} tokens" + (f" ({reasoning} thinking)" if reasoning else ""))
        bits.append(f"{time.time() - self.t0:.0f} s")
        if error:
            bits.append(error)
        self.tr.write(self.rid, None, f"===== {' · '.join(bits)} =====")
