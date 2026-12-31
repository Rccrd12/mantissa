"""serve/worknote.py - the work note of a long job with tools: its goal, what not to do, what is done, what was tried and
didn't work, the next step.

When a chat fills the context it goes on from a summary (serve/web/chats.js compactChat), and what the summary leaves out
the model never reads again.  The note comes back whole, word for word, after every summary.

- **Who writes it.**  The model, with `work_note`: each call only adds, one short line for each part, so a call that
  forgets something loses nothing.  Before a summary Mantissa asks for what is missing (`ask`, the page's
  `strata_note_ask`), and in a long job left without it a line under a tool's result reminds of it (`Track.after_round`).
- **Done is proved.**  `done` counts once a command ended well after the last change, and keeps which one; before that
  the line is kept as not checked yet, and moves by itself when a command ends well.  What ran in the answers before
  comes with the request (`strata_note`: worknote-core.js `soFar`), so a part noted later, or when asked, is done too.
- **Who keeps it.**  The page (serve/web/worknote-core.js), which shows it beside the chat, where the user corrects it.
  The server only reads what a call adds: a correction made while the model works is never written over.
- **Nothing is read again.**  The note enters the conversation where the prompt changes anyway, after a summary, or at
  its end, under a question (worknote-core.js `unseen`): never in the middle of what the engine has read.
"""
from __future__ import annotations

import json
import re

TOOL = "work_note"
LINES = ("avoid", "done", "failed")          # parts that grow by a line; goal and next are replaced
PARTS = ("goal", "avoid", "done", "failed", "next")
MAX_LINE = 400                               # the longest line kept
MAX_ADD = 8                                  # lines one call adds to a part
QUIET_ROUNDS = 8                             # rounds of other tools without a word in the note before a reminder
MAX_REMINDERS = 2                            # reminders in a row the model leaves unanswered
NEARLY_FULL = 0.7                            # the context this full in the middle of an answer: asked at once

# commands that only look around or move files: one that ends well proves nothing about the work
_LOOKS = {"ls", "dir", "cat", "type", "echo", "cd", "chdir", "pwd", "mkdir", "md", "cp", "copy", "xcopy", "robocopy", "mv",
          "move", "ren", "rename", "rm", "del", "erase", "rmdir", "rd", "touch", "head", "tail", "more", "less", "find",
          "findstr", "grep", "rg", "tree", "where", "which", "set", "ver", "whoami", "date", "time", "sleep", "timeout",
          "get-content", "get-childitem", "get-location", "set-location", "write-host", "write-output"}


def tool() -> dict:
    """work_note in the chat template's form."""
    def line(what):
        return {"type": "string", "description": what}
    return {
        "name": TOOL,
        "description": "Adds to the note of a long job. When this conversation gets long its start is replaced by a "
                       "summary, but the note comes back to you word for word, and the user reads it beside the chat. "
                       "Only for a job that takes many tool calls, never in an ordinary chat. Give only what is new, "
                       "one short line each: nothing already there is lost. Call it as soon as a way fails, the user "
                       "rules something out, or a part is finished and checked, together with your next tool calls.",
        "parameters": {
            "type": "object",
            "properties": {
                "goal": line("What the user wants in the end. Once, or when it changes."),
                "avoid": line("Something not to do or a rule to keep, as the user said it."),
                "done": line("A part that is finished, after you ran something that shows it works."),
                "failed": line("A way you tried that didn't work, and why."),
                "next": line("The next step."),
            },
        },
    }


def _lines(value) -> list[str]:
    """A part's lines as a model gives them: a text, a list, a list written as text; bullets and numbers taken off."""
    if isinstance(value, str) and value.lstrip().startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, list):
        value = [value]
    out = []
    for v in value:
        if not isinstance(v, (str, int, float)) or isinstance(v, bool):
            continue
        for ln in str(v).splitlines():
            ln = re.sub(r"^\s*(?:[-*•]\s+(?:\[[ xX]\]\s+)?|\d{1,2}[.)]\s+)", "", ln)
            ln = re.sub(r"\s+", " ", ln).strip()
            if ln and ln.lower() not in ("none", "null", "n/a", "-", "nessuno", "nessuna", "niente"):
                out.append(ln if len(ln) <= MAX_LINE else ln[:MAX_LINE - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…")
    return out


def from_input(args) -> dict | None:
    """What a work_note call adds: {goal, avoid: [..], done: [..], failed: [..], next}, only the parts it gave; None
    when it gave none."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    out = {}
    for part in PARTS:
        got = _lines(args.get(part))
        if part in LINES:
            if got:
                out[part] = got[:MAX_ADD]
        elif got:
            out[part] = " ".join(got)[:MAX_LINE * 2]
    return out or None


def proves(command: str) -> bool:
    """Whether a command that ended well can show that something works: not one that only looks around or moves files."""
    for part in re.split(r"&&|\|\||[;|\n&]", command or ""):
        words = part.strip().strip("()\"' ").split()
        if not words:
            continue
        name = re.split(r"[\\/]", words[0].strip("\"'"))[-1].lower()
        if re.sub(r"\.(exe|cmd|bat|ps1)$", "", name) not in _LOOKS:
            return True
    return False


class Track:
    """One answer's side of the note: what proves a part done, and when to remind the model of it.  `so_far`: where the
    answers before left it, {worked, changed, by}, from the page."""

    def __init__(self, commands: bool = False, so_far=None):
        so_far = so_far if isinstance(so_far, dict) else {}
        by = so_far.get("by")
        self.commands = commands             # run_command is offered: a change can be checked
        self.changed = so_far.get("changed") is True   # something changed since `by`
        # the last command that ended well, nothing changed since
        self.by = by[:MAX_LINE] if isinstance(by, str) and by and not self.changed else None
        self.worked = so_far.get("worked") is True or self.by is not None   # a tool did something in this chat
        self.quiet = self.reminders = 0
        self.full_told = False

    def ran(self, name: str, arguments, result: dict, changes, run: str) -> dict | None:
        """Another tool ran: {"proved": the command} when it shows the work so far holds, else None."""
        if name == run:
            command = arguments.get("command") if isinstance(arguments, dict) else None
            if not result.get("ok"):
                self.by, self.changed = None, True
                return None
            self.worked = True
            if isinstance(command, str) and proves(command):
                self.by, self.changed = re.sub(r"\s+", " ", command).strip()[:MAX_LINE], False
                return {"proved": self.by}
        elif result.get("ok"):
            self.worked = True
            if name in changes:
                self.by, self.changed = None, True
        return None

    def write(self, arguments) -> tuple[bool, str, dict | None]:
        """A work_note call: (whether it was good, the text the model reads, what it adds for the page)."""
        add = from_input(arguments)
        if add is None:
            return False, "error: give at least one of goal, avoid, done, failed or next, as one short line.", None
        self.quiet = self.reminders = 0
        if "done" in add:
            if not self.worked or (self.changed and self.commands):
                add["check"] = add.pop("done")
                return True, ("Noted, but \"done\" is kept as not checked yet: " +
                              ("nothing ran well after your last change. " if self.changed else "no tool ran yet. ") +
                              "Run something that shows it works."), add
            if self.by:
                add["by"] = self.by
        return True, "Noted.", add

    def after_round(self, names, full: float = 0.0) -> str | None:
        """After a round of tools (`names`), the context this `full`: a line for the model, or None."""
        if TOOL in names:
            self.quiet = 0
            return None
        self.quiet += 1
        if full >= NEARLY_FULL and not self.full_told:
            self.full_told, self.quiet = True, 0
            return ("(Mantissa: the conversation is nearly full and its start will soon be replaced by a summary. Call "
                    "work_note now, together with your next tool calls: the goal, what the user ruled out, what is done, "
                    "what failed and why, the next step. Only what the note doesn't have yet.)")
        if self.quiet >= QUIET_ROUNDS and self.reminders < MAX_REMINDERS:
            self.quiet = 0
            self.reminders += 1
            return ("(Mantissa: this is a long job. If something failed, was ruled out or was finished since your last "
                    "work_note, add it now with work_note, one short line each, together with your next tool calls; if "
                    "not, carry on.)")
        return None


def ask() -> str:
    """What Mantissa asks before the chat is summed up."""
    return ("(Mantissa: this conversation is about to be replaced by a summary, so you will no longer read it. Call "
            "work_note once, now, with what the job needs and the note doesn't have yet: goal, what the user wants in the "
            "end; avoid, every rule the user gave, what to use only and what never to do; done, what is finished and "
            "checked; failed, what you tried that didn't work and why; next, the next step. Several lines in a part are "
            "fine, one for each thing and each under 200 characters, with the exact names of files and commands. Call only "
            "work_note, and don't write an answer.)")


def ask_messages(messages: list) -> list:
    return list(messages) + [{"role": "user", "content": ask()}]
