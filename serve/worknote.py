"""serve/worknote.py - the work note of a long job with tools: its goal, what not to do, what is done, what was tried and
didn't work, the next step.

When a chat fills the context it goes on from a summary (serve/web/chats.js compactChat), and what the summary leaves out
the model never reads again.  The note comes back whole, word for word, after every summary.

- **Who writes it.**  The model, with `work_note`: each call only adds, one short line for each part, so a call that
  forgets something loses nothing.  Left to itself it hardly ever does, so in a long job Mantissa asks for it:
  - while it works, when something it tried fails again or a part it changed works (`Track.after_round`): a line under
    that result says what to write, and the model's next words are the call (server.py `_call_now`);
  - after each answer of a job, while the user reads, and before a summary: what is still missing (`ask`, the page's
    `strata_note_ask`), with the note as it is, so that it isn't written again in other words.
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
JOB_CALLS = 6                                # calls of the tools that make a long job (worknote-core.js JOB_CALLS)
FAILS = 2                                    # commands that failed since the last word in the note: a way that didn't work
GAP = 3                                      # rounds between a word in the note and the next time it is asked for
QUIET_ROUNDS = 8                             # rounds of other tools without a word in the note: asked for all the same
MAX_REMINDERS = 2                            # times in a row the model leaves it unanswered: no more in this answer
NEARLY_FULL = 0.7                            # the context this full in the middle of an answer: asked at once
MAX_CALL = 1024                              # the tokens an asked call may take
MAX_NOTE = 12000                             # the characters of the note put in what is asked after an answer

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
                "goal": line("What the user wants from the whole job, once. Not what one question asks: that goes in next or done."),
                "avoid": line("Something not to do or a rule to keep, as the user said it."),
                "done": line("A part that is finished, after you ran something that shows it works."),
                "failed": line("A way you tried that didn't work, and why."),
                "next": line("The next step, or what the user says will come next. \"none\" when nothing is left."),
            },
        },
    }


# what a model writes in a part it has nothing for
_NONE = ("none", "null", "n/a", "-", "nessuno", "nessuna", "niente")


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
            if ln and ln.lower().rstrip(".") not in _NONE:
                out.append(ln if len(ln) <= MAX_LINE else ln[:MAX_LINE - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…")
    return out


def from_input(args, asked: bool = False) -> dict | None:
    """What a work_note call adds: {goal, avoid: [..], done: [..], failed: [..], next}, only the parts it gave; None
    when it gave none.  `asked`: Mantissa asked for it, and a next step of "none" takes the note's away (next: "");
    else a model that fills every part writes it for "nothing to say"."""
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
        elif asked and part == "next" and str(args.get(part) or "").strip().lower().rstrip(".") in _NONE:
            out[part] = ""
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


# what Mantissa says under a tool's result when it asks for the note: why now, and what to write
_WHY = {"works": "that works.", "failed": "that didn't work again.", "quiet": "this is a long job.",
        "full": "the conversation is nearly full and its start will soon be replaced by a summary."}
_WHAT = {"works": "done, the part that works now; failed, any way you tried before it that didn't work, and why; next, the "
                  "next step",
         "failed": "failed, each way you tried that didn't work, and why; next, what you try now",
         "quiet": "done, what is finished; failed, any way that didn't work, and why; next, the next step"}
_WHAT["full"] = _WHAT["quiet"]
_GOAL = "goal, what the user wants from the whole job, not only from the last question"
_RULES = "avoid, every rule the user gave, what to use only and what never to do"


def ask_now(why: str, goal: bool) -> str:
    """The line under a tool's result.  `goal`: the note has the job's goal already."""
    first = "avoid, any new rule the user gave" if goal else f"{_GOAL}; {_RULES}"
    return (f"(Mantissa: {_WHY[why]} Before you go on, call work_note, and only it, with what your work note doesn't have "
            f"yet: {first}; {_WHAT[why]}. One short line for each thing, with the exact names of files and commands. If "
            "nothing is new, give only next. Then go on with the job.)")


class Track:
    """One answer's side of the note: what proves a part done, and when to ask the model for a line.  `so_far`: where the
    answers before left it, {worked, changed, by, calls, noted, goal}, from the page."""

    def __init__(self, commands: bool = False, so_far=None):
        so_far = so_far if isinstance(so_far, dict) else {}
        by, calls = so_far.get("by"), so_far.get("calls")
        self.commands = commands             # run_command is offered: a change can be checked
        self.changed = so_far.get("changed") is True   # something changed since `by`
        # the last command that ended well, nothing changed since
        self.by = by[:MAX_LINE] if isinstance(by, str) and by and not self.changed else None
        self.worked = so_far.get("worked") is True or self.by is not None   # a tool did something in this chat
        self.calls = calls if isinstance(calls, int) and not isinstance(calls, bool) else 0
        self.noted = so_far.get("noted") is True       # the note is begun
        self.goal = so_far.get("goal") is True         # ... and says what the job is for
        self.fresh = self.changed            # something changed since the last word in the note
        self.fails = 0                       # commands that failed since then
        self.event = None                    # what this round showed: "works", "failed"
        self.since, self.quiet = GAP, 0      # rounds since the last word in the note, or since it was asked for
        self.asked = False                   # asked under the last result: the next call should be work_note
        self.whole = False                   # ... after an answer, with the note as it is (`ask`)
        self.ignored = 0                     # times in a row it was asked and the model did something else
        self.full_told = False

    def ran(self, name: str, arguments, result: dict, changes, run: str) -> dict | None:
        """Another tool ran: {"proved": the command} when it shows the work so far holds, else None."""
        self.calls += 1
        if name == run:
            command = arguments.get("command") if isinstance(arguments, dict) else None
            proof = isinstance(command, str) and proves(command)
            if not result.get("ok"):
                self.by, self.changed, self.fresh = None, True, True
                if proof:
                    self.fails += 1
                    self.event = "failed" if self.fails >= FAILS else None
                return None
            self.worked = True
            if proof:
                self.event = "works" if self.fresh else None
                self.by, self.changed = re.sub(r"\s+", " ", command).strip()[:MAX_LINE], False
                return {"proved": self.by}
        elif result.get("ok"):
            self.worked = True
            if name in changes:
                self.by, self.changed, self.fresh = None, True, True
        return None

    def write(self, arguments) -> tuple[bool, str, dict | None]:
        """A work_note call: (whether it was good, the text the model reads, what it adds for the page)."""
        add = from_input(arguments, self.asked)
        kept = ""
        if self.asked and self.goal and not self.whole and add and add.pop("goal", None):
            kept = " The goal stays as it was."   # (asked for a line in the middle, a model writes the last question's)
        if not add:
            if self.asked:                   # (asked, and nothing to add)
                return True, "Nothing added." + kept, None
            return False, "error: give at least one of goal, avoid, done, failed or next, as one short line.", None
        self.noted, self.goal = True, self.goal or "goal" in add
        if "done" in add:
            if not self.worked or (self.changed and self.commands):
                add["check"] = add.pop("done")
                return True, ("Noted, but \"done\" is kept as not checked yet: " +
                              ("nothing ran well after your last change. " if self.changed else "no tool ran yet. ") +
                              "Run something that shows it works." + kept), add
            if self.by:
                add["by"] = self.by
        return True, "Noted." + kept, add

    def after_round(self, names, full: float = 0.0) -> str | None:
        """After a round of tools (`names`), the context this `full`: a line for the model that asks for the note
        (`asked` says so), or None."""
        event, self.event = self.event, None
        was, self.asked = self.asked, False
        if TOOL in names:
            self.since = self.quiet = self.fails = self.ignored = 0
            self.fresh = False
            return None
        self.ignored += was
        self.since += 1
        self.quiet += 1
        why = None
        if full >= NEARLY_FULL and not self.full_told:
            self.full_told, why = True, "full"
        elif self.ignored >= MAX_REMINDERS or not (self.noted or self.calls >= JOB_CALLS):
            pass
        elif event and self.since >= GAP and not (event == "works" and self.changed):
            why = event
        elif self.quiet >= QUIET_ROUNDS:
            why = "quiet"
        if why is None:
            return None
        self.since = self.quiet = 0
        self.asked = True
        return ask_now(why, self.goal)


def ask(note: str = "") -> str:
    """What Mantissa asks after an answer, and before the chat is summed up: a message the chat doesn't keep.  `note`: the
    note as it is, in the page's words (worknote-core.js noteText)."""
    start = "(Mantissa: this conversation will be replaced by a summary, and then you will no longer read it. "
    how = ("Several lines in a part are fine, one for each thing and each under 200 characters, with the exact names of files "
           "and commands. Call only work_note, and don't write an answer.)")
    what = "done, what is finished and checked; failed, what you tried that didn't work and why; next, the next step"
    if not note:
        return (f"{start}Call work_note once, now, with what the job needs: {_GOAL}; {_RULES}; {what}, or what the user said "
                f"will come next. {how}")
    return (f"{start}You will read only your work note, which now says, word for word:\n\n{note[:MAX_NOTE]}\n\nCall work_note "
            "once, now, with only what is missing there (what it says already stays: don't write it again, in other words "
            f"either): {'' if note.startswith('Goal:') else _GOAL + '; '}avoid, a rule of the user that isn't there; {what} if it "
            "isn't the one there, or what the user said will come next, or \"none\" when nothing is left. "
            + ("Give goal only if the user left this job for another. " if note.startswith("Goal:") else "") +
            "If nothing is missing, or the last question was about something else, give no part at all. " + how)


def ask_messages(messages: list, note=None) -> list:
    """`note`: what the request says of the note (`strata_note`), its text with it."""
    text = note.get("text") if isinstance(note, dict) else None
    return list(messages) + [{"role": "user", "content": ask(text if isinstance(text, str) else "")}]
