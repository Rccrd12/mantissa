"""serve/agent.py - what makes a small local model work well on the chat's files: the chat's permissions (Chat, Ask,
Run), the plan it writes and keeps up to date (`update_plan`), and the guards that catch what small models get wrong.

The server's tool loop (server.py run_with_mcp) asks an `Agent` after each round of tools and after each answer:

- **Permissions.**  `chat` reads and plans only: no tool that changes a copy, no command, and of the MCP tools only those
  that say they only read (`readOnlyHint`).  `ask` (the default) does everything on the copies without asking and asks
  only when something leaves them: a command that wants the internet, an MCP tool that acts.  `run` never asks, except
  after text that gives the model orders (serve/injection.py).  Writing
  a copy over its original is always the user's click, in every mode (workspace.py put_back).
- **The plan.**  The model shows its plan with `update_plan` (every step and where it stands) and the page draws it at
  the top of the answer.  A list of steps written before the first tools becomes the plan; a job that changes things for
  two rounds with no plan is asked for one; a plan left as it was for two rounds of other tools gets a reminder; an
  answer given with steps still open is sent back once to put each step where it really stands.
- **Guards.**  A tool call written as text, a change said but not made, an answer that only says what it will do next,
  and nothing written after the tools: the model is told once and goes on, and the page shows a line that says so.
  The same call with the same result three times in a turn shows the user a card (a hint, Chat, or stop).
- **The work note** of a long job, which comes back whole after a summary: serve/worknote.py.

The notes the model reads are marked as Mantissa's.  The words lists and rules come from a desktop app's local-model chat
that has used them on small models for months.
"""
from __future__ import annotations

import json
import re

from serve import worknote

MODES = ("chat", "ask", "run")
DEFAULT_MODE = "ask"

PLAN = "update_plan"
MAX_STEPS = 30                     # steps kept of one plan (the tool's own maxItems)
QUIET_ROUNDS = 2                   # rounds of other tools, the plan left as it was, before a reminder
ASK_ROUNDS = 2                     # rounds of tools that changed something, with no plan, before one is asked for
NOTE_TEXT = 80                     # the longest step text in the notes to the model
REPEATS = 3                        # the same call with the same result this many times in a turn: the user is told
GIVE_UP = 6                        # ... and this many: the turn's tools stop (the model answers with what it has)


def mode_of(value) -> str:
    return value if value in MODES else DEFAULT_MODE


def plan_tool() -> dict:
    """update_plan in the chat template's form."""
    return {
        "name": PLAN,
        "description": "Shows the user your plan at the top of your answer, live. Before a job of more than one step, "
                       "call it first, before any other tool, with every step (the first one in_progress, the others "
                       "pending); then call it again with the whole list each time a step is done (completed) and the "
                       "next one starts (in_progress), also while you are still thinking. Never call it only at the "
                       "end with everything completed: the user follows the plan as you work. Keep steps short. In Chat permissions you can't change files: make the plan, then tell the user they "
                       "can start it.",
        "parameters": {
            "type": "object",
            "properties": {
                "explanation": {"type": "string", "description": "Optional: a short note on the plan or what changed."},
                "plan": {"type": "array", "minItems": 1, "maxItems": MAX_STEPS, "items": {
                    "type": "object",
                    "properties": {"step": {"type": "string", "minLength": 1},
                                   "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}},
                    "required": ["step", "status"]}},
            },
            "required": ["plan"],
        },
    }


MODE_NOTES = {
    "chat": "Permissions in this chat: Chat. You can read and search the user's files and copies, and make a plan with "
            "update_plan, but you can't change a copy or run a command. For a job that changes files, read what you "
            "need, make the plan, and tell the user they can start it with Ask or Run.",
    "ask": "",
    "run": "",
}


# ------------------------------------------------------------------------------------------------ the plan
def _status(raw) -> str:
    s = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    if s in ("completed", "complete", "done", "finished", "cancelled", "canceled", "skipped"):
        return "completed"
    if s in ("in_progress", "inprogress", "active", "running", "doing", "current"):
        return "in_progress"
    return "pending"


def plan_from_input(args) -> list[dict] | None:
    """The steps an update_plan call gave (`plan`, or `steps`), as [{step, status}]; None when there are none."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    items = args.get("plan") if args.get("plan") is not None else args.get("steps")
    if isinstance(items, str):                       # a model that wrote the list as a JSON text
        try:
            items = json.loads(items)
        except ValueError:
            items = [x for x in (re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", ln) for ln in items.splitlines()) if x.strip()]
    if not isinstance(items, list):
        return None
    steps = []
    for item in items:
        if isinstance(item, str):
            text, status = item.strip(), "pending"
        elif isinstance(item, dict):
            text = next((str(item[k]).strip() for k in ("step", "text", "content", "title")
                         if isinstance(item.get(k), str) and item[k].strip()), "")
            status = _status(item.get("status"))
        else:
            continue
        if text:
            steps.append({"step": text, "status": status})
        if len(steps) >= MAX_STEPS:
            break
    return steps or None


def _clean(text: str) -> str:
    t = re.sub(r"[*_`]+", "", text).strip()
    return t[:160].rstrip()


def plan_from_list(text: str) -> list[dict] | None:
    """A list of steps written in an answer: numbered from 1 (`1.`, `1)`) or ticked (`- [ ]`, `- [x]`), two or more.
    The first one not ticked is in progress.  Only the first list."""
    steps, in_code = [], False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(rf"^{len(steps) + 1}[.)]\s+(.*)$", line)
        t = re.match(r"^[-*•]\s*\[( |x|X)\]\s+(.*)$", line)
        if m:
            item = (m.group(1), False)
        elif t:
            item = (t.group(2), t.group(1) in "xX")
        else:
            item = None
        if item:
            text_ = _clean(item[0])
            if not text_:
                return None
            steps.append({"step": text_, "status": "completed" if item[1] else "pending"})
        elif steps and line and not line.startswith(("-", "*", "•")):
            break
    if len(steps) < 2 or len(steps) > MAX_STEPS:
        return None
    for s in steps:
        if s["status"] == "pending":
            s["status"] = "in_progress"
            break
    return steps


def _open(plan) -> bool:
    return any(s["status"] != "completed" for s in plan or [])


def _under_way(plan) -> bool:
    return _open(plan) and any(s["status"] != "pending" for s in plan)


def _short(text: str) -> str:
    return text if len(text) <= NOTE_TEXT else text[:NOTE_TEXT - 1] + "…"


def _current(plan):
    for i, s in enumerate(plan):
        if s["status"] == "in_progress":
            return i + 1, s["step"]
    for i, s in enumerate(plan):
        if s["status"] != "completed":
            return i + 1, s["step"]
    return None


def summary(plan) -> str:
    parts = []
    for label, status in (("done", "completed"), ("in progress", "in_progress"), ("pending", "pending")):
        steps = ", ".join(f'"{_short(s["step"])}"' for s in plan if s["status"] == status)
        if steps:
            parts.append(f"{label}: {steps}")
    return "; ".join(parts)


def reminder_note(plan, rounds: int) -> str:
    cur = _current(plan)
    now = f'step {cur[0]} "{_short(cur[1])}" in progress' if cur else "steps still open"
    return (f"(Mantissa: your plan at the top of your answer shows {now}, and you haven't updated it for {rounds} rounds "
            "of tools. If that step is done, call update_plan with the whole list, it completed and the next one "
            "in_progress, together with your next tool calls rather than in a round of its own; if not, carry on.)")


def end_note(plan) -> str:
    cur = _current(plan)
    now = f' (step {cur[0]} "{_short(cur[1])}" in progress)' if cur else ""
    left = sum(1 for s in plan if s["status"] != "completed")
    return (f"(Mantissa: you answered, but your plan at the top of your answer still shows {left} of {len(plan)} steps "
            f"not completed{now}, and you didn't update it after your last tools. Call update_plan now with the whole "
            "list and where each step really stands: completed only what you actually did. Your answer has already "
            "been shown to the user: after update_plan, reply only OK.)")


def list_note(plan) -> str:
    cur = _current(plan)
    first = f', step {cur[0]} "{_short(cur[1])}" in progress' if cur else ""
    return (f"(Mantissa: the list of steps in your answer is now shown to the user as your plan{first}. Keep it up to "
            "date: as each step finishes, call update_plan with the whole list, that step completed and the next one "
            "in_progress.)")


def ask_note() -> str:
    return ("(Mantissa: this job is taking several steps and the user can't see where you are. Call update_plan now "
            "with every step of it: those already done completed, the current one in_progress, the rest pending. Then "
            "go on, and call update_plan again as each step finishes.)")


def stuck_note() -> str:
    return ("(Mantissa: you made this same call three times and got the same result. Don't make it again: try "
            "another way, or tell the user what is in the way.)")


def turn_note(plan) -> str:
    return (f"(Mantissa's note, not shown to the user: your plan in this chat - {summary(plan)}. If you go on with it, "
            "keep it up to date with update_plan as each step finishes; if the user asks for something else, make a "
            "new plan with update_plan or leave this one.)")


# ------------------------------------------------------------------------------------------------ guards
NEGATIONS = {"non", "nessun", "nessuno", "nessuna", "niente", "nulla", "senza", "né", "mai", "nemmeno", "neanche",
             "neppure", "not", "no", "never", "nothing", "none", "nor", "neither", "without", "pas", "rien", "jamais",
             "sans", "ni", "sin", "nunca", "nada", "ningún", "ninguno", "ninguna"}
BUT = {"ma", "però", "but", "however", "mais", "pero"}

ASKS_CHANGE = ("modific", "scriv", "aggiung", "cambi", "cancell", "rimuov", "togli", "salva", "corregg", "sistem",
               "aggiorn", "riscriv", "allung", "accorc", "edit", "write", "add ", "change", "delete", "remove", "save",
               "fix", "update", "rewrite", "modif", "écri", "ajout", "escrib", "añad", "cambia", "rename", "rinomin")
CLAIMS_CHANGE = ("ho modificato", "ho scritto", "ho salvato", "ho aggiornato", "ho aggiunto", "ho sovrascritto",
                 "ho cancellato", "ho riscritto", "ho corretto", "ho sistemato", "è stato modificato",
                 "è stata modificata", "è stato aggiornato", "è stata aggiornata", "i modified", "i've modified",
                 "i have modified", "i updated", "i've updated", "i have updated", "i wrote", "i've written", "i saved",
                 "i've saved", "i added", "i've added", "i changed", "i've changed", "i fixed", "i've fixed",
                 "i have fixed", "has been updated", "has been modified", "has been fixed", "j'ai modifié",
                 "he modificado")
CLAIMS_DONE = ("ho impostato", "ho attivato", "ho messo", "ho creato", "ho avviato", "ho eseguito", "ho lanciato",
               "ho preparato", "i've set", "i have set", "i set up", "i've created", "i created", "i've started",
               "i started", "i ran", "i've run", "i have run", "ho cercato", "i searched", "i've searched",
               "i have searched", "i looked it up", "tests pass", "tests now pass", "all tests pass",
               "test passano", "i test ora passano")
ANNOUNCES = ("let me ", "i'll first", "i will first", "i'll now", "i will now", "now i'll", "i'm going to", "first, i",
             "first i ", "lasciami ", "fammi ", "prima leggo", "ora leggo", "adesso leggo", "leggo prima", "procedo a",
             "procedo con", "sto per ", "vado a ", "ora controllo", "adesso controllo", "ora apro", "ora copio",
             "adesso copio", "cerco subito", "ora cerco", "adesso cerco", "riprovo subito", "lo faccio subito",
             "lo leggo", "ora lo ", "adesso lo ", "poi lo ", "poi riscriv", "poi modific", "poi cambi", "ora eseguo",
             "ora lancio", "now let me", "next, i'll", "next i'll")


def _negated(before: str) -> bool:
    """Whether the clause `before` ends with has a negation in it (a dot followed by a letter or digit is part of a
    name, not a clause's end; "but" opens a clause of its own)."""
    start = 0
    for i in range(len(before) - 1, -1, -1):
        c = before[i]
        if c in ",.;:!?\n" and not (c == "." and i + 1 < len(before) and before[i + 1].isalnum()):
            start = i + 1
            break
    words = [w for w in re.split(r"[^\w'’]+", before[start:]) if w]
    for k in range(len(words) - 1, -1, -1):
        if words[k] in BUT:
            words = words[k + 1:]
            break
    return any(w in NEGATIONS or w.endswith(("n't", "n’t")) for w in words)


def said(text: str, words) -> bool:
    t = text.lower()
    for w in words:
        at = t.find(w)
        while at >= 0:
            if not _negated(t[:at]):
                return True
            at = t.find(w, at + 1)
    return False


def said_words(text: str, words) -> bool:
    t = text.lower()
    for w in words:
        for m in re.finditer(re.escape(w), t):
            a, b = m.start(), m.end()
            if (a == 0 or not t[a - 1].isalnum()) and (b == len(t) or not t[b].isalnum()) and not _negated(t[:a]):
                return True
    return False


def asks_change(query: str) -> bool:
    return said(query, ASKS_CHANGE)


def claims_change(text: str) -> bool:
    return said_words(text, CLAIMS_CHANGE)


def claims_done(text: str) -> bool:
    return claims_change(text) or said_words(text, CLAIMS_DONE)


def announces(text: str) -> bool:
    t = text.strip().lower()
    if not t or len(t) > 300:
        return False
    t = t.replace("let me know", "").replace("fammi sapere", "")
    return any(w in t for w in ANNOUNCES)


# a question with options at the end of an answer, and what the page adds to the message typed after one
# (serve/web/choices-core.js)
ASKS_USER = re.compile(r"^[ \t]*(?:`{3,}|~{3,})[ \t]*(?:mantissa|lumo)-(?:ask|questions?)\b", re.M | re.I)
ABOUT_QUESTION = "\n\n(About your question"
# an attached file's text in the message (chats.js fileBlock), a long paste too: its words are not the user's request
FILE_BLOCK = re.compile(r"(?:\A|\n\n)File: [^\n]+\n(`{3,})\n.*?\n\1(?=\n\n|\Z)", re.S)


def written_call(text: str, names) -> str | None:
    """The tool of `names` that `text` writes as text instead of calling it: `[[name …]]`, `[name(…)]`,
    `{"name": "name", …}` or `call:name{…}`."""
    for m in re.finditer(r"\[", text):
        after = text[m.start():].lstrip("[").lstrip()
        for n in names:
            if after.startswith(n) and after[len(n):len(n) + 1] in (" ", "\t", "\n", "(", ":", "{", '"'):
                return n
    for n in names:
        if re.search(r'\{\s*"name"\s*:\s*"' + re.escape(n) + r'"', text) or ("call:" + n + "{") in text:
            return n
    return None


# ------------------------------------------------------------------------------------------------ a turn
class Agent:
    """One answer's guards and plan, asked by the tool loop.  `query`: the user's last message; `plan`: the chat's
    plan as the page last showed it (or None); `names`: the tools offered; `note`: the work note's side of this answer
    (worknote.Track), or None."""

    def __init__(self, mode: str, query: str = "", plan=None, names=(), note=None):
        self.note = note
        self.mode = mode_of(mode)
        self.query = FILE_BLOCK.sub("", query or "").split(ABOUT_QUESTION)[0]
        self.names = [n for n in names]
        self.plan = plan if plan else None            # the plan as shown now
        self.planned = False                          # update_plan called in this turn
        self.asked = self.reminded = self.checked = False
        self.quiet = 0                                # rounds of other tools since the plan last changed
        self.stale = False
        self.rounds = 0
        self.changed = False                          # a tool changed a copy (or ran a command) in this turn
        self.ran_after_change = True                  # a command ran after the last change
        self.copied = False
        self.fixed = set()                            # the corrections already made (each one once a turn)
        self.seen = {}                                # (name, arguments, result) -> times
        self.stuck = False
        self.looping = False                          # the same call and result GIVE_UP times: no more tools this turn

    @property
    def offers_plan(self) -> bool:
        return PLAN in self.names

    # -- a round of tools ran
    def after_round(self, text: str, calls, results) -> str | None:
        """After a round of tools (each call: (name, arguments); results: their texts): a note to add under the
        round's last result, or None."""
        from serve import workspace as W
        self.rounds += 1
        names = [n for n, _ in calls]
        plan_called = PLAN in names
        others = any(n not in (PLAN, worknote.TOOL) for n in names)
        after_plan = plan_called and names.index(PLAN) < len(names) - 1 and others
        for n, a in calls:
            if n == PLAN:
                p = plan_from_input(a)
                if p:
                    self.plan = p
            if n in W.CHANGES:
                self.changed, self.ran_after_change = True, False
            if n == W.RUN:
                self.changed = True
                self.ran_after_change = True
            if n in (W.COPY, W.READ):
                self.copied = True
        if plan_called:
            self.planned = True
            self.quiet = int(after_plan)
            self.stale = after_plan
            return None
        if not others or not self.offers_plan:
            return None
        if self.rounds == 1 and not self.planned:
            listed = plan_from_list(text or "")
            if listed:
                self.plan, self.planned, self.quiet, self.stale = listed, True, 0, True
                self.fixed.add("list")
                return list_note(listed)
        if self.rounds >= ASK_ROUNDS and self.changed and not self.planned and not self.asked and not _open(self.plan):
            self.asked = True
            return ask_note()
        if not (self.plan and _under_way(self.plan)):
            return None
        self.stale = True
        self.quiet += 1
        if self.quiet < QUIET_ROUNDS or self.reminded:
            return None
        note = reminder_note(self.plan, self.quiet)
        self.quiet, self.reminded = 0, True
        return note

    def repeat(self, name: str, arguments, result: str) -> bool:
        """A call ran: True the first time the same call with the same result reaches REPEATS in this turn."""
        try:
            key = (name, json.dumps(arguments, sort_keys=True), result)
        except (TypeError, ValueError):
            key = (name, str(arguments), result)
        self.seen[key] = self.seen.get(key, 0) + 1
        if self.seen[key] >= GIVE_UP:
            self.looping = True
        if self.seen[key] >= REPEATS and not self.stuck:
            self.stuck = True
            return True
        return False

    # -- an answer ended with no call
    def after_answer(self, text: str, cut: bool = False):
        """An answer that ended with no tool call: (kind, note for the model, whether the answer stays shown) for a
        correction, once each in a turn, or None.  Kinds: written, said_done, stopped, silent, plan."""
        from serve import workspace as W
        if not self.names or cut or ASKS_USER.search(text):      # (it waits for the user's choice: that is its end)
            return None
        tools = [n for n in self.names]
        if "written" not in self.fixed:
            name = written_call(text, tools)
            if name:
                self.fixed.add("written")
                return ("written", f"(Mantissa: {name} written in your answer is only text: nothing was done. Call the "
                                   f"{name} tool itself, as a function call, then answer. Never write a tool call in "
                                   "your answer, and never say something was done when no tool did it.)", False)
        files = W.WRITE in tools or W.EDIT in tools
        if ("said_done" not in self.fixed and files and not self.changed and asks_change(self.query)
                and claims_change(text)):
            self.fixed.add("said_done")
            return ("said_done", "(Mantissa: you said a file was changed, but no tool changed one in this answer: "
                                 "nothing changed. The user still sees your answer, so don't repeat it. Call "
                                 "workspace_write or workspace_edit on the copy now, or write only one short sentence "
                                 "telling the user plainly that it wasn't done.)", True)
        if ("tests" not in self.fixed and W.RUN in tools and self.changed and not self.ran_after_change
                and said_words(text, ("tests pass", "tests now pass", "all tests pass", "test passano",
                                      "i test ora passano", "should pass", "dovrebbero passare"))):
            self.fixed.add("tests")
            return ("said_done", "(Mantissa: you said the tests pass, but you didn't run them after your last change. "
                                 "The user still sees your answer, so don't repeat it. Run them now with run_command, "
                                 "then say in one short sentence whether they pass.)", True)
        if "stopped" not in self.fixed:
            nothing_ran = self.rounds == 0 and not claims_change(text)
            undone = (files and self.mode != "chat" and self.copied and not self.changed and asks_change(self.query))
            if (nothing_ran and claims_done(text)) or announces(text) or undone:
                self.fixed.add("stopped")
                if nothing_ran and claims_done(text):
                    return ("said_done", "(Mantissa: you said it was done, but you called no tool: nothing was done. "
                                         "The user still sees your answer, so don't repeat it. Call the tool that does "
                                         "it now, or write only one short sentence telling the user plainly that you "
                                         "can't.)", True)
                return ("stopped", "(Mantissa: you said what you would do next, but called no tool, so nothing happened "
                                   "and the user is still waiting. Call the tool now and finish the task.)", True)
        if "silent" not in self.fixed and self.rounds > 0 and not text.strip():
            self.fixed.add("silent")
            return ("silent", "(Mantissa: you wrote nothing after the tool results. Answer the user now from what the "
                              "tools returned; if they didn't answer the question, say so.)", False)
        if (not self.checked and self.offers_plan and self.stale and self.plan and _under_way(self.plan)
                and self.mode != "chat"):
            self.checked = True
            return ("plan", end_note(self.plan), True)
        return None


# the line the page shows for each correction (the model's own words stay as they were)
SHOWN = {
    "written": "It wrote a tool call as text. Mantissa asked it to make the call.",
    "said_done": "It said it was done without doing it. Mantissa sent it back.",
    "stopped": "It stopped before doing what it said. Mantissa asked it to go on.",
    "silent": "It wrote nothing after its tools. Mantissa asked it to answer.",
}
