"""serve/worknote.py and serve/web/worknote-core.js: the work note of a long job, alone and through the real page and
server with a scripted engine - what the model reads, and that keeping the note never makes the engine read a chat again."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import workspace as W  # noqa: E402
from serve import worknote as N  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"


class Input(unittest.TestCase):
    def test_what_a_call_adds(self):
        self.assertEqual(N.from_input({"goal": " Port the  parser ", "done": "", "next": "none"}), {"goal": "Port the parser"})
        self.assertEqual(N.from_input({"failed": "- regex: too slow\n- 2) eval: unsafe"})["failed"], ["regex: too slow", "2) eval: unsafe"])
        self.assertEqual(N.from_input({"avoid": '["no new packages", "keep Python 3.8"]'})["avoid"], ["no new packages", "keep Python 3.8"])
        self.assertEqual(N.from_input('{"done": ["a", "b"]}'), {"done": ["a", "b"]})
        self.assertEqual(N.from_input({"failed": "3.5 GB of RAM was not enough"})["failed"], ["3.5 GB of RAM was not enough"])
        self.assertLessEqual(len(N.from_input({"done": "x" * 999})["done"][0]), N.MAX_LINE)
        self.assertRegex(N.from_input({"done": "totali.py prints 650,00 " * 40})["done"][0], r"(prints|totali\.py|650,00)…$")
        # a next step of "none": the note's goes only when Mantissa asked
        self.assertEqual(N.from_input({"done": "a", "next": "None."}), {"done": ["a"]})
        self.assertEqual(N.from_input({"done": "a", "next": "None."}, True), {"done": ["a"], "next": ""})
        self.assertEqual(N.from_input({"next": ""}, True), None)
        for nothing in ({}, {"text": "x"}, "words", None, {"done": [None, True]}):
            self.assertIsNone(N.from_input(nothing))

    def test_commands_that_prove_something(self):
        for c in ("python -m pytest", "cd app && npm test", "node build.js", r"C:\Python\python.exe run.py"):
            self.assertTrue(N.proves(c), c)
        for c in ("dir", "type a.txt", "cd app && ls -la", "echo ok", "copy a b", "", "Get-Content a.txt | more"):
            self.assertFalse(N.proves(c), c)


class Proof(unittest.TestCase):
    def ran(self, t, name, ok=True, **args):
        return t.ran(name, args, {"ok": ok}, W.CHANGES, W.RUN)

    def test_done_waits_for_a_command_that_ended_well(self):
        t = N.Track(commands=True)
        self.ran(t, W.WRITE, path="a.py")
        ok, text, add = t.write({"done": "the parser"})
        self.assertTrue(ok)
        self.assertIn("not checked yet", text)
        self.assertEqual(add, {"check": ["the parser"]})
        self.assertIsNone(self.ran(t, W.RUN, command="type a.py"), "looking at a file proves nothing")
        self.assertIsNone(self.ran(t, W.RUN, ok=False, command="python test.py"))
        self.assertIn("check", t.write({"done": "the parser"})[2])
        self.assertEqual(self.ran(t, W.RUN, command="python  test.py"), {"proved": "python test.py"})
        self.assertEqual(t.write({"done": "the parser"})[2], {"done": ["the parser"], "by": "python test.py"})
        self.ran(t, W.EDIT, path="a.py")
        self.assertIn("check", t.write({"done": "the other part"})[2], "changed again since the command")

    def test_without_commands_the_tools_that_worked_count(self):
        t = N.Track(commands=False)
        self.assertIn("check", t.write({"done": "all of it"})[2], "nothing ran")
        self.ran(t, W.WRITE, path="a.md")
        self.assertEqual(t.write({"done": "the summary"})[2], {"done": ["the summary"]})

    def test_the_answers_before_count(self):
        """A part noted in a later answer, or when Mantissa asks before a summary: what ran before proves it."""
        self.assertEqual(N.Track(True, {"worked": True, "changed": False, "by": "python test.py"}).write({"done": "the parser"})[2],
                         {"done": ["the parser"], "by": "python test.py"})
        self.assertIn("check", N.Track(True, {"worked": True, "changed": True, "by": None}).write({"done": "the parser"})[2])
        self.assertEqual(N.Track(True, {"worked": True, "changed": False, "by": None}).write({"done": "read it"})[2], {"done": ["read it"]})
        for other in (True, {}, {"by": 3, "worked": "yes"}, {"by": "python test.py", "changed": True}, None):
            self.assertIn("check", N.Track(True, other).write({"done": "the parser"})[2], other)

    def test_asked_at_a_turning_point(self):
        """A part that works, a way that failed again: asked at once, in a long job, and not again right after."""
        t = N.Track(commands=True, so_far={"calls": N.JOB_CALLS - 2})
        self.ran(t, W.WRITE, path="a.py")
        self.assertIsNone(t.after_round([W.WRITE]))
        self.ran(t, W.RUN, command="python test.py")
        note = t.after_round([W.RUN])
        self.assertTrue(t.asked)
        for words in ("that works", "goal, what the user wants", "every rule the user gave", "done, the part that works now", "call work_note"):
            self.assertIn(words, note)
        self.assertEqual(t.write({"goal": "The parser", "done": "a.py reads the file"})[2]["by"], "python test.py")
        self.assertIsNone(t.after_round([N.TOOL]))
        self.assertFalse(t.asked)
        self.ran(t, W.RUN, command="python test.py")
        self.assertIsNone(t.after_round([W.RUN]), "nothing changed since the note")
        self.ran(t, W.EDIT, path="a.py")
        self.ran(t, W.RUN, ok=False, command="python test.py")
        self.assertIsNone(t.after_round([W.EDIT, W.RUN]), "a first failure")
        self.ran(t, W.EDIT, path="a.py")
        self.ran(t, W.RUN, ok=False, command="python test.py")
        note = t.after_round([W.EDIT, W.RUN])
        self.assertIn("didn't work again", note)
        self.assertIn("failed, each way you tried", note)
        self.assertIn("any new rule the user gave", note)
        self.assertNotIn("goal,", note, "the note has it")
        self.assertEqual(t.write({}), (True, "Nothing added.", None))
        self.assertFalse(N.Track().write({})[0], "not asked")

    def test_the_goal_stays(self):
        """Seen on 2026-12-31 with Qwen4 and Mistral: asked for a line in the middle, they made the last question the goal."""
        t = N.Track(commands=True, so_far={"noted": True, "goal": True, "worked": True})
        t.asked = True
        self.assertEqual(t.write({"goal": "the --month option", "done": "it works"}),
                         (True, "Noted. The goal stays as it was.", {"done": ["it works"]}))
        self.assertEqual(t.write({"goal": "the --month option"}), (True, "Nothing added. The goal stays as it was.", None))
        t.whole = True                       # after an answer, with the note before it: another job may have begun
        self.assertEqual(t.write({"goal": "A web page"})[2], {"goal": "A web page"})
        t.asked = t.whole = False            # by itself
        self.assertEqual(t.write({"goal": "A web page"})[2], {"goal": "A web page"})

    def test_what_is_asked_after_an_answer(self):
        self.assertIn("goal, what the user wants from the whole job", N.ask())
        text = N.ask("Goal: Port it\nDone:\n- the parser")
        self.assertIn("word for word:\n\nGoal: Port it\nDone:\n- the parser\n\nCall work_note", text)
        self.assertIn("goal only if the user left this job", text)
        self.assertNotIn("goal, what", text)
        self.assertIn("goal, what", N.ask("Done:\n- the parser"))
        self.assertLess(len(N.ask("x" * 99999)), N.MAX_NOTE + 2000)
        for note, inside in (({"text": "Goal: x"}, True), ({"text": 3}, False), (True, False), (None, False)):
            self.assertEqual("which now says" in N.ask_messages([], note)[0]["content"], inside, note)

    def test_not_asked_too_early_or_too_often(self):
        def works(t):
            self.ran(t, W.EDIT, path="a.py")
            self.ran(t, W.RUN, command="python test.py")
            return t.after_round([W.EDIT, W.RUN])
        self.assertIsNone(works(N.Track(commands=True)), "a short job")
        self.assertIsNotNone(works(N.Track(commands=True, so_far={"noted": True})), "a note begun is a job")
        t = N.Track(commands=True, so_far={"calls": 20})
        self.assertIsNotNone(works(t))
        self.assertEqual([works(t) is not None for _ in range(12)], [False] * (N.GAP - 1) + [True] + [False] * (12 - N.GAP),
                         "left unanswered twice: no more")
        t.write({"next": "go on"})
        t.after_round([N.TOOL])
        self.assertEqual([works(t) is not None for _ in range(N.GAP)], [False] * (N.GAP - 1) + [True])
        t = N.Track(commands=True, so_far={"calls": 20})
        self.ran(t, W.RUN, command="python test.py")
        self.assertIsNone(t.after_round([W.RUN]), "nothing changed")
        self.ran(t, W.EDIT, path="a.py")
        self.ran(t, W.RUN, command="python test.py")
        self.ran(t, W.EDIT, path="a.py")
        self.assertIsNone(t.after_round([W.EDIT, W.RUN, W.EDIT]), "changed again since the command")

    def test_reminders(self):
        self.assertFalse(any(N.Track().after_round([W.READ]) for _ in range(20)), "not a job")
        t = N.Track(so_far={"calls": N.JOB_CALLS})
        notes = [t.after_round([W.READ]) for _ in range(N.QUIET_ROUNDS * 4)]
        self.assertEqual(sum(1 for n in notes if n), N.MAX_REMINDERS, "a model that doesn't answer is left alone")
        self.assertIsNotNone(notes[N.QUIET_ROUNDS - 1])
        t.write({"next": "go on"})
        self.assertIsNone(t.after_round([N.TOOL]))
        self.assertIn("nearly full", t.after_round([W.READ], N.NEARLY_FULL))
        self.assertIsNone(t.after_round([W.READ], 0.9), "said once")
        for note in [n for n in notes if n] + [N.ask()]:
            self.assertIn("Mantissa", note)


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class Core(unittest.TestCase):
    def node(self, body):
        r = subprocess.run(["node", "--input-type=module", "-e", f"const n = await import({json.dumps((WEB / 'worknote-core.js').as_uri())});\n{body}"],
                           capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_a_note_grows_and_loses_nothing(self):
        got = self.node("""
let x = n.applyNote(null, {goal: "Port it", avoid: ["no new packages"], next: "read a.py"});
x = n.applyNote(x, {failed: ["regex: too slow"], check: ["the parser"]});
x = n.applyNote(x, {failed: ["Regex, too slow."]});                 // the same said again
x = n.applyNote(x, {proved: "python test.py"});
x = n.applyNote(x, {done: ["Read a.py"]});                          // the next step is done
const text = n.noteText(x);
x = n.applyNote(x, {next: "write b.md"});
const next = [x.next, n.applyNote(x, {failed: ["b"]}).next, n.applyNote(x, {next: ""}).next];   // ("": nothing is left)
let many = null;
for (let i = 0; i < 60; i++) many = n.applyNote(many, {done: ["part " + i], failed: ["way " + i], avoid: ["rule " + i]});
x.next = "";
console.log(JSON.stringify({x, text, next, done: many.done.length, last: many.done[many.done.length - 1].text, first: many.avoid[0], empty: n.noteText(n.copyOf(null))}));""")
        self.assertEqual(got["x"], {"goal": "Port it", "avoid": ["no new packages"], "failed": ["regex: too slow"], "check": [], "next": "",
                                    "done": [{"text": "the parser", "by": "python test.py"}, {"text": "Read a.py"}]})
        self.assertEqual(got["text"], "Goal: Port it\nDon't:\n- no new packages\nDone:\n- the parser (checked by running: python test.py)\n"
                                      "- Read a.py\nTried and didn't work, don't try again:\n- regex: too slow")
        self.assertEqual((got["done"], got["last"], got["first"], got["empty"]), (24, "part 59", "rule 0", ""))
        self.assertEqual(got["next"], ["write b.md", "write b.md", ""])

    def test_a_line_said_again(self):
        """The same line in other words is one line: the one that says more stays.  Lines of the 31 December run."""
        same = [("Default csv.reader treated each full line as one address.",
                 'Default csv.reader treated each full line as one address; fixed with line.split("|").'),
                ("No regular expressions; every code line under 80 chars", "No regular expressions; every line of code under 80 characters"),
                ("Non modificare spese.csv; usare solo la libreria standard Python.",
                 "Non modificare spese.csv dopo la creazione; usare solo la libreria standard Python; non creare il grafico SVG adesso.")]
        other = [("--mese 11 prints 732.40", "--mese 12 prints 732.40"), ("part 1", "part 10"), ("install the web app with Rust",
                 "install the iOS app with Rust"), ("use the old API", "never use the old API key"), ("a.py", "a.py works")]
        got = self.node(f"""
const after = (a, b) => n.applyNote(n.applyNote(null, {{failed: [a]}}), {{failed: [b]}}).failed;
const kept = {json.dumps(same + other)}.map(([a, b]) => [after(a, b), after(b, a)]);
const done = n.applyNote({{done: [{{text: "top.py works", by: "python top.py"}}]}}, {{done: ["top.py works with --errors"]}}).done;
console.log(JSON.stringify({{kept, done}}));""")
        self.assertEqual(got["done"], [{"text": "top.py works with --errors", "by": "python top.py"}])
        for (a, b), (first, then) in zip(same, got["kept"]):
            self.assertEqual((len(first), then), (1, [b]), a)
        self.assertEqual([got["kept"][k][0] for k in (0, 2)], [[same[0][1]], [same[2][1]]], "the one that says more")
        self.assertEqual(got["kept"][len(same):], [[[a, b], [b, a]] for a, b in other])

    def test_where_the_work_stands(self):
        got = self.node("""
const t = (name, ok, more = {}) => ({name, ok, result: "x", state: ok ? "done" : "exited", ...more});
const run = (ok) => t("run_command", ok, ok ? {worknote: {proved: "python test.py"}} : {}), w = t("workspace_write", true), look = t("run_command", true);
const of = (...answers) => n.soFar([{role: "user", text: "q"}, ...answers.map((tools) => ({role: "assistant", tools}))]);
console.log(JSON.stringify({none: of([]), wrote: of([w]), proved: of([w, run(true)], []), looked: of([w, run(true)], [look, t("work_note", true, {worknote: {goal: "x"}})]),
  after: of([w, run(true)], [w]), failed: of([w, run(true)], [run(false)]), skipped: of([w, run(true)], [t("run_command", false, {state: "skipped"})]),
  read: of([t("workspace_read", true)]), error: of([t("workspace_write", false)])}));""")
        proved = {"worked": True, "changed": False, "by": "python test.py"}
        changed = {"worked": True, "changed": True, "by": None}
        nothing = {"worked": False, "changed": False, "by": None}
        self.assertEqual({k: v.pop("calls") for k, v in got.items()}, {"none": 0, "wrote": 1, "proved": 2, "looked": 3, "after": 3,
                                                                       "failed": 3, "skipped": 2, "read": 1, "error": 1})
        self.assertEqual({k for v in got.values() for k in (v.pop("noted"), v.pop("goal"))}, {False})
        self.assertEqual(got, {"none": nothing, "wrote": changed, "proved": proved, "looked": proved, "after": changed, "failed": changed,
                               "skipped": proved, "read": {**nothing, "worked": True}, "error": nothing})
        # the names the page tells a change by are the server's
        core = (WEB / "worknote-core.js").read_text(encoding="utf-8")
        self.assertIn(f"const CHANGES = {json.dumps(list(W.CHANGES))};", core)
        self.assertIn(f"export const JOB_CALLS = {N.JOB_CALLS};", core)
        got = self.node("""
const t = (name, more = {}) => ({name, ok: true, result: "x", state: "done", ...more}), w = t("workspace_write"), note = t("work_note", {worknote: {goal: "x"}});
const of = (...answers) => n.behind(answers.map(([tools, more]) => ({role: "assistant", tools, ...more})));
console.log(JSON.stringify({told: n.soFar([], {goal: "x"}), begun: n.soFar([], {next: "x"}),
  behind: [of(), of([[]]), of([[w]]), of([[w, note]]), of([[w, note, w]]), of([[w], {noteAdds: []}]), of([[w], {noteAdds: []}], [[w]]), of([[w]], [[]])],
  job: [n.isJob({messages: []}, []), n.isJob({messages: [], note: {goal: "x"}}, []), ...[[2, w], [3, w], [5, t("workspace_read")], [6, t("workspace_read")],
    [3, t("run_command", {worknote: {proved: "python a.py"}})], [3, t("run_command")]].map(([k, x]) => n.isJob({messages: []}, [{role: "assistant", tools: Array(k).fill(x)}]))]}));""")
        self.assertEqual((got["told"]["noted"], got["told"]["goal"], got["begun"]["noted"], got["begun"]["goal"]), (True, True, True, False))
        self.assertEqual(got["behind"], [False, False, True, False, True, False, True, True])
        self.assertEqual(got["job"], [False, True, False, True, False, True, True, False])

    def test_what_the_user_says_counts(self):
        """A rule or the next step comes in a message: asked for after its answer too, until the chat goes on to other things."""
        got = self.node("""
const t = (name, more = {}) => ({name, ok: true, result: "x", state: "done", ...more}), w = t("workspace_write"), note = t("work_note", {worknote: {goal: "x"}});
const of = (...answers) => n.behind(answers.flatMap(([tools, more]) => [{role: "user", text: "q"}, {role: "assistant", tools, ...more}]));
const something = {noteAdds: [{next: "x"}]}, nothing = {noteAdds: []};
console.log(JSON.stringify([of([[w, note]]), of([[w, note]], [[]]), of([[w], nothing]), of([[w], nothing], [[]]), of([[w], nothing], [[], something]),
  of([[w], nothing], [[], something], [[]]), of([[w], nothing], [[], nothing], [[]]), of([[w], nothing], [[], nothing], [[], nothing], [[]]),
  of([[w], nothing], [[], nothing], [[], something], [[], nothing], [[]]), of([[w], nothing], [[], nothing], [[], nothing], [[]], [[w]]),
  of([[w], nothing], [[], nothing], [[], nothing], [[w], nothing], [[]])]));""")
        self.assertEqual(got, [False, True, False, True, False, True, True, False, True, True, True])

    def test_what_the_model_has_not_read(self):
        got = self.node("""
const call = (add) => ({name: "work_note", round: 1, result: "Noted.", worknote: add});
const a = (add, time, more = {}) => ({role: "assistant", tools: [call(add)], note: {...n.applyNote(null, add), time}, ...more});
const q = {role: "user", text: "go on"}, out = {};
const own = a({goal: "Port it"}, 10);
out.own = n.unseen({messages: [q, own, q]}, [q, own], null);
out.failed = n.unseen({messages: [q, {...own, error: "full"}, q]}, [q, {...own, error: "full"}], null);
const fixed = {goal: "Port all of it", time: 20};
out.edited = n.unseen({messages: [q, own, q], note: fixed}, [q, own], null);
out.told = n.unseen({messages: [q, own, {...q, noted: fixed}, q], note: fixed}, [q, own, {...q, noted: fixed}], null);
out.summed = n.unseen({messages: [q, own, q], note: fixed}, [], fixed);
out.cleared = n.questionNote(n.unseen({messages: [q, own, q], note: {time: 30}}, [q, own], null));
out.none = n.unseen({messages: [q]}, [], null);
const asked = {role: "assistant", tools: [], noteAdds: [{failed: ["b"]}], note: {...n.applyNote(own.note, {failed: ["b"]}), time: 20}};   // after its end
out.asked = n.unseen({messages: [q, own, q, asked, q]}, [q, own, q, asked], null);
console.log(JSON.stringify(out));""")
        self.assertIsNone(got["own"])
        self.assertIsNone(got["asked"], "what it was asked for comes from what it has read")
        self.assertEqual(got["failed"]["goal"], "Port it")
        self.assertEqual(got["edited"]["goal"], "Port all of it")
        self.assertEqual((got["told"], got["summed"], got["none"]), (None, None, None))
        self.assertIn("emptied", got["cleared"])


def words(n):
    """A long text that never repeats: the loop guard cuts one that does."""
    return " ".join(f"{i * 7919 % 10007:x}" for i in range(n))


def rest(**params):
    """A call to work_note as the model goes on with it, once the prompt has opened it."""
    return "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items()) + "</function>\n</tool_call>"


def call(name, says, **params):
    """A tool call after a few words, never the same twice: the loop guard leaves out of the prompt what repeats."""
    from serve.test_mcp import call_script
    return call_script(name, **params).replace("Let me check.", says)


class InTheMiddle(unittest.TestCase):
    """The call the model is made to write after a tool's result (Service.prepare's "_call_now"), in each model's form."""

    def services(self):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service
        from serve.test_gemma4_frontend import G4Tok
        from serve.test_inkling2_frontend import InkTok
        from serve.test_mcp import ScriptedEngine
        from serve.test_mistral_frontend import TEMPLATE, MsTok
        root = WEB.parents[1]
        with tempfile.TemporaryDirectory() as d:
            mistral = Path(d) / "chat_template.jinja"
            mistral.write_text(TEMPLATE, encoding="utf-8")
            for name, path, tok, says in (
                    ("qwen", root / "serve/chat_template.jinja", ByteTokenizer(), rest(done="a part")),
                    ("qwen4", root / "serve/fixtures/qwen4_35b/chat_template.jinja", ByteTokenizer(), rest(done="a part")),
                    ("gemma4", root / "tools/gemma4/chat_template.jinja", G4Tok(), 'done:<|"|>a part<|"|>}<tool_call|>'),
                    ("inkling", root / "tools/ik2/chat_template.jinja", InkTok(), '{"name":"work_note","args":{"done":"a part"}}<|end_message|>'),
                    ("mistral", mistral, MsTok(), '{"done": "a part"}')):
                yield name, Service(ScriptedEngine(tok, [says]), tok, ChatTemplate(path)), tok

    def test_what_came_before_stays_as_it_was_read(self):
        import threading
        from serve.frontend import openai_to_messages
        call = lambda k, name, args: [{"role": "assistant", "content": "", "tool_calls": [{"id": k, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args)}}]}, {"role": "tool", "tool_call_id": k, "content": "ok"}]   # noqa: E731
        ran = [{"role": "user", "content": "write it"}] + call("a", W.RUN, {"command": "python a.py"})
        then = ran + call("b", N.TOOL, {"done": "a part"})
        for name, svc, tok in self.services():
            for effort in (None, "none", "high"):
                def prepare(messages, now=None):
                    msgs, tools, kw = openai_to_messages({"messages": messages, "tools": [{"type": "function", "function": N.tool()}],
                                                          **({"reasoning_effort": effort} if effort else {})}, inkling=name == "inkling")
                    kw.update({"_call_now": now} if now else {})
                    return (*svc.prepare(msgs, tools, kw, 500), tools, kw)
                with self.subTest(model=name, effort=effort):
                    before, asked, after = (tok.decode(prepare(*x)[0]) for x in ((ran,), (ran, N.TOOL), (then,)))
                    if (name, effort) == ("mistral", "none"):   # (its thinking, opened and closed by the prompt, is never sent back)
                        before = before.removesuffix("[THINK][/THINK]")
                    self.assertTrue(asked.startswith(before), asked[-200:])
                    self.assertTrue(after.startswith(asked), after[-200:])
                    ids, thinking, max_new, tools, kw = prepare(ran, N.TOOL)
                    self.assertFalse(thinking)
                    calls = [x.call for kind, x in svc.run(ids, thinking, tools, max_new, {"_prefill": kw["_prefill"]}, threading.Event())
                             if kind == "event" and x.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls], [(N.TOOL, {"done": "a part"})])


PAGE = """
document.getElementById = () => null;
globalThis.requestAnimationFrame = (f) => setTimeout(f, 0);
const get = globalThis.fetch;
globalThis.fetch = (u, o) => get(new URL(u, process.argv[3] + "/"), o);
const ch = await import(web + "/chats.js"), core = await import(web + "/worknote-core.js");
st.S.health = await (await fetch("health")).json();
const chat = {id: "chat-a", title: "t", named: true, system: "", messages: []};
st.S.chats = [chat];
st.S.current = chat;
const ask = async (text) => {
  chat.messages.push({id: "q" + chat.messages.length, role: "user", text, images: [], files: [], time: Date.now()});
  await ch.answer();
  return chat.messages[chat.messages.length - 1];
};
const noted = async () => { while (st.S.noting) await new Promise((r) => setTimeout(r, 10)); };   // asked after an answer
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class PageAndServer(unittest.TestCase):
    """The real page in Node against the real server, the engine scripted: each prompt is what the engine would read."""

    def start(self, scripts, context=65536):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service, serve
        from serve.test_mcp import ScriptedEngine
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, scripts, max_context=context)
        self.svc = Service(self.engine, tok, ChatTemplate(WEB.parent / "chat_template.jinja"))
        self.svc.workspaces = W.Workspaces(Path(self.tmp.name) / "workspaces")
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def page(self, body):
        from serve.test_dashboard import PAGE_STUBS
        p = Path(self.tmp.name) / "page.mjs"
        p.write_text(PAGE_STUBS + PAGE + body + "\nprocess.exit(0);", encoding="utf-8")
        r = subprocess.run(["node", str(p), WEB.as_uri(), f"http://127.0.0.1:{self.httpd.server_address[1]}"], capture_output=True,
                           encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.prompts = [self.engine.prompt_text(i) for i in range(len(self.engine.prompts))]
        return json.loads(r.stdout.strip().splitlines()[-1])

    def reads_on(self, i, j):
        """Prompt j goes on from all the engine held after prompt i: nothing before its end is read again."""
        a, b = self.prompts[i], self.prompts[j]
        same = os.path.commonprefix([a, b])
        self.assertEqual(a[len(same):], "", f"prompt {j} parts from prompt {i} at: {a[len(same) - 80:len(same)]!r}")

    def test_the_note_through_a_summary(self):
        self.start([call(N.TOOL, "First the note.", goal="Port the parser", avoid="no new packages"),
                    call(W.WRITE, "Now the file.", path="a.md", content="hello"),
                    call(N.TOOL, "That is written.", done="a.md written", next="write b.md"), "</think>\n\nHalf done.",
                    "</think>\n\nGoing on.",                                                   # the second question
                    call(N.TOOL, "One more thing.", failed="c.md: the path was refused", next="write b.md"),   # asked after it
                    "</think>\n\nThe user wants a parser.",                                   # the summary
                    "</think>\n\nI know.", "</think>\n\nNothing.", "</think>\n\nStill here.", "</think>\n\nThe end."])
        got = self.page("""
const out = {};
const first = await ask("port the parser");
await ask("go on");
await noted();
out.done = await ch.compactChat(chat);
out.compact = chat.compact;
const third = await ask("what next?");
await noted();
out.noted = chat.messages[4].noted || null;
await ask("and now?");
chat.note = {...core.copyOf(core.noteOf(chat)), avoid: ["no new packages", "leave c.md alone"], time: Date.now() + 1};   // as the panel saves it
await ask("ok");
out.told = chat.messages[8].noted;
out.read = (first.tools || []).map((t) => [t.name, t.ok, t.result]);
out.errors = chat.messages.map((m) => m.error).filter(Boolean);
console.log(JSON.stringify(out));""")
        self.assertEqual(got["errors"], [])
        self.assertTrue(got["done"])
        note = {"goal": "Port the parser", "avoid": ["no new packages"], "done": [{"text": "a.md written"}], "check": [],
                "failed": ["c.md: the path was refused"], "next": "write b.md"}
        self.assertEqual(got["compact"]["note"], note)
        self.assertEqual(got["compact"]["summary"], "The user wants a parser.")
        self.assertIsNone(got["noted"], "the summary has it: nothing under the question")
        self.assertEqual(got["told"]["avoid"], ["no new packages", "leave c.md alone"])
        self.assertEqual(len(self.prompts), 11, "asked after the answer: not again before the summary")
        # within the answer, the next question, and the note asked for after it: always on from what was read
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
            self.reads_on(i, j)
        self.assertIn("will be replaced by a summary", self.prompts[5])
        self.assertNotIn("will be replaced by a summary", self.prompts[7])
        # after the summary: the whole note, word for word, and the chat goes on from there
        whole = ("Goal: Port the parser\nDon't:\n- no new packages\nDone:\n- a.md written\nTried and didn't work, don't try again:\n"
                 "- c.md: the path was refused\nNext step: write b.md")
        self.assertIn("The user wants a parser.\n\nYour work note of this job", self.prompts[7])
        self.assertIn(whole, self.prompts[7])
        self.reads_on(7, 8)
        self.reads_on(7, 9)
        # corrected by the user: the new one under the next question, what came before as it was read
        self.reads_on(9, 10)
        self.assertEqual(self.prompts[10].count("leave c.md alone"), 1)

    # six calls that end in a script that works: a job, and a turning point
    JOB = [call(W.WRITE, "The script.", path="a.py", content="print(1)"), call(W.LIST, "Is it there?"), call(W.READ, "I read it.", path="a.py"),
           call(W.WRITE, "Notes.", path="n.md", content="x"), call(W.READ, "And those.", path="n.md"), call(W.RUN, "I try it.", command="python a.py")]

    def commands(self):
        from unittest import mock
        from serve import sandbox
        for name, what in (("run", lambda *a, **k: sandbox.Ran(code=0, output="1")), ("available", lambda: True)):
            patch = mock.patch.object(sandbox, name, what)
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_line_when_a_part_works(self):
        """The model is asked under the result and its next words are the call: what it had read stays read, in the answer
        and with the next question."""
        self.commands()
        self.start(self.JOB + [rest(goal="A script", avoid="no packages", done="a.py prints 1", next="tell the user"),
                               "I think.</think>\n\nIt works.", "</think>\n\nYou are welcome."])
        got = self.page("""
const first = await ask("write a.py"), noting = !!st.S.noting;
const second = await ask("thanks");
console.log(JSON.stringify({note: core.noteOf(chat), text: first.text, thought: first.reasoning, noting,
  tools: first.tools.map((t) => t.name), noted: chat.messages[2].noted || null, errors: chat.messages.map((m) => m.error).filter(Boolean)}));""")
        self.assertEqual(got["errors"], [])
        self.assertEqual({k: got["note"][k] for k in ("goal", "avoid", "done", "next")},
                         {"goal": "A script", "avoid": ["no packages"], "done": [{"text": "a.py prints 1", "by": "python a.py"}], "next": "tell the user"})
        self.assertEqual(got["tools"][-2:], [W.RUN, N.TOOL])
        self.assertTrue(got["text"].endswith("I try it.\n\nIt works."), got["text"])
        self.assertFalse(got["noting"], "the note is up to date: nothing asked after the answer")
        self.assertIn("(Mantissa: that works.", self.prompts[6])
        self.assertTrue(self.prompts[6].endswith("<think>\n\n</think>\n\n<tool_call>\n<function=work_note>\n"))
        self.assertIsNone(got["noted"])
        for i in range(8):
            self.reads_on(i, i + 1)

    def test_asked_with_nothing_to_add(self):
        """An empty call, or words without an end: the job goes on, and nothing of it shows."""
        self.commands()
        self.start(self.JOB + ["I have nothing to write.", "</think>\n\nIt works.", "</think>\n\nNothing."])
        got = self.page("""
const first = await ask("write a.py");
await noted();
console.log(JSON.stringify({text: first.text, error: first.error || null, asked: first.noteAdds}));""")
        self.assertIsNone(got["error"])
        self.assertTrue(got["text"].endswith("I try it.\n\nIt works."), got["text"])
        self.assertEqual(got["asked"], [], "asked after the answer too, and nothing to add")
        self.assertIn("Nothing added.", self.prompts[7])
        self.reads_on(6, 7)

    def test_asked_and_no_call_comes(self):
        self.commands()
        self.start(self.JOB + ["<parameter=done>\n" + words(400), "</think>\n\nIt works.", "</think>\n\nNothing."])
        got = self.page("""
const first = await ask("write a.py");
console.log(JSON.stringify({text: first.text, error: first.error || null, tools: first.tools.map((t) => [t.name, t.state])}));""")
        self.assertIsNone(got["error"])
        self.assertTrue(got["text"].endswith("I try it.\n\nIt works."), got["text"])
        self.assertEqual(self.prompts[7], self.prompts[6][:-len("\n</think>\n\n<tool_call>\n<function=work_note>\n")])
        self.assertEqual(got["tools"][-1], [N.TOOL, "skipped"])

    def test_asked_after_an_answer(self):
        """While the user reads: out of the conversation, so the next question is read as if nothing had been asked."""
        self.start([call(W.WRITE, f"File {i}.", path=f"{i}.md", content="x") for i in range(3)] +
                   ["</think>\n\nThree files.", call(N.TOOL, "The note.", goal="Three files", avoid="no lists", next="a fourth"),
                    "</think>\n\nReady.", call(N.TOOL, "The rest.", avoid="no lists, no tables", next="none"),
                    "</think>\n\nIt is noon.", "</think>\n\nNothing.", "</think>\n\nYou are welcome.", "</think>\n\nNothing.",
                    "</think>\n\nGood night.", "</think>\n\nThree files were written.", "</think>\n\nNo more."])
        got = self.page("""
await ask("three files");
const during = !!st.S.noting && !st.S.busy, asks = [];
await noted();
for (const q of ["no tables either, and that's all", "what time is it?", "thanks", "good night"]) {
  await ask(q);
  asks.push(!!st.S.noting);
  await noted();
}
await ch.compactChat(chat);
await ask("what next?");
console.log(JSON.stringify({during, asks, adds: chat.messages.map((m) => m.noteAdds).filter(Boolean), noted: chat.messages.map((m) => m.noted).filter(Boolean), compact: chat.compact.note,
  errors: chat.messages.map((m) => m.error).filter(Boolean)}));""")
        self.assertEqual(got["errors"], [])
        self.assertEqual((got["during"], got["asks"], got["noted"]), (True, [True, True, True, False], []))
        self.assertEqual(got["adds"], [[{"goal": "Three files", "avoid": ["no lists"], "next": "a fourth"}],
                                       [{"avoid": ["no lists, no tables"], "next": ""}], [], [], []])
        self.assertEqual({k: got["compact"][k] for k in ("goal", "avoid", "next")}, {"goal": "Three files", "avoid": ["no lists, no tables"], "next": ""})
        asked = [i for i, p in enumerate(self.prompts) if "will be replaced by a summary" in p]
        self.assertEqual(asked, [4, 6, 8, 10, 12], "and before the summary, for the answer it wasn't asked after")
        self.assertNotIn("which now says", self.prompts[4])
        for i in (6, 8, 10, 12):
            self.assertIn("which now says, word for word:\n\nGoal: Three files\nDon't:\n- no lists", self.prompts[i])
        for i, j in ((3, 4), (3, 5), (5, 6), (5, 7), (7, 8), (7, 9), (9, 10), (9, 11), (11, 12)):
            self.reads_on(i, j)
        self.assertIn("Goal: Three files", self.prompts[-1])

    def test_an_incognito_chat_stays_out_of_the_transcripts(self):
        self.start([call(W.WRITE, f"File {i}.", path=f"{i}.md", content="x") for i in range(6)] +
                   ["</think>\n\nSix files.", call(N.TOOL, "The note.", goal="Six files"), "</think>\n\nReady.", "</think>\n\nSix files were written."])
        got = self.page("""
chat.incognito = true;
const sent = [], real = globalThis.fetch;
globalThis.fetch = (u, o) => { if (String(u).includes("chat/completions")) sent.push(JSON.parse(o.body).strata_private || false); return real(u, o); };
await ask("six files");
await noted();
chat.messages[1].noteAdds = undefined;                   // (asked again, before the summary)
await ch.compactChat(chat);
console.log(JSON.stringify(sent));""")
        self.assertEqual(got, [True] * 4)

    def test_a_question_ends_it(self):
        self.start([call(W.WRITE, f"File {i}.", path=f"{i}.md", content="x") for i in range(6)] +
                   ["</think>\n\nSix files.", "</think>\n\n" + words(2000), "</think>\n\nHere."])
        self.engine.delay = 0.002
        got = self.page("""
await ask("six files");
const during = !!st.S.noting;
await new Promise((r) => setTimeout(r, 300));            // (it is being written)
const from = Date.now();
const second = await ask("and now?");
console.log(JSON.stringify({during, after: !!st.S.noting, text: second.text, ms: Date.now() - from, adds: chat.messages[1].noteAdds || null}));""")
        self.assertEqual((got["during"], got["text"], got["adds"]), (True, "Here.", None))
        self.assertTrue(got["after"], "asked again after the next answer")
        self.assertLess(got["ms"], 5000, "it waited for the note")

    def test_asked_before_a_summary_what_ran_before_is_done(self):
        """Seen on 2026-12-31 with Qwen4 and Mistral: a part checked in an earlier answer was noted as not checked yet."""
        from unittest import mock
        from serve import sandbox
        self.start([call(W.WRITE, "The script.", path="a.py", content="print(1)"), call(W.RUN, "I try it.", command="python a.py"),
                    "</think>\n\nIt works.", call(N.TOOL, "The note.", goal="A script", done="a.py prints 1"),
                    "</think>\n\nA script.", "</think>\n\nDone."])
        ran = lambda *a, **k: sandbox.Ran(code=0, output="1")
        with mock.patch.object(sandbox, "run", ran), mock.patch.object(sandbox, "available", lambda: True):
            got = self.page("""
await ask("write a.py " + "and take care ".repeat(20));
chat.note = {...core.copyOf(null), next: "try a.py", time: 1};                                 // a note begun: a job
await ch.compactChat(chat);
console.log(JSON.stringify(chat.compact.note));""")
        self.assertEqual(got["done"], [{"text": "a.py prints 1", "by": "python a.py"}])
        self.assertEqual(got["check"], [])

    def test_a_chat_without_a_job_is_summed_up_as_before(self):
        self.start(["</think>\n\nHello. " + " ".join(f"Word {i} of mine." for i in range(40)), "</think>\n\nThey greeted each other."])
        got = self.page("""
await ask("hello, " + "nice to meet you ".repeat(20));
const done = await ch.compactChat(chat);
console.log(JSON.stringify({done, note: chat.compact.note || null}));""")
        self.assertEqual(got, {"done": True, "note": None})
        self.assertEqual(len(self.prompts), 2, "no request for the note")

    def test_an_answer_that_fills_the_context(self):
        """The answer ends in an error and the model is never sent it again: the note under the next question is all it
        has of the work."""
        self.start([call(N.TOOL, "The note first.", goal="Read the log", failed="reading it whole: it doesn't fit"),
                    call(W.READ, "I read it.", path="log.txt"), call(W.READ, "I read the other.", path="log2.txt"), "</think>\n\nOn it."],
                   context=30000)
        folder = self.svc.workspaces.of("chat-a").dir
        folder.mkdir(parents=True)
        for name in ("log.txt", "log2.txt"):
            (folder / name).write_text(" ".join(map(str, range(2000))), encoding="utf-8")
        got = self.page("""
const first = await ask("read the log");
first.usage = undefined;
const second = await ask("go on");
console.log(JSON.stringify({error: first.error, note: first.note, text: second.text, error2: second.error || null}));""")
        self.assertIn("context", got["error"])
        self.assertEqual(got["note"]["goal"], "Read the log")
        self.assertEqual((got["text"], got["error2"]), ("On it.", None))
        self.assertNotIn("1998 1999", self.prompts[-1])
        self.assertIn("the work note of this job as it is now", self.prompts[-1])
        self.assertIn("- reading it whole: it doesn't fit", self.prompts[-1])

    def test_off_nothing_changes(self):
        self.start(["</think>\n\nHello."])
        self.page("""st.P.work_note = false;
await ask("hello");
console.log("{}");""")
        self.assertNotIn(N.TOOL, self.prompts[0])


if __name__ == "__main__":
    unittest.main()
