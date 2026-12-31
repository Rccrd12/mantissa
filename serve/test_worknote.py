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

    def test_reminders(self):
        t = N.Track()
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
let many = null;
for (let i = 0; i < 60; i++) many = n.applyNote(many, {done: ["part " + i], failed: ["way " + i], avoid: ["rule " + i]});
console.log(JSON.stringify({x, text, done: many.done.length, last: many.done[many.done.length - 1].text, first: many.avoid[0], empty: n.noteText(n.copyOf(null))}));""")
        self.assertEqual(got["x"], {"goal": "Port it", "avoid": ["no new packages"], "failed": ["regex: too slow"], "check": [], "next": "",
                                    "done": [{"text": "the parser", "by": "python test.py"}, {"text": "Read a.py"}]})
        self.assertEqual(got["text"], "Goal: Port it\nDon't:\n- no new packages\nDone:\n- the parser (checked by running: python test.py)\n"
                                      "- Read a.py\nTried and didn't work, don't try again:\n- regex: too slow")
        self.assertEqual((got["done"], got["last"], got["first"], got["empty"]), (24, "part 59", "rule 0", ""))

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
        self.assertEqual(got, {"none": nothing, "wrote": changed, "proved": proved, "looked": proved, "after": changed, "failed": changed,
                               "skipped": proved, "read": {**nothing, "worked": True}, "error": nothing})
        # the names the page tells a change by are the server's
        core = (WEB / "worknote-core.js").read_text(encoding="utf-8")
        self.assertIn(f"const CHANGES = {json.dumps(list(W.CHANGES))};", core)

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
console.log(JSON.stringify(out));""")
        self.assertIsNone(got["own"])
        self.assertEqual(got["failed"]["goal"], "Port it")
        self.assertEqual(got["edited"]["goal"], "Port all of it")
        self.assertEqual((got["told"], got["summed"], got["none"]), (None, None, None))
        self.assertIn("emptied", got["cleared"])


def call(name, says, **params):
    """A tool call after a few words, never the same twice: the loop guard leaves out of the prompt what repeats."""
    from serve.test_mcp import call_script
    return call_script(name, **params).replace("Let me check.", says)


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
                    call(N.TOOL, "One more thing.", failed="c.md: the path was refused", next="write b.md"),   # asked before the summary
                    "</think>\n\nThe user wants a parser.",                                   # the summary
                    "</think>\n\nI know.", "</think>\n\nStill here.", "</think>\n\nThe end."])
        got = self.page("""
const out = {};
const first = await ask("port the parser");
await ask("go on");
out.done = await ch.compactChat(chat);
out.compact = chat.compact;
const third = await ask("what next?");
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
        self.assertEqual(len(self.prompts), 10)
        # within the answer, the next question, and the note asked for before the summary: always on from what was read
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
            self.reads_on(i, j)
        self.assertIn("is about to be replaced by a summary", self.prompts[5])
        self.assertNotIn("about to be replaced", self.prompts[7])
        # after the summary: the whole note, word for word, and the chat goes on from there
        whole = ("Goal: Port the parser\nDon't:\n- no new packages\nDone:\n- a.md written\nTried and didn't work, don't try again:\n"
                 "- c.md: the path was refused\nNext step: write b.md")
        self.assertIn("The user wants a parser.\n\nYour work note of this job", self.prompts[7])
        self.assertIn(whole, self.prompts[7])
        self.reads_on(7, 8)
        # corrected by the user: the new one under the next question, what came before as it was read
        self.reads_on(8, 9)
        self.assertEqual(self.prompts[9].count("leave c.md alone"), 1)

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
