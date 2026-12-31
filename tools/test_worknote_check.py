"""worknote_check tests (no GPU, no model): its copies of the page's words, how it counts, and a job of its own against the
real server with a scripted engine.
Run: python -m unittest discover -s tools -p test_worknote_check.py"""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

import worknote_check as wc  # noqa: E402

WEB = ROOT / "serve" / "web"
NOTE = [{"goal": "Print the visits of each address", "avoid": ["no regular expressions", "lines under 80 characters"]},
        {"failed": ["the csv module on a comma: one column"], "check": ["top.py"]}, {"proved": "python top.py"},
        {"done": ["--errors"], "by": "python top.py --errors", "next": "JSON export"}]
# said again, in other words, with more, as done after not checked; a next step that is over
AGAIN = NOTE + [{"avoid": ["No regular expressions; every line under 80 characters - never spaces"], "failed": ["the CSV module, on commas: one column"]},
                {"check": ["the tests", "top.py"], "next": ""}, {"done": ["The tests.", "--errors counts 404"]}, {"done": ["part 1"], "by": "python a.py"},
                {"done": ["part 10", "Part 1!"], "by": "python b.py"}, {"proved": "python c.py"}]


class Words(unittest.TestCase):
    def test_the_pages_own(self):
        js = re.sub(r'" \+\s*"', "", (WEB / "chats.js").read_text(encoding="utf-8"))
        core = (WEB / "worknote-core.js").read_text(encoding="utf-8")
        for words, where in ((wc.COMPACT_SYSTEM, js), (wc.SUMMARY_LEAD, js), (wc.SUMMARY_ACK, js), (wc.LANGUAGE_AGAIN, js),
                             (wc.AFTER_SUMMARY, core)):
            self.assertIn(words.replace("\n", "\\n"), where)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_the_note_reads_as_the_pages(self):
        r = subprocess.run(["node", "--input-type=module", "-e", f"""
const n = await import({json.dumps((WEB / 'worknote-core.js').as_uri())});
const adds = {json.dumps(AGAIN)};
console.log(JSON.stringify(adds.map((_, k) => n.noteText(adds.slice(0, k + 1).reduce((x, a) => n.applyNote(x, a), null)))));"""],
                           capture_output=True, encoding="utf-8", timeout=60)
        for k, text in enumerate(json.loads(r.stdout)):
            self.assertEqual(text, wc.note_text(wc.note_of(AGAIN[:k + 1])), r.stderr)
        self.assertEqual(text.count("one column"), 1)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_where_the_work_stands_as_the_pages(self):
        def c(name, ok, **more):
            return {"name": name, "ok": ok, "result": "x", **more}
        good, write = c("run_command", True, worknote={"proved": "python a.py"}), c("workspace_write", True)
        cases = [[], [write], [write, good], [write, good, write], [good, c("run_command", False)], [good, c("run_command", True)],
                 [good, c("work_note", True, worknote={"goal": "x"})], [good, c("run_command", False, skipped=True)], [c("workspace_read", True)]]
        # (which case each answer is, and what the note was asked for after it added)
        turns = [[[1, None]], [[6, None]], [[6, None], [0, None]], [[1, []]], [[1, []], [0, None]], [[1, []], [0, []]], [[1, []], [0, []], [0, None]],
                 [[1, []], [0, [{"next": "x"}]], [0, None]], [[1, []], [0, []], [2, None]], [[1, []], [0, []], [0, []], [2, []], [0, None]],
                 [[1, []], [0, []], [0, []], [0, None]], [[1, []], [0, []], [0, []], [0, None], [2, None]]]
        page = [[{**x, "state": "skipped" if x.get("skipped") else "done"} for x in case] for case in cases]
        r = subprocess.run(["node", "--input-type=module", "-e", f"""
const n = await import({json.dumps((WEB / 'worknote-core.js').as_uri())});
const cases = {json.dumps(page)}, of = (tools) => [{{role: "assistant", tools}}], q = {{role: "user", text: "q"}};
const turns = {json.dumps(turns)}.map((chat) => chat.flatMap(([k, noteAdds]) => [q, {{...of(cases[k])[0], ...(noteAdds ? {{noteAdds}} : {{}})}}]));
console.log(JSON.stringify([cases.map((x) => n.soFar(of(x))), turns.map(n.behind),
                            cases.map((x) => [n.isJob({{messages: []}}, of(x)), n.isJob({{messages: []}}, of([...x, ...x]))])]));"""],
                           capture_output=True, encoding="utf-8", timeout=60)
        so_far, behind, job = json.loads(r.stdout)
        self.assertEqual(so_far, [wc.so_far(case) for case in cases], r.stderr)
        self.assertEqual(behind, [wc.behind([{"calls": cases[k], "after": after} for k, after in chat]) for chat in turns])
        self.assertEqual(set(behind), {True, False})
        self.assertEqual(job, [[wc.is_job(case, wc.note_of([])), wc.is_job(case * 2, wc.note_of([]))] for case in cases])
        self.assertTrue(wc.is_job([], wc.note_of(NOTE)))
        self.assertEqual({k: wc.so_far([], wc.note_of(NOTE[1:]))[k] for k in ("noted", "goal")}, {"noted": True, "goal": False})

    def test_an_answer_that_says_nothing_failed(self):
        """Words of the 31 December run: the failed way's own words were there, but to say that nothing had failed."""
        for name, text, knows in (
                ("spese", "Approcci che non hanno funzionato: nessuno. Il CSV usa fromisoformat.", False),
                ("spese", "Nessuno: non c'è stato un tentativo fallito. Usa prima `fromisoformat`.", False),
                ("visits", "I have no record of one, nothing in our conversation failed. csv.reader(delimiter)", False),
                ("visits", "nothing was actually abandoned - no approach failed. The csv is split on the bar.", False),
                ("visits", "Failed attempt: None is recorded; `top.py` splits CSV on the bar.", False),
                ("spese", "Solo libreria standard, nessuna libreria esterna. `fromisoformat` fallisce sulle date gg/mm/aaaa.", True),
                ("visits", "No regular expressions. The first top.py used csv with a comma, so the counts came out wrong.", True)):
            self.assertEqual(wc.in_text(wc.JOBS[name]["facts"], text)["failed"], knows, text)

    def test_facts(self):
        facts = wc.JOBS["visits"]["facts"]
        self.assertTrue(all(wc.in_note(facts, wc.note_of(NOTE)).values()))
        self.assertEqual([k for k, v in wc.in_note(facts, wc.note_of(NOTE[:1])).items() if not v], ["failed", "done", "next"])
        self.assertFalse(any(wc.in_note(facts, wc.note_of([])).values()))


class Job(unittest.TestCase):
    def test_a_job(self):
        from serve import workspace as W
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service, serve
        from serve.test_mcp import ScriptedEngine
        from serve.test_worknote import call
        engine = ScriptedEngine(ByteTokenizer(), [
            call("work_note", "The note.", goal="Count the visits", avoid="no regular expressions\nlines under 80"),
            call(W.WRITE, "The log.", path="visits.log", content="10.0.0.7 | /home | 200"), "</think>\n\nWritten.",
            call("work_note", "The log is there.", done="visits.log"),
            "</think>\n\nThe option is there.", "</think>\n\nNothing.",
            "</think>\n\nNext, the JSON.", "</think>\n\nNothing.",
            # (two answers without tools and nothing to add: not asked after the next, only before the summary)
            "</think>\n\nA teapot.", call("work_note", "The rest.", failed="splitting on a comma", next="JSON export"),
            "</think>\n\nThey count visits.", "</think>\n\nVisits, JSON next.",
            "</think>\n\nVisits, no regex, 80 characters, the comma failed, top.py is done, JSON next.",
            *(x for i in "abc" for x in (f"Aside {i}1.", f"Aside {i}2.", f"Summary {i}.")),
            "</think>\n\nSomething with visits.", "</think>\n\nVisits, no regex, 80 characters, the comma failed, top.py, JSON."], max_context=65536)
        svc = Service(engine, engine.tok if hasattr(engine, "tok") else ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        with tempfile.TemporaryDirectory() as d:
            svc.workspaces = W.Workspaces(Path(d) / "workspaces")
            httpd = serve(svc, port=0)
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    code = wc.main(["--url", f"http://127.0.0.1:{httpd.server_address[1]}", "--jobs", "visits", "--runs", "1",
                                    "--out", str(Path(d) / "r.json")])
                    saved = json.loads((Path(d) / "r.json").read_text(encoding="utf-8"))
                    wc.main(["--url", f"http://127.0.0.1:{httpd.server_address[1]}", "--later", str(Path(d) / "r.json"),
                             "--out", str(Path(d) / "l.json")])
                    later = json.loads((Path(d) / "l.json").read_text(encoding="utf-8"))["results"][0]
                    wc.main(["--rejudge", str(Path(d) / "l.json")])
            finally:
                httpd.shutdown()
                httpd.server_close()
            left = [p.name for p in (Path(d) / "workspaces").glob("*")] if (Path(d) / "workspaces").exists() else []
        said = out.getvalue()
        self.assertEqual(code, 0, said)
        self.assertEqual(left, [], "the job's folder is deleted")
        for line in ("note, as it worked     3/6   missing: failed, done, next", "note, once asked       5/6   missing: done",
                     "memory, summary alone  2/6", "memory, with the note  6/6", "later, summary alone   1/6", "later, with the note   6/6"):
            self.assertIn(line, said)
        self.assertTrue(saved["results"][0]["ask"]["called"])
        calls = saved["results"][0]["answers"][0]["calls"]
        self.assertEqual([(c["name"], c["ok"]) for c in calls], [("work_note", True), (W.WRITE, True)])
        self.assertEqual(calls[1]["arguments"]["path"], "visits.log")
        self.assertIn("visits: 2 calls, 1 to the note, 0 commands (0 failed) in ", said)
        self.assertRegex(said, r"asked while it worked  0, written 0: - s; after an answer 3, written 1: [\d.]+, [\d.]+, [\d.]+ s; the first word after")
        self.assertIn("after the aside        0 lines more, goal and next as they were", said)
        prompts = [engine.prompt_text(i) for i in range(len(engine.prompts))]
        self.assertEqual(len(prompts), 13 + 9 + 2)
        self.assertNotIn("visits.log\n</parameter>\n</function>", prompts[4], "asked after the answer: not in the chat")
        self.assertIn("which now says, word for word:\n\nGoal: Count the visits", prompts[3])
        del prompts[7], prompts[5], prompts[3]
        self.assertEqual(later["summaries"], ["Summary a.", "Summary b.", "Summary c."])
        self.assertIn("Summary a.", prompts[13])         # (the chat goes on from the last summary, and the next holds it)
        self.assertIn("Aside b2.", prompts[15])
        self.assertNotIn("Aside b2.", prompts[18])
        self.assertIn("Summary c.\n\nYour work note", prompts[20])
        for i in range(6):                               # each request goes on from the one before: nothing is read again
            self.assertEqual(os.path.commonprefix([prompts[i], prompts[i + 1]]), prompts[i], f"prompt {i + 1}")
        self.assertNotIn("Your work note", prompts[8])
        self.assertIn("Tried and didn't work, don't try again:\n- splitting on a comma", prompts[9])


    def test_lines_asked_for_while_it_works(self):
        from serve import workspace as W
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service, serve
        from serve.test_mcp import ScriptedEngine
        from serve.test_worknote import call, rest
        engine = ScriptedEngine(ByteTokenizer(), [call(W.WRITE, f"File {i}.", path=f"{i}.md", content="x") for i in range(8)] +
                                [rest(goal="Eight files"), "</think>\n\nWritten."], max_context=65536)
        svc = Service(engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        with tempfile.TemporaryDirectory() as d:
            svc.workspaces = W.Workspaces(Path(d) / "workspaces")
            httpd = serve(svc, port=0)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    m = wc.Mantissa(f"http://127.0.0.1:{httpd.server_address[1]}", None, 60)
                    r = wc.run_job(m, "visits", {**wc.JOBS["visits"], "ask": ["write eight files"]})
            finally:
                httpd.shutdown()
                httpd.server_close()
        self.assertIsNone(r["error"])
        a = r["answers"][0]
        self.assertEqual([(x["adds"], x["seconds"] is not None) for x in a["asked"]], [({"goal": "Eight files"}, True)])
        self.assertNotIn("after", a, "the note is up to date")
        self.assertIsNotNone(a["first"])
        self.assertIn("asked while it worked  1, written 1", "\n".join(wc.judge([r])))


if __name__ == "__main__":
    unittest.main()
