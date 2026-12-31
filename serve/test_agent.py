"""serve/agent.py: the chat's permissions, the plan and the guards, alone and in the server's tool loop."""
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

from serve import agent as A  # noqa: E402
from serve import workspace as W  # noqa: E402


class Words(unittest.TestCase):
    def test_change_asked_and_claimed(self):
        self.assertTrue(A.asks_change("Fix the failing tests"))
        self.assertTrue(A.asks_change("correggi il bug"))
        self.assertFalse(A.asks_change("Non modificare niente, spiegami il codice"))
        self.assertTrue(A.claims_change("I fixed the parser and updated the test."))
        self.assertTrue(A.claims_change("Ho corretto il bug, non ho modificato i test"))
        self.assertFalse(A.claims_change("Non ho modificato nulla."))
        self.assertFalse(A.claims_change("I haven't changed anything."))
        self.assertTrue(A.claims_done("All tests pass now."))

    def test_announces(self):
        self.assertTrue(A.announces("Let me read the file first."))
        self.assertTrue(A.announces("Ora leggo il file."))
        self.assertFalse(A.announces("Let me know if you need more."))
        self.assertFalse(A.announces("The bug is in parseDay. " * 20))

    def test_written_call(self):
        names = ["workspace_read", "update_plan"]
        self.assertEqual(A.written_call("[[workspace_read path=a.txt]]", names), "workspace_read")
        self.assertEqual(A.written_call('{"name": "workspace_read", "arguments": {}}', names), "workspace_read")
        self.assertEqual(A.written_call("call:update_plan{plan:[]}", names), "update_plan")
        self.assertIsNone(A.written_call("I read workspace_read's output", names))


class Plans(unittest.TestCase):
    def test_from_input(self):
        p = A.plan_from_input({"plan": [{"step": "Read", "status": "done"}, {"step": "Fix", "status": "doing"},
                                         {"text": "Test"}]})
        self.assertEqual([s["status"] for s in p], ["completed", "in_progress", "pending"])
        self.assertEqual(A.plan_from_input('{"plan": "[{\\"step\\": \\"A\\", \\"status\\": \\"pending\\"}]"}')[0]["step"], "A")
        self.assertIsNone(A.plan_from_input({"plan": []}))

    def test_from_list(self):
        p = A.plan_from_list("Here is the plan:\n1. Run the tests\n2. **Read** the parser\n3. Fix it\n\nThen I'll go.")
        self.assertEqual([s["step"] for s in p], ["Run the tests", "Read the parser", "Fix it"])
        self.assertEqual(p[0]["status"], "in_progress")
        self.assertIsNone(A.plan_from_list("1. Only one"))
        self.assertIsNone(A.plan_from_list("```\n1. a\n2. b\n```"))

    def test_notes_say_mantissa(self):
        p = A.plan_from_input({"plan": [{"step": "a", "status": "completed"}, {"step": "b", "status": "in_progress"}]})
        for note in (A.reminder_note(p, 2), A.end_note(p), A.list_note(p), A.ask_note(), A.turn_note(p)):
            self.assertIn("Mantissa", note)
            self.assertNotIn("Lumo", note)


class Turn(unittest.TestCase):
    NAMES = list(W.NAMES) + [W.RUN, A.PLAN]

    def test_plan_rules(self):
        a = A.Agent("ask", "fix the tests", None, self.NAMES)
        # a list said before the first tools becomes the plan
        note = a.after_round("1. Run the tests\n2. Fix the parser", [(W.RUN, {"command": "npm test"})], ["2 failed"])
        self.assertIn("now shown to the user as your plan", note)
        self.assertEqual(a.plan[0]["status"], "in_progress")
        self.assertIsNone(a.after_round("", [(W.READ, {"path": "a"})], ["x"]))
        self.assertIn("haven't updated it for 2 rounds", a.after_round("", [(W.READ, {"path": "b"})], ["y"]))
        self.assertIsNone(a.after_round("", [(W.READ, {"path": "c"})], ["z"]), "reminded once")
        fix = a.after_answer("Done, the parser is fixed.")
        self.assertIsNotNone(fix)

    def test_a_plan_is_asked_for(self):
        a = A.Agent("ask", "fix the tests", None, self.NAMES)
        self.assertIsNone(a.after_round("", [(W.EDIT, {})], ["ok"]))
        self.assertIn("Call update_plan now", a.after_round("", [(W.EDIT, {})], ["ok"]))

    def test_corrections_once_each(self):
        a = A.Agent("ask", "fix the bug in date.ts", None, self.NAMES)
        self.assertEqual(a.after_answer("Let me read the file first.")[0], "stopped")
        self.assertIsNone(a.after_answer("Let me read the file first."))
        b = A.Agent("ask", "fix the bug in date.ts", None, self.NAMES)
        b.after_round("", [(W.COPY, {"path": "x"})], ["copied"])
        kind, note, keep = b.after_answer("I fixed the bug in date.ts.")
        self.assertEqual(kind, "said_done")
        self.assertTrue(keep)
        c = A.Agent("ask", "fix the tests", None, self.NAMES)
        c.after_round("", [(W.EDIT, {})], ["ok"])
        self.assertIn("didn't run them", c.after_answer("Fixed: all tests pass now.")[1])
        d = A.Agent("ask", "explain", None, self.NAMES)
        self.assertEqual(d.after_answer('{"name": "workspace_read", "arguments": {"path": "a"}}')[0], "written")
        e = A.Agent("ask", "what is in it", None, self.NAMES)
        e.after_round("", [(W.READ, {})], ["x"])
        self.assertEqual(e.after_answer("")[0], "silent")
        self.assertIsNone(A.Agent("ask", "hi", None, []).after_answer("Let me think."), "no tools: nothing to fix")

    def test_a_question_to_the_user_ends_the_answer(self):
        ask = "Let me check one thing first.\n\n```mantissa-ask\n? Which one?\n- A name: short\n- A number\n```"
        a = A.Agent("ask", "fix the bug in date.ts", None, self.NAMES)
        a.after_round("", [(W.COPY, {"path": "x"})], ["copied"])
        self.assertIsNone(a.after_answer(ask), "it waits for the choice")
        self.assertEqual(a.after_answer("Let me check one thing first.")[0], "stopped")
        b = A.Agent("ask", "what is in it\n\n(About your question above, still open:\nChange it?)", None, self.NAMES)
        self.assertEqual(b.query, "what is in it")     # (the page's own words ask for nothing)

    def test_stuck(self):
        a = A.Agent("ask", "", None, self.NAMES)
        self.assertFalse(a.repeat(W.READ, {"path": "a"}, "x"))
        self.assertFalse(a.repeat(W.READ, {"path": "a"}, "x"))
        self.assertTrue(a.repeat(W.READ, {"path": "a"}, "x"))
        self.assertFalse(a.repeat(W.READ, {"path": "a"}, "x"), "said once")


class PastedText(unittest.TestCase):
    """The words of an attached file or a long paste are not the user's request (GLM summed up a diary with "cancello",
    a gate, twice: asked to go on as if it had to delete something)."""
    TOOLS = ["workspace_copy", "workspace_read", "workspace_write", "workspace_edit"]

    def turn(self, query):
        a = A.Agent("ask", query, None, self.TOOLS)
        a.after_round("", [("workspace_copy", {"path": "C:\\x.txt"})], ["error: C:\\x.txt doesn't exist."])
        return a.after_answer("Il diario racconta la vita di un quartiere.")

    def test_a_paste_with_a_change_word(self):
        paste = "File: Pasted text.txt\n```\nIl custode chiude il cancello.\n\nPoi scrive.\n```"
        self.assertIsNone(self.turn("Riassumi questo diario.\n\n" + paste))
        self.assertIsNone(self.turn(paste))
        self.assertIsNone(self.turn("Riassumi.\n\n" + paste + "\n\n" + paste.replace("```", "````")))

    def test_the_user_s_own_words_still_count(self):
        paste = "File: a.txt\n```\nciao\n```"
        self.assertEqual(self.turn("Correggi il testo.\n\n" + paste)[0], "stopped")
        self.assertEqual(self.turn(paste + "\n\nCorreggi il testo.")[0], "stopped")


class ChatToolsPermissions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.spaces = W.Workspaces(Path(self.tmp.name) / "ws")

    def tearDown(self):
        self.tmp.cleanup()

    def test_plan_tool(self):
        box = W.ChatTools(None, self.spaces, "p1", True, agent=A.Agent("ask", "", None, [A.PLAN]))
        self.assertIn(A.PLAN, box.routes())
        r = box.call(A.PLAN, {"plan": [{"step": "a", "status": "in_progress"}]})
        self.assertTrue(r["ok"])
        self.assertEqual(r["plan"], [{"step": "a", "status": "in_progress"}])
        self.assertFalse(box.call(A.PLAN, {"plan": []})["ok"])

    def test_mcp_cards(self):
        import threading

        class Hub:
            settings = {"max_rounds": 8}

            def routes(self):
                return {"gh__search": (type("S", (), {"name": "gh"}), "search"),
                        "gh__create_issue": (type("S", (), {"name": "gh"}), "create_issue")}

            def read_only(self, name):
                return name == "gh__search"

            def call(self, name, arguments, cancel=None):
                return {"ok": True, "text": name, "chars": len(name), "truncated": False, "ms": 0}
        chat = W.ChatTools(Hub(), self.spaces, "m1", True, mode="chat")
        self.assertEqual(set(n for n in chat.routes() if n.startswith("gh")), {"gh__search"})
        ask = W.ChatTools(Hub(), self.spaces, "m1", True, mode="ask")
        self.assertTrue(ask.call("gh__search", {})["ok"])                  # reads: no card
        ask.begin("k1")
        out = {}
        t = threading.Thread(target=lambda: out.update(ask.call("gh__create_issue", {"title": "x"})))
        t.start()
        for _ in range(100):
            if ask.asking:
                break
            threading.Event().wait(0.02)
        self.assertEqual(ask.asking["tool"], "create_issue")
        W.ASKS.answer("m1", "k1", "chat")
        t.join(5)
        self.assertTrue(out["ok"])
        self.assertTrue(ask.call("gh__create_issue", {})["ok"], "allowed for this chat: no second card")
        run = W.ChatTools(Hub(), self.spaces, "m2", True, mode="run")
        self.assertTrue(run.call("gh__create_issue", {})["ok"])
        app = W.ChatTools(Hub(), self.spaces, "m3", True, mode="ask", asks_tools=False)   # an app sending no permissions
        self.assertTrue(app.call("gh__create_issue", {})["ok"])
        W.ASKS.tools_allowed.clear()


class ServerLoop(unittest.TestCase):
    """The tool loop with the scripted engine: the plan reaches the page, a change said but not made is sent back
    once, and Chat offers no tool that changes a copy."""

    def start(self, scripts):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service, serve
        from serve.test_mcp import ScriptedEngine
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, scripts, max_context=16384)   # (byte tokens: the tools' prompt is long)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).resolve().parents[1] / "serve/chat_template.jinja"))
        self.svc.workspaces = W.Workspaces(Path(self.tmp.name) / "workspaces")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def ask(self, text, **extra):
        import urllib.request
        body = {"model": "m", "stream": True, "strata_files": True, "strata_chat": "chat-a",
                "messages": [{"role": "user", "content": text}], **extra}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out = r.read().decode()
        events, content = [], ""
        for line in out.splitlines():
            if not line.startswith("data: {"):
                continue
            j = json.loads(line[6:])
            if "strata_mcp" in j:
                events.append(j["strata_mcp"])
            for c in j.get("choices") or []:
                content += (c.get("delta") or {}).get("content") or ""
        return events, content

    def test_plan_and_a_change_said_not_made(self):
        from serve.test_mcp import call_script
        plan = json.dumps([{"step": "Read it", "status": "in_progress"}, {"step": "Fix it", "status": "pending"}])
        self.start([call_script(A.PLAN, plan=plan), "</think>\n\nI fixed the file.", "</think>\n\nIt wasn't done."])
        events, content = self.ask("fix my notes")
        plans = [e for e in events if e.get("event") == "result" and e.get("plan")]
        self.assertEqual(plans[0]["plan"][0]["step"], "Read it")
        guards = [e for e in events if e.get("event") == "guard"]
        self.assertEqual([g["kind"] for g in guards], ["said_done"], events)
        self.assertIn("It wasn't done.", content)
        self.assertIn("(Mantissa: you said a file was changed", self.engine.prompt_text(2))
        self.assertIn('"name": "update_plan"', self.engine.prompt_text(0))

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_the_next_question_reads_as_the_model_did(self):
        """The real page's questions against this server, in Node.  The notes the model gets on the way - the plan's
        reminder, the same call again, an answer sent back, the open plan under the question - go back with the chat
        where it read them: the next prompt parts from the last one only at the plan's check, after the answer."""
        from serve.test_dashboard import PAGE_STUBS
        from serve.test_mcp import call_script
        plan = json.dumps([{"step": "Read it", "status": "in_progress"}, {"step": "Tell", "status": "pending"}])

        def ls(path):
            return call_script(W.LIST, path=path)
        self.start([call_script(A.PLAN, plan=plan), ls(""), ls(""), ls(""), "</think>\n\nLet me read the file.", ls("a"),
                    "</think>\n\nHere it is.", "</think>\n\nOK",
                    ls("b"), "</think>\n\nSecond.", "</think>\n\nOK", "</think>\n\nThird."])
        self.engine.max_context = 65536
        page = Path(self.tmp.name) / "page.mjs"
        page.write_text(PAGE_STUBS + """
document.getElementById = () => null;
globalThis.requestAnimationFrame = (f) => setTimeout(f, 0);
const get = globalThis.fetch;
globalThis.fetch = (u, o) => get(new URL(u, process.argv[3] + "/"), o);
const ch = await import(web + "/chats.js");
st.S.health = await (await fetch("health")).json();
const chat = {id: "chat-a", title: "t", named: true, system: "", messages: []};
st.S.chats = [chat];
st.S.current = chat;
for (const text of ["look at my notes", "go on", "and now?"]) {
  chat.messages.push({id: "q" + chat.messages.length, role: "user", text, images: [], files: [], time: Date.now()});
  await ch.answer();
}
console.log(JSON.stringify(chat.messages.map((m) => m.error || m.text)));
process.exit(0);
""", encoding="utf-8")
        web = Path(__file__).resolve().parent / "web"
        r = subprocess.run(["node", str(page), web.as_uri(), self.base], capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        said = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(said[1].endswith("Here it is."), said)
        self.assertEqual((said[3].split("\n\n")[-1], said[5]), ("Second.", "Third."))
        prompts = [self.engine.prompt_text(i) for i in range(len(self.engine.prompts))]
        self.assertEqual(len(prompts), 12)
        for note in ("haven't updated it for 2 rounds", A.stuck_note(), "you said what you would do next"):
            self.assertIn(note, prompts[6])
            self.assertIn(note, prompts[8])
        self.assertIn("(Mantissa's note, not shown to the user: your plan", prompts[8])
        for last, following, answer in ((7, 8, "Here it is."), (10, 11, "Second.")):   # (`last`: the plan's check)
            same = os.path.commonprefix([prompts[last], prompts[following]])
            self.assertIn(answer, same)
            self.assertTrue(prompts[last][len(same):].startswith("(Mantissa: you answered, but your plan"),
                            prompts[last][len(same):][:300])

    def test_chat_offers_no_change(self):
        self.start(["</think>\n\nHere is what it does."])
        self.ask("explain my notes", strata_permissions="chat")
        first = self.engine.prompt_text(0)
        self.assertIn('"name": "workspace_read"', first)
        self.assertNotIn('"name": "workspace_write"', first)
        self.assertIn("Permissions in this chat: Chat", first)


if __name__ == "__main__":
    unittest.main()
