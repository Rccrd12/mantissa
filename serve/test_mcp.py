"""serve/test_mcp.py - tools from MCP servers (serve/mcp.py) and the web app's tool loop, against the mock engine and
the fake MCP server in serve/mcp_fake_server.py (no GPU, no pack, no MCP SDK).

    python -m unittest serve.test_mcp -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mcp_script  # noqa: E402
from serve import mcp_fake_server as fake  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpCancelled, McpHub, hub_from_config  # noqa: E402
from serve.server import LANGUAGE_AGAIN, ByteTokenizer, add_timings, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "serve" / "mcp_fake_server.py")
CTX = 8192


def stdio(*args, **extra):
    return {"command": sys.executable, "args": [FAKE, *args], **extra}


def call_script(name, **params):
    """The model's text for one tool call, as Qwen's template asks for it."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"</think>\n\nLet me check.\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class ScriptedEngine(MockEngine):
    """A mock engine with one script per call (the last one repeats): a tool call first, then the answer."""

    def __init__(self, tok, scripts, max_context=CTX, delay_s=0.0):
        super().__init__(tok, list(scripts), max_context=max_context, delay_s=delay_s)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def prompt_text(self, i):
        return bytes(t for t in self.prompts[i] if t < 256).decode("utf-8", "replace")


# ------------------------------------------------------------------------------------------------ the client
class Client(unittest.TestCase):
    """The stdio client against the fake server: start, pagination, calls, errors, crashes, timeouts, the cap."""

    @classmethod
    def setUpClass(cls):
        cls.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        cls.log.close()
        os.environ["FAKE_MCP_LOG"] = cls.log.name
        cls.hub = McpHub({"fake": stdio(), "paged": stdio("--page", "4"), "broken": stdio("--crash-at-start"),
                          "missing": {"command": "strata-no-such-program"}},
                         {"timeout_s": 1.5, "max_result_chars": 1000})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(cls.log.name)

    def test_initialize_and_list_every_page(self):
        s = self.hub.servers["fake"]
        self.assertEqual(s.status, "ready")
        self.assertEqual(s.info["name"], "fake")
        self.assertEqual(s.info["protocol"], "2025-06-18")
        want = [t["name"] for t in fake.TOOLS]
        self.assertEqual([t["name"] for t in s.tools], want)         # 3 pages of 2
        self.assertEqual([t["name"] for t in self.hub.servers["paged"].tools], want)   # 2 pages of 4

    def test_namespaced_openai_tools(self):
        tools = self.hub.openai_tools()
        names = [t["function"]["name"] for t in tools]
        self.assertIn("fake__echo", names)
        self.assertIn("paged__echo", names)
        echo = next(t for t in tools if t["function"]["name"] == "fake__echo")
        self.assertEqual(echo["type"], "function")
        self.assertEqual(echo["function"]["parameters"]["properties"]["text"]["type"], "string")

    def test_a_server_that_fails_is_left_out(self):
        for name, why in (("broken", "missing configuration"), ("missing", "isn't installed on this PC")):
            with self.subTest(name=name):
                s = self.hub.servers[name]
                self.assertEqual(s.status, "failed")
                self.assertIn(why, s.error)
                self.assertFalse([t for t in self.hub.template_tools() if t["name"].startswith(name + "__")])
        st = {s["name"]: s for s in self.hub.status()["servers"]}
        self.assertEqual(st["broken"]["status"], "failed")
        self.assertEqual(st["fake"]["status"], "ready")

    def test_call(self):
        self.hub.routes()
        r = self.hub.call("fake__echo", {"text": "hello wörld"})
        self.assertEqual((r["ok"], r["text"], r["server"], r["tool"]), (True, "hello wörld", "fake", "echo"))
        self.assertEqual(self.hub.call("fake__add", {"a": 2, "b": 40})["text"], "42")

    def test_errors_become_text(self):
        self.hub.routes()
        r = self.hub.call("fake__fail", {})                         # the tool's own error (isError)
        self.assertFalse(r["ok"])
        self.assertEqual(r["text"], "error: it failed on purpose")
        r = self.hub.call("nobody__nothing", {})                    # not a tool at all
        self.assertTrue(r["text"].startswith("error: there is no tool"))
        # a JSON-RPC error from the server
        s = self.hub.servers["fake"]
        with self.assertRaises(Exception) as ctx:
            s.call("no-such-tool", {}, 5)
        self.assertIn("unknown tool", str(ctx.exception))

    def test_timeout(self):
        self.hub.routes()
        t0 = time.monotonic()
        r = self.hub.call("fake__sleep", {"seconds": 5})
        self.assertLess(time.monotonic() - t0, 4)
        self.assertFalse(r["ok"])
        self.assertIn("timed out after 1.5 s", r["text"])
        self.assertEqual(self.hub.call("fake__echo", {"text": "still here"})["text"], "still here")

    def test_truncation(self):
        self.hub.routes()
        r = self.hub.call("fake__big", {"n": 50000})
        self.assertTrue(r["ok"])
        self.assertTrue(r["truncated"])
        self.assertEqual(r["chars"], 50000)
        self.assertTrue(r["text"].startswith("y" * 1000 + "\n\n[... truncated"))
        self.assertIn("50,000 characters", r["text"])
        self.assertLess(len(r["text"]), 1200)

    def test_crash_mid_call_then_restart(self):
        hub = McpHub({"solo": stdio()}, {"timeout_s": 5})
        hub.start(wait=True)
        try:
            hub.routes()
            r = hub.call("solo__die", {})
            self.assertFalse(r["ok"])
            self.assertIn("the server stopped", r["text"])
            self.assertIn("dying on purpose", r["text"])
            self.assertEqual(hub.servers["solo"].status, "stopped")
            self.assertIn("solo__echo", hub.routes())                # its tools stay: the next call restarts it
            self.assertEqual(hub.call("solo__echo", {"text": "back"})["text"], "back")
            self.assertEqual(hub.servers["solo"].status, "ready")
        finally:
            hub.close()

    def test_cancel(self):
        self.hub.routes()
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        t0 = time.monotonic()
        with self.assertRaises(McpCancelled):
            self.hub.call("fake__sleep", {"seconds": 1.2}, cancel)
        self.assertLess(time.monotonic() - t0, 1.0)
        time.sleep(0.3)
        seen = [json.loads(line) for line in Path(self.log.name).read_text().splitlines()]
        self.assertTrue(any("cancelled" in e for e in seen), seen)   # notifications/cancelled reached the server


class HttpClient(unittest.TestCase):
    """Streamable HTTP: JSON answers, an event-stream answer, the session id."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = fake.http_server(0)
        url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/mcp"
        cls.hub = McpHub({"web": {"url": url}, "down": {"url": "http://127.0.0.1:9/mcp"}}, {"timeout_s": 1.5})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_list_and_call(self):
        s = self.hub.servers["web"]
        self.assertEqual(s.status, "ready", s.error)
        self.assertEqual(len(s.tools), len(fake.TOOLS))             # pages, with the session id on each request
        self.assertEqual(s.transport.session, "s-1")
        self.hub.routes()
        self.assertEqual(self.hub.call("web__echo", {"text": "over http"})["text"], "over http")   # event stream
        self.assertEqual(self.hub.call("web__fail", {})["text"], "error: it failed on purpose")

    def test_an_answer_past_the_size_cap_is_an_error(self):
        # an HTTP server's answer is read whole into memory: past MAX_ANSWER_BYTES it is refused, as a JSON body and as
        # an event stream's event, instead of reading without end
        from serve import mcp
        self.hub.routes()
        with mock.patch.object(mcp, "MAX_ANSWER_BYTES", 400):
            r = self.hub.call("web__echo", {"text": "x" * 2000})                   # (tools/call: an event stream)
            self.assertIn("larger than", r["text"])
        with mock.patch.object(mcp, "MAX_ANSWER_BYTES", 40):                       # (initialize: a JSON body)
            t = mcp.HttpTransport("cap", {"url": self.hub.servers["web"].transport.url})
            with self.assertRaisesRegex(mcp.McpError, "larger than"):
                t.request("initialize", {"protocolVersion": mcp.PROTOCOL, "capabilities": {},
                                         "clientInfo": {"name": "test", "version": "1"}}, timeout=5)
        self.assertEqual(self.hub.call("web__echo", {"text": "small"})["text"], "small")

    def test_timeout_and_unreachable(self):
        self.hub.routes()
        r = self.hub.call("web__sleep", {"seconds": 4})
        self.assertIn("timed out", r["text"])
        self.assertEqual(self.hub.servers["down"].status, "failed")
        self.assertIn("could not reach", self.hub.servers["down"].error)


class Config(unittest.TestCase):
    def test_both_spellings_and_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "claude_desktop_config.json")
            Path(path).write_text(json.dumps({"mcpServers": {"b": {"url": "http://x/mcp"}, "a": stdio()}}),
                                  encoding="utf-8")
            hub = hub_from_config({"mcp_servers": {"a": {"command": "old"}},
                                   "mcpServers": {"c": stdio(), "off": {"command": "x", "disabled": True}},
                                   "mcp": {"timeout_s": 5, "max_result_chars": 100, "max_rounds": 3}}, path)
            self.assertEqual(sorted(hub.servers), ["a", "b", "c", "off"])   # "disabled": listed, not started
            self.assertEqual(hub.servers["off"].status, "off")
            self.assertEqual(hub.servers["a"].cfg["command"], sys.executable)   # the file wins a name clash
            self.assertEqual(hub.servers["b"].kind, "http")
            self.assertEqual((hub.settings["timeout_s"], hub.settings["max_result_chars"], hub.settings["max_rounds"]),
                             (5.0, 100, 3))
        self.assertIsNone(hub_from_config({}))
        self.assertEqual(McpHub({}).settings["max_result_chars"], 20000)
        self.assertIsNone(McpHub({}).settings["max_rounds"])          # no limit on rounds of tools unless one is set

    def test_bad_entries_stop_the_start(self):
        for cfg in ({"mcp_servers": {"x": {}}}, {"mcp_servers": {"x": {"command": "a", "args": "b"}}},
                    {"mcp_servers": ["x"]}, {"mcpServers": {"x": {"url": "http://a", "type": "sse"}}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"timeout_s": 0}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"max_rounds": 1.5}}):
            with self.subTest(cfg=cfg), self.assertRaises(SystemExit):
                hub_from_config(cfg)
        with self.assertRaises(SystemExit):
            hub_from_config({}, os.path.join(tempfile.gettempdir(), "strata-no-such-mcp.json"))


# ------------------------------------------------------------------------------------------------ the tool loop
class ToolLoop(unittest.TestCase):
    """The web app's chat (`"strata_mcp": true`): the model calls an MCP tool, the server runs it and the model
    answers with its result; plain API requests never see the MCP tools."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.hub = McpHub({"fake": stdio(), "broken": stdio("--crash-at-start")},
                          {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(self.log.name)

    def start(self, *scripts, delay_s=0.0, max_context=CTX):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts), max_context=max_context, delay_s=delay_s)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body, headers=None, stream=True):
        body = {"model": "m", "messages": [{"role": "user", "content": "check it"}], "stream": stream, **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                text = r.read().decode()
                return r.status, text
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    @staticmethod
    def chunks(text):
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]

    def test_tool_call_then_answer(self):
        self.start(call_script("fake__echo", text="hello from the tool"), "</think>\n\nThe tool said hello.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start", "call", "result"])
        self.assertEqual(mcp[1]["arguments"], {"text": "hello from the tool"})
        self.assertEqual((mcp[1]["server"], mcp[1]["tool"]), ("fake", "echo"))
        self.assertEqual((mcp[2]["ok"], mcp[2]["text"]), (True, "hello from the tool"))
        self.assertEqual(len({m["id"] for m in mcp}), 1)
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in cs)
        self.assertEqual(content, "Let me check.The tool said hello.")
        self.assertFalse([c for c in cs if c["choices"][0]["delta"].get("tool_calls")])   # nothing for the client to run
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(self.engine.prompts), 2)
        first, second = self.engine.prompt_text(0), self.engine.prompt_text(1)
        self.assertIn('"name": "fake__echo"', first)                 # the MCP tools are in the prompt
        self.assertNotIn("broken__", first)                          # the server that failed is left out
        self.assertIn("<function=fake__echo>\n<parameter=text>\nhello from the tool\n</parameter>", second)
        self.assertIn("<tool_response>\nhello from the tool" + LANGUAGE_AGAIN + "\n</tool_response>", second)
        self.assertEqual(cs[-1]["usage"]["prompt_tokens"], len(self.engine.prompts[1]))

    def test_usage_counts_every_round(self):
        # the answer's reasoning tokens are all its rounds', not the last one's
        self.start(call_script("fake__echo", text="x").replace("</think>", "Ragiono a lungo.</think>", 1),
                   "Ancora.</think>\n\nFatto.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        usage = self.chunks(text)[-1]["usage"]
        end = len("</think>")                      # (a byte a token, the closing tag counted with the thinking)
        self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"],
                         len("Ragiono a lungo.") + end + len("Ancora.") + end)

    def test_timings_add_up(self):
        a = {"cache_n": 0, "prompt_n": 100, "prompt_ms": 1000.0, "predicted_n": 50, "predicted_ms": 5000.0,
             "predicted_per_second": 10.0}
        b = {"cache_n": 90, "prompt_n": 20, "prompt_ms": 500.0, "predicted_n": 30, "predicted_ms": 1000.0,
             "predicted_per_second": 30.0}
        t = add_timings(add_timings(None, a), b)
        self.assertEqual((t["prompt_n"], t["predicted_n"], t["cache_n"]), (120, 80, 90))
        self.assertEqual((t["prompt_ms"], t["predicted_ms"]), (1500.0, 6000.0))
        self.assertAlmostEqual(t["predicted_per_second"], 13.3)   # 80 tokens in 6 s of writing
        self.assertAlmostEqual(t["prompt_per_second"], 80.0)
        self.assertIs(add_timings(a, None), a)

    def test_non_stream(self):
        self.start(call_script("fake__add", a=2, b=3), "</think>\n\n5.")
        code, text = self.post({"strata_mcp": True}, stream=False)
        self.assertEqual(code, 200, text)
        msg = json.loads(text)["choices"][0]["message"]
        self.assertEqual(msg["content"], "Let me check.5.")
        self.assertEqual(msg["strata_mcp"][-1]["text"], "5")

    def test_plain_requests_get_no_mcp_tools(self):
        self.start(call_script("fake__echo", text="x"), "</think>\n\nnever")
        code, text = self.post({})
        self.assertEqual(code, 200, text)
        self.assertNotIn("fake__echo", self.engine.prompt_text(0))
        cs = self.chunks(text)
        self.assertFalse([c for c in cs if "strata_mcp" in c])
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "tool_calls")   # returned to the client as always
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn('"call"', Path(self.log.name).read_text())    # nothing ran
        for req in ({"strata_mcp": "yes"}, {"strata_mcp": 1}):         # only a real true opts in
            self.post(req)
            self.assertNotIn("fake__echo", self.engine.prompt_text(-1))

    def test_own_tools_still_go_to_the_client(self):
        own = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
            "q": {"type": "string"}}}}}]
        self.start(call_script("lookup", q="x"), "</think>\n\nnever")
        code, text = self.post({"strata_mcp": True, "tools": own})
        cs = self.chunks(text)
        calls = [tc for c in cs for tc in c["choices"][0]["delta"].get("tool_calls") or []]
        self.assertEqual(calls[0]["function"]["name"], "lookup")
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn('"name": "lookup"', self.engine.prompt_text(0))
        self.assertIn('"name": "fake__echo"', self.engine.prompt_text(0))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_tool_error_is_a_result(self):
        self.start(call_script("fake__fail"), "</think>\n\nIt failed.")
        code, text = self.post({"strata_mcp": True})
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual((mcp[-1]["ok"], mcp[-1]["text"]), (False, "error: it failed on purpose"))
        self.assertIn("<tool_response>\nerror: it failed on purpose" + LANGUAGE_AGAIN + "\n</tool_response>", self.engine.prompt_text(1))
        self.assertEqual(self.chunks(text)[-1]["choices"][0]["finish_reason"], "stop")

    def test_truncated_for_the_model(self):
        self.start(call_script("fake__big", n=3000), "</think>\n\nLong.")
        self.post({"strata_mcp": True})
        second = self.engine.prompt_text(1)
        self.assertIn("y" * 500 + "\n\n[... truncated: the tool returned 3,000 characters", second)
        self.assertNotIn("y" * 501, second)

    def test_no_limit_by_default(self):
        self.hub.settings["max_rounds"] = None
        self.start(*[call_script("fake__echo", text=f"step {k}") for k in range(30)], "</think>\n\nDone.",
                   max_context=4 * CTX)                                 # (30 rounds of bytes: more than 8K)
        code, text = self.post({"strata_mcp": True})
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual(sum(m["event"] == "call" for m in mcp), 30)    # past the old 25: every round runs
        self.assertFalse([m for m in mcp if m["event"] == "limit"])
        self.assertIn("Done.", "".join(c["choices"][0]["delta"].get("content") or "" for c in self.chunks(text)
                                       if c.get("choices")))

    def test_max_rounds(self):
        self.start(call_script("fake__echo", text="again"))          # the model never stops calling
        code, text = self.post({"strata_mcp": True})
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual(len(self.engine.prompts), 3)                # 2 rounds of tools, then the limit
        self.assertEqual(sum(m["event"] == "call" for m in mcp), 2)
        self.assertIn({"event": "limit", "max_rounds": 2}, mcp)
        self.assertTrue(mcp[-1].get("skipped"))
        self.assertEqual(self.chunks(text)[-1]["choices"][0]["finish_reason"], "stop")

    def test_stop_during_a_tool(self):
        """Closing the connection while a slow tool runs stops the tool (notifications/cancelled) and the loop."""
        self.start(call_script("fake__sleep", seconds=8), "</think>\n\nnever")
        body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True, "strata_mcp": True}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30)
        for raw in r:
            if b'"event": "call"' in raw:
                break
        r.close()                                                    # the web app's Stop aborts the fetch
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6 and "cancelled" not in Path(self.log.name).read_text():
            time.sleep(0.1)
        self.assertIn("cancelled", Path(self.log.name).read_text())
        self.assertLess(time.monotonic() - t0, 6)
        time.sleep(0.5)
        self.assertEqual(len(self.engine.prompts), 1)                # no second round
        self.assertFalse(self.svc.status["busy"])

    def test_only_from_the_app_s_own_page(self):
        self.start("</think>\n\nhi")
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
            headers={"Content-Type": "text/plain"})                  # a cross-site "simple" request
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 415)
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(self.engine.prompts, [])
        host = self.base.split("://", 1)[1]
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://" + host})
        self.assertEqual(code, 200)

    def test_get_mcp(self):
        self.start("</think>\n\nhi")
        with urllib.request.urlopen(self.base + "/mcp", timeout=10) as r:
            st = json.loads(r.read())
        servers = {s["name"]: s for s in st["servers"]}
        self.assertEqual(servers["fake"]["status"], "ready")
        self.assertEqual(servers["fake"]["transport"], "stdio")
        self.assertIn("fake__echo", [t["name"] for t in servers["fake"]["tools"]])
        self.assertEqual(servers["broken"]["status"], "failed")
        self.assertIn("missing configuration", servers["broken"]["error"])
        self.assertEqual(st["tools"], len(fake.TOOLS))
        self.assertEqual(st["settings"]["max_rounds"], 2)
        self.svc.api_key = "k"
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + "/mcp", timeout=10)
        self.svc.api_key = ""


# ------------------------------------------------------------------------------------------------ Settings > Tools
class AppEdits(unittest.TestCase):
    """Servers added, changed, turned off and removed in the app: kept in its file, the run config's left as they are."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "mcp.json")
        self.hub = hub_from_config({"mcpServers": {"cfg": stdio()}}, None, self.path)
        self.hub.start(wait=True)

    def tearDown(self):
        self.hub.close()
        self.dir.cleanup()

    def saved(self):
        return json.loads(Path(self.path).read_text(encoding="utf-8"))["mcpServers"]

    def test_add_edit_remove(self):
        self.hub.put("mine", stdio(env={"TOKEN": "secret"}))
        self.hub.wait(None)
        self.assertEqual(self.hub.servers["mine"].status, "ready")
        self.assertEqual(self.saved()["mine"]["env"], {"TOKEN": "secret"})
        self.assertIn("mine__echo", self.hub.routes())
        with self.assertRaises(ValueError):
            self.hub.put("mine", stdio())                       # the name is taken
        with self.assertRaises(ValueError):
            self.hub.put("x", {"command": ""})
        st = {s["name"]: s for s in self.hub.status()["servers"]}
        self.assertEqual(st["mine"]["config"]["env"], {"TOKEN": None})       # not for others than this PC
        self.assertEqual(st["mine"]["source"], "app")
        self.assertEqual(st["cfg"]["source"], "config")
        self.hub.put("renamed", stdio(), old="mine")
        self.hub.wait(None)
        self.assertEqual(sorted(self.saved()), ["renamed"])
        self.assertNotIn("mine", self.hub.servers)
        self.hub.remove("renamed")
        self.assertEqual(self.saved(), {})
        with self.assertRaises(ValueError):
            self.hub.remove("cfg")                              # in the run config: off, not removed

    def test_switches(self):
        self.hub.set_tool("cfg", "echo", False)
        self.assertNotIn("cfg__echo", self.hub.routes())
        self.assertIn("cfg__add", self.hub.routes())
        self.assertEqual(self.saved()["cfg"]["disabledTools"], ["echo"])    # the run config's, copied to the app's
        self.hub.set_enabled("cfg", False)
        time.sleep(0.5)
        self.assertEqual(self.hub.servers["cfg"].status, "off")
        self.assertEqual(self.hub.routes(), {})
        self.hub.set_enabled("cfg", True)
        self.hub.wait(None)
        self.assertEqual(self.hub.servers["cfg"].status, "ready")
        self.assertNotIn("cfg__echo", self.hub.routes())
        self.hub.remove("cfg")                                  # back to the run config's entry
        self.hub.wait(None)
        self.assertEqual(self.hub.servers["cfg"].source, "config")
        self.assertIn("cfg__echo", self.hub.routes())
        again = hub_from_config({}, None, self.path)            # the file is read at the next start
        self.assertEqual(list(again.servers), [])

    def test_import(self):
        names = self.hub.import_json(json.dumps({"mcpServers": {"a": stdio(), "b": {"url": "http://127.0.0.1:9/mcp"}}}))
        self.assertEqual(names, ["a", "b"])
        self.assertEqual(self.hub.import_json(json.dumps(stdio()), "one"), ["one"])
        for bad in ("{", "[]", json.dumps(stdio()), json.dumps({"x": {"url": "ftp://a"}})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.hub.import_json(bad)
        self.hub.wait(None)
        self.assertEqual(sorted(self.saved()), ["a", "b", "one"])
        again = hub_from_config({}, None, self.path)
        self.assertEqual(sorted(again.servers), ["a", "b", "one"])

    def test_over_http(self):
        tok = ByteTokenizer()
        svc = Service(ScriptedEngine(tok, ["</think>\n\nhi"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.mcp = self.hub
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(body, ctype="application/json"):
            req = urllib.request.Request(base + "/api/mcp", data=json.dumps(body).encode(), headers={"Content-Type": ctype})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read() or b"{}")
        try:
            code, st = post({"add": True, "name": "web", "entry": stdio(env={"K": "v"})})
            self.assertEqual(code, 200, st)
            self.assertEqual({s["name"]: s for s in st["servers"]}["web"]["config"]["env"], {"K": "v"})   # this PC
            self.assertEqual(post({"add": True, "name": "", "entry": stdio()})[0], 400)
            self.assertEqual(post({"remove": "web"}, "text/plain")[0], 415)
            self.assertEqual(post({"tool": "cfg", "name": "echo", "on": False})[0], 200)
            self.assertEqual(post({"restart": "cfg"})[0], 200)
            code, st = post({"remove": "web"})
            self.assertEqual([s["name"] for s in st["servers"]], ["cfg"])
        finally:
            httpd.shutdown()
            httpd.server_close()


# ------------------------------------------------------------------------------------------------ files picked
class Picked(unittest.TestCase):
    """A file or folder given as the command: a server script runs with its interpreter, a plain script or Lumo's
    tool.json becomes one tool (serve/mcp_script.py), and what can't start says so plainly."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def hub(self, cfg):
        hub = McpHub({"x": cfg}, {"timeout_s": 10})
        hub.start(wait=True)
        self.addCleanup(hub.close)
        return hub.servers["x"]

    def test_a_server_script_and_its_folder(self):
        srv = self.d / "srv"
        srv.mkdir()
        (srv / "server.py").write_text("# from mcp.server import FastMCP\n" + Path(FAKE).read_text(encoding="utf-8"),
                                       encoding="utf-8")
        (srv / "helper.py").write_text("x = 1\n", encoding="utf-8")
        for given in (srv / "server.py", srv):
            with self.subTest(given=given.name):
                argv, cwd = mcp_script.plan(str(given), [], None)
                self.assertEqual(argv[-1], str((srv / "server.py").resolve()))
                self.assertEqual(cwd, str(srv.resolve()))

    def test_a_folder_with_several_scripts_asks(self):
        for n in ("a.py", "b.py"):
            (self.d / n).write_text("print(1)\n", encoding="utf-8")
        with self.assertRaises(mcp_script.PlanError) as ctx:
            mcp_script.plan(str(self.d), [], None)
        self.assertIn("several scripts", str(ctx.exception))

    def test_lumo_tool_json(self):
        (self.d / "t.py").write_text(
            "import json, os, sys\nargs = json.loads(os.environ['LUMO_TOOL_INPUT'])\n"
            "print('disk', args.get('tool', '-'))\nsys.exit(3 if args.get('tool') == 'bad' else 0)\n", encoding="utf-8")
        (self.d / "tool.json").write_text(json.dumps({"name": "easy", "description": "Disk info.", "entry": "t.py",
                                                      "params": [{"name": "tool", "type": "string", "required": False}]}),
                                          encoding="utf-8")
        s = self.hub({"command": str(self.d / "t.py")})          # the script alone: its tool.json still describes it
        self.assertEqual([t["name"] for t in s.tools], ["easy"])
        s = self.hub({"command": str(self.d)})                   # the folder, as Riccardo first tried
        self.assertEqual(s.status, "ready", s.error)
        self.assertEqual([t["name"] for t in s.tools], ["easy"])
        self.assertIn("tool", s.tools[0]["inputSchema"]["properties"])
        r = s.call("easy", {"tool": "apps"}, 10)
        self.assertEqual(mcp_script_text(r), "disk apps")
        self.assertFalse(r.get("isError"))
        self.assertTrue(s.call("easy", {"tool": "bad"}, 10)["isError"])

    def test_a_plain_script(self):
        (self.d / "hello.py").write_text('"""Says hello."""\nimport json, sys\n'
                                         'print("hello", json.load(sys.stdin)["input"])\n', encoding="utf-8")
        s = self.hub({"command": str(self.d / "hello.py")})
        self.assertEqual(s.status, "ready", s.error)
        self.assertEqual((s.tools[0]["name"], s.tools[0]["description"]), ("hello", "Says hello."))
        self.assertEqual(mcp_script_text(s.call("hello", {"input": "you"}, 10)), "hello you")

    def test_plain_errors(self):
        (self.d / "notes.txt").write_text("x", encoding="utf-8")
        for command, want in ((str(self.d / "nope.py"), "doesn't exist"), ("no-such-program-xyz", "isn't installed"),
                              (str(self.d / "notes.txt"), "not a program")):
            with self.subTest(command=command):
                s = self.hub({"command": command})
                self.assertEqual(s.status, "failed")
                self.assertIn(want, s.error)
                self.assertNotIn("WinError", s.error)
        self.assertIn("isn't a program Windows can start",
                      mcp_script.friendly("C:\\x\\a.py", OSError(8, "Exec format error")))

    def test_a_missing_python_package_is_named(self):
        (self.d / "srv.py").write_text("import nosuchpkg_xyz\n", encoding="utf-8")
        s = self.hub({"command": sys.executable, "args": [str(self.d / "srv.py")]})
        self.assertEqual(s.status, "failed")
        self.assertIn("pip install nosuchpkg_xyz", s.error)


def mcp_script_text(result):
    return "\n".join(b.get("text", "") for b in result.get("content") or [])


class NoServers(unittest.TestCase):
    def test_opt_in_without_servers_is_a_plain_chat(self):
        tok = ByteTokenizer()
        svc = Service(ScriptedEngine(tok, ["</think>\n\nhi"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            with urllib.request.urlopen(base + "/mcp", timeout=10) as r:
                self.assertEqual(json.loads(r.read()), {"servers": [], "tools": 0})
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(
                {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "hi")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
