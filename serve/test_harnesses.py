"""Coding harnesses on Mantissa's APIs: the requests Claude Code (/v1/messages), OpenCode and Qwen Code (/v1/chat/
completions) and Codex CLI (/v1/responses) send, in the shapes those clients sent to a running server in December 2026,
go through a whole agent turn - the model calls a tool, the harness sends its result back, the model answers - with
the call's arguments as the tool's schema asks.  And what those harnesses rely on besides: a parameter whose schema
admits a string and null (Pydantic's optional field, MCP servers) stays a string, Claude Code's words for a full
context ("prompt is too long: N tokens > M maximum", which it answers by compacting), Anthropic's token count, and
parallel_tool_calls false / disable_parallel_tool_use.
    python -m unittest serve.test_harnesses"""
from __future__ import annotations

import json
import re
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, OutputParser, parse_tool_call  # noqa: E402
from serve.server import IM_END, ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DONE = "Done: it printed hello."


def qwen_call(name: str, **args) -> str:
    """A call as Qwen4 writes it."""
    return ("<tool_call>\n<function=" + name + ">\n" +
            "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items()) + "</function>\n</tool_call>")


class AgentEngine(MockEngine):
    """Answers like a model in an agent loop: the scripted call(s) while the last turn is the user's, and DONE once a
    tool's result is the last thing in the prompt."""

    def __init__(self, tok, calls: str):
        super().__init__(tok, "x", max_context=65536)
        self.calls = calls

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        prompt = self.tok.decode(ids)
        last_turn = prompt.rsplit("<|im_start|>", 2)[-2]
        text = (f"The result is back.</think>\n\n{DONE}" if "<tool_response>" in last_turn else
                "I need to run it.</think>\n\nLet me check.\n\n" + self.calls)
        self.scripts = [self.tok.encode(text, parse_special=True) + self.tok.encode(IM_END, parse_special=True)]
        self.script = self.scripts[0]
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Harness(unittest.TestCase):
    """A server whose model calls the tool each test scripts."""
    calls = qwen_call("Bash", command="echo hello")

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = AgentEngine(cls.tok, cls.calls)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body, headers=None, raw=False):
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                data = resp.read().decode()
                return resp.status, (data if raw else json.loads(data))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def sse(self, path, body, headers=None) -> list[tuple[str | None, dict]]:
        """A streamed answer's events: (the SSE event name or None, its data)."""
        code, text = self.post(path, body, headers, raw=True)
        self.assertEqual(code, 200, text)
        out, name = [], None
        for line in text.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: {"):
                out.append((name, json.loads(line[6:])))
                name = None
        return out

    def last_prompt(self) -> str:
        return self.tok.decode(self.engine.last_prompt)


# ------------------------------------------------------------------------------------------------ Claude Code
CC_HEADERS = {"anthropic-version": "2023-06-01", "x-api-key": "sk-anything", "x-app": "cli",
              "anthropic-beta": "claude-code-20250219,interleaved-thinking-2025-05-14,context-management-2025-06-27,"
                                "advanced-tool-use-2025-11-20,effort-2025-11-24",
              "User-Agent": "claude-cli/2.1.346 (external, cli)"}
CC_TOOLS = [
    {"name": "Bash", "description": "Executes a given bash command and returns its output.",
     "input_schema": {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "additionalProperties": False,
                      "required": ["command"], "properties": {
                          "command": {"type": "string", "description": "The command to execute"},
                          "timeout": {"type": "number", "description": "Optional timeout in milliseconds"},
                          "description": {"type": "string"}, "run_in_background": {"type": "boolean"}}}},
    {"name": "Write", "description": "Writes a file to the local filesystem.",
     "input_schema": {"type": "object", "required": ["file_path", "content"], "properties": {
         "file_path": {"type": "string"}, "content": {"type": "string"}}}},
    {"name": "DeferredToolPlaceholder", "description": "Tools loaded later.", "defer_loading": True,
     "input_schema": {"type": "object", "properties": {}}},
]


def claude_code_request(messages: list) -> dict:
    """/v1/messages as Claude Code 2.1 sends it: system blocks with cache marks, the environment as a system message
    after the first user turn, adaptive thinking, context management and an effort."""
    return {"model": "claude-opus-5-5", "max_tokens": 128000, "stream": True,
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.346;"},
                       {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude.",
                        "cache_control": {"type": "ephemeral"}},
                       {"type": "text", "text": "You are an interactive agent that helps users with software "
                                                "engineering tasks.", "cache_control": {"type": "ephemeral"}}],
            "messages": messages, "tools": CC_TOOLS,
            "metadata": {"user_id": '{"device_id":"0","session_id":"1"}'},
            "thinking": {"type": "adaptive", "display": "omitted"},
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
            "output_config": {"effort": "medium"}}


CC_FIRST = [{"role": "user", "content": [
                {"type": "text", "text": "<system-reminder>\nToday's date is 2026-12-13.\n</system-reminder>"},
                {"type": "text", "text": "Run echo hello", "cache_control": {"type": "ephemeral"}}]},
            {"role": "system", "content": [{"type": "text", "text": "# Environment\n - Platform: linux"}]}]


def anthropic_tool_uses(events) -> tuple[list[dict], str | None, str]:
    """The tool_use blocks of a streamed Anthropic answer (their input from the input_json_delta pieces), its
    stop_reason and its text."""
    blocks, stop, text = {}, None, ""
    for name, e in events:
        if name == "content_block_start" and e["content_block"]["type"] == "tool_use":
            blocks[e["index"]] = {**e["content_block"], "json": ""}
        elif name == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
            blocks[e["index"]]["json"] += e["delta"]["partial_json"]
        elif name == "content_block_delta" and e["delta"]["type"] == "text_delta":
            text += e["delta"]["text"]
        elif name == "message_delta":
            stop = e["delta"]["stop_reason"]
    return [{"id": b["id"], "name": b["name"], "input": json.loads(b["json"])} for b in blocks.values()], stop, text


class ClaudeCode(Harness):
    calls = qwen_call("Bash", command="echo hello") + "\n" + qwen_call("Write", file_path="/w/hello.py",
                                                                        content='print("hello")')

    def test_an_agent_turn(self):
        events = self.sse("/v1/messages?beta=true", claude_code_request(CC_FIRST), CC_HEADERS)
        uses, stop, _ = anthropic_tool_uses(events)
        self.assertEqual(stop, "tool_use")
        self.assertEqual([(u["name"], u["input"]) for u in uses],
                         [("Bash", {"command": "echo hello"}), ("Write", {"file_path": "/w/hello.py",
                                                                          "content": 'print("hello")'})])
        prompt = self.last_prompt()
        self.assertIn("# Environment", prompt)               # (the late system message, as a user turn)
        self.assertIn('"name": "DeferredToolPlaceholder"', prompt)
        history = CC_FIRST + [
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "I need to run it.", "signature": ""},
                                              {"type": "text", "text": "Let me check."}] +
             [{"type": "tool_use", "id": u["id"], "name": u["name"], "input": u["input"]} for u in uses]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": uses[0]["id"], "content": "hello", "is_error": False},
                {"type": "tool_result", "tool_use_id": uses[1]["id"], "cache_control": {"type": "ephemeral"},
                 "content": [{"type": "text", "text": "File created successfully at: /w/hello.py"}]}]}]
        _, stop, text = anthropic_tool_uses(self.sse("/v1/messages?beta=true", claude_code_request(history),
                                                     CC_HEADERS))
        self.assertEqual((stop, text.strip()), ("end_turn", DONE))
        prompt = self.last_prompt()
        self.assertIn("<tool_response>\nhello\n</tool_response>", prompt)
        self.assertIn("File created successfully", prompt)

    def test_token_count(self):
        """/v1/messages/count_tokens (Claude Code's /context): the prompt /v1/messages runs, in tokens."""
        body = claude_code_request(CC_FIRST)
        code, b = self.post("/v1/messages/count_tokens?beta=true",
                            {k: body[k] for k in ("model", "system", "messages", "tools", "thinking", "output_config")}, CC_HEADERS)
        self.assertEqual(code, 200, b)
        self.sse("/v1/messages?beta=true", body, CC_HEADERS)
        self.assertEqual(b, {"input_tokens": len(self.engine.last_prompt)})

    def test_token_count_bad_body(self):
        code, b = self.post("/v1/messages/count_tokens", {"model": "m", "messages": []}, CC_HEADERS)
        self.assertEqual(code, 400)
        self.assertEqual(b["type"], "error")                 # (Anthropic's shape)

    def test_one_call_when_asked(self):
        """tool_choice {"disable_parallel_tool_use": true}: the answer ends at the first call."""
        body = dict(claude_code_request(CC_FIRST), tool_choice={"type": "auto", "disable_parallel_tool_use": True})
        uses, stop, _ = anthropic_tool_uses(self.sse("/v1/messages", body, CC_HEADERS))
        self.assertEqual(([u["name"] for u in uses], stop), (["Bash"], "tool_use"))


class FullContext(Harness):
    """A prompt over the context: Claude Code reads Anthropic's words for it, and compacts the conversation."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine.max_context = 2048

    def test_claude_code_reads_it_as_a_full_context(self):
        body = dict(claude_code_request([{"role": "user", "content": "x " * 3000}]), stream=False)
        code, b = self.post("/v1/messages?beta=true", body, CC_HEADERS)
        self.assertEqual(code, 400)
        self.assertEqual(b["type"], "error")
        self.assertEqual(b["error"]["type"], "invalid_request_error")
        m = re.fullmatch(r"prompt is too long: (\d+) tokens > (\d+) maximum", b["error"]["message"])
        self.assertIsNotNone(m, b)
        self.assertGreater(int(m.group(1)), int(m.group(2)))
        self.assertLessEqual(int(m.group(2)), 2048)

    def test_openai_clients_keep_openais_words(self):
        code, b = self.post("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "x " * 3000}]})
        self.assertEqual(code, 400)
        self.assertEqual(b["error"]["code"], "context_length_exceeded")
        self.assertIn("maximum context length is 2048 tokens", b["error"]["message"])


# ------------------------------------------------------------------------------------------------ OpenCode, Qwen Code
def openai_tools(*names_and_props) -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": n + " tool",
                                              "parameters": {"type": "object", "properties": p,
                                                             "required": list(p)[:1]}}}
            for n, p in names_and_props]


def openai_stream(events) -> tuple[list[dict], str | None, str, dict | None]:
    """A streamed Chat Completions answer: its tool calls (merged by index), finish_reason, text and usage."""
    calls, finish, text, usage = {}, None, "", None
    for _, e in events:
        usage = e.get("usage") or usage
        for ch in e.get("choices") or []:
            d = ch.get("delta") or {}
            text += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                c = calls.setdefault(tc["index"], {"id": None, "name": "", "arguments": ""})
                c["id"] = tc.get("id") or c["id"]
                c["name"] += (tc.get("function") or {}).get("name") or ""
                c["arguments"] += (tc.get("function") or {}).get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return [calls[k] for k in sorted(calls)], finish, text, usage


class OpenCode(Harness):
    """OpenCode 1.19 through @ai-sdk/openai-compatible."""
    calls = qwen_call("bash", command="echo hello", description="Print hello") + "\n" + qwen_call(
        "write", filePath="/w/hello.py", content='print("hello")')
    tools = openai_tools(("bash", {"command": {"type": "string"}, "timeout": {"type": "number"},
                                   "description": {"type": "string"}}),
                         ("write", {"content": {"type": "string"}, "filePath": {"type": "string"}}))

    def test_an_agent_turn(self):
        first = [{"role": "system", "content": "You are opencode, an interactive CLI tool."},
                 {"role": "user", "content": "Run echo hello and write hello.py"}]
        body = {"model": "qwen4-35b-a3b", "max_tokens": 32000, "messages": first, "tools": self.tools,
                "tool_choice": "auto", "stream": True, "stream_options": {"include_usage": True}}
        calls, finish, _, usage = openai_stream(self.sse("/v1/chat/completions", body))
        self.assertEqual(finish, "tool_calls")
        self.assertEqual([(c["name"], json.loads(c["arguments"])) for c in calls],
                         [("bash", {"command": "echo hello", "description": "Print hello"}),
                          ("write", {"filePath": "/w/hello.py", "content": 'print("hello")'})])
        self.assertTrue(usage and usage["prompt_tokens"] > 0)
        history = first + [
            {"role": "assistant", "content": "Let me check.", "reasoning_content": "I need to run it.",
             "tool_calls": [{"id": c["id"], "type": "function",
                             "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": "hello\n"},
            {"role": "tool", "tool_call_id": calls[1]["id"], "content": "Wrote file successfully."}]
        _, finish, text, _ = openai_stream(self.sse("/v1/chat/completions", dict(body, messages=history)))
        self.assertEqual((finish, text.strip()), ("stop", DONE))
        self.assertIn("<tool_response>\nhello\n</tool_response>", self.last_prompt())

    def test_one_call_when_asked(self):
        """parallel_tool_calls false on Chat Completions: the answer ends at the first call."""
        body = {"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": self.tools,
                "parallel_tool_calls": False}
        code, b = self.post("/v1/chat/completions", body)
        self.assertEqual(code, 200, b)
        self.assertEqual([c["function"]["name"] for c in b["choices"][0]["message"]["tool_calls"]], ["bash"])
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")
        code, b = self.post("/v1/chat/completions", dict(body, parallel_tool_calls=True))
        self.assertEqual(len(b["choices"][0]["message"]["tool_calls"]), 2)


class QwenCode(Harness):
    """Qwen Code 0.29: user and tool contents as lists of text parts."""
    calls = qwen_call("run_shell_command", command="echo hello")

    def test_an_agent_turn(self):
        tools = openai_tools(("run_shell_command", {"command": {"type": "string"}, "is_background": {"type": "boolean"},
                                                    "directory": {"type": "string"}}))
        first = [{"role": "system", "content": "You are Qwen Code, a non-interactive CLI agent."},
                 {"role": "user", "content": [{"type": "text", "text": "<system-reminder>skills</system-reminder>"},
                                              {"type": "text", "text": "Run echo hello"}]}]
        body = {"messages": first, "max_tokens": 32768, "model": "qwen4-35b-a3b", "stream": True,
                "stream_options": {"include_usage": True}, "tools": tools}
        calls, finish, _, _ = openai_stream(self.sse("/v1/chat/completions", body))
        self.assertEqual([(c["name"], json.loads(c["arguments"])) for c in calls],
                         [("run_shell_command", {"command": "echo hello"})])
        history = first + [
            {"role": "assistant", "content": "Let me check.", "reasoning_content": "I need to run it.",
             "tool_calls": [{"id": calls[0]["id"], "type": "function",
                             "function": {"name": calls[0]["name"], "arguments": calls[0]["arguments"]}}]},
            {"role": "tool", "tool_call_id": calls[0]["id"],
             "content": [{"type": "text", "text": "Output (stdout and stderr combined): hello\nExit Code: 0"}]}]
        _, finish, text, _ = openai_stream(self.sse("/v1/chat/completions", dict(body, messages=history)))
        self.assertEqual((finish, text.strip()), ("stop", DONE))
        self.assertIn("combined): hello\nExit Code: 0", self.last_prompt())


# ------------------------------------------------------------------------------------------------ Codex CLI
class Codex(Harness):
    """Codex CLI 0.177 (wire_api "responses", store false): namespace tools, a hosted web_search tool it cannot use
    here, and the reasoning sent back encrypted."""
    calls = qwen_call("exec_command", cmd="echo hello")
    tools = [{"type": "function", "name": "exec_command", "strict": False,
              "description": "Runs a command in a PTY, returning output or a session ID for ongoing interaction.",
              "parameters": {"type": "object", "required": ["cmd"], "additionalProperties": False, "properties": {
                  "cmd": {"type": "string"}, "login": {"type": "boolean"}, "max_output_tokens": {"type": "number"},
                  "prefix_rule": {"type": "array", "items": {"type": "string"}}}}},
             {"type": "namespace", "name": "goals", "description": "Tools in the goals namespace.", "tools": [
                 {"type": "function", "name": "create_goal", "description": "Create a goal.", "strict": False,
                  "parameters": {"type": "object", "properties": {"objective": {"type": "string"}}}}]},
             {"type": "web_search", "external_web_access": False}]

    def test_an_agent_turn(self):
        first = [{"type": "message", "role": "developer", "content": [
                     {"type": "input_text", "text": "You are a coding agent running in the Codex CLI."}]},
                 {"type": "message", "role": "user", "content": [
                     {"type": "input_text", "text": "<environment_context>\n  <cwd>/w</cwd>\n</environment_context>"}]},
                 {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run echo hello"}]}]
        body = {"model": "qwen4-35b-a3b", "stream": True, "input": first, "tools": self.tools, "tool_choice": "auto",
                "parallel_tool_calls": True, "reasoning": {"summary": "auto"}, "store": False,
                "include": ["reasoning.encrypted_content"], "prompt_cache_key": "s1",
                "client_metadata": {"session_id": "s1"}}
        events = self.sse("/v1/responses", body)
        done = [e for name, e in events if name == "response.completed"]
        self.assertEqual(len(done), 1, [n for n, _ in events][-5:])
        output = done[0]["response"]["output"]
        call = [o for o in output if o["type"] == "function_call"]
        self.assertEqual([(c["name"], json.loads(c["arguments"])) for c in call], [("exec_command", {"cmd": "echo hello"})])
        reasoning = [o for o in output if o["type"] == "reasoning"]
        self.assertTrue(reasoning and reasoning[0].get("encrypted_content"))
        history = first + [{k: v for k, v in o.items() if k != "status" or o["type"] != "reasoning"} for o in output] + [
            {"type": "function_call_output", "call_id": call[0]["call_id"], "output": "hello\n"}]
        events = self.sse("/v1/responses", dict(body, input=history))
        done = [e for name, e in events if name == "response.completed"][0]["response"]
        text = "".join(c.get("text", "") for o in done["output"] if o["type"] == "message" for c in o["content"])
        self.assertEqual(text.strip(), DONE)
        self.assertIn("<tool_response>\nhello\n</tool_response>", self.last_prompt())


# ------------------------------------------------------------------------------------------------ arguments by schema
OPTIONAL = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}   # (Pydantic's Optional[str])
SCHEMA = {"name": "edit", "parameters": {"type": "object", "$defs": {
    "Mode": {"enum": ["1", "2"], "type": "string"}, "Level": {"enum": [1, 2]}}, "properties": {
    "old": OPTIONAL, "new": {"type": ["string", "null"]}, "version": {"enum": ["1", "2"]},
    "mode": {"$ref": "#/$defs/Mode"}, "mode_v1": {"allOf": [{"$ref": "#/$defs/Mode"}], "description": "the mode"},
    "level": {"$ref": "#/$defs/Level"}, "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]}, "flag": {"type": "boolean"},
    "opts": {"type": "object"}, "items": {"type": "array"}, "loose": {}, "missing": {"$ref": "#/$defs/Nope"}}}}
WRITTEN = {"old": "42", "new": "true", "version": "1", "mode": "2", "mode_v1": "1", "level": "2", "count": "7",
           "id": "12", "flag": "True", "opts": "{'a': 1, 'b': [True, None]}", "items": "['x', 2]", "loose": "3",
           "missing": "[1]"}
EXPECTED = {"old": "42", "new": "true", "version": "1", "mode": "2", "mode_v1": "1", "level": 2, "count": 7,
            "id": 12, "flag": True, "opts": {"a": 1, "b": [True, None]}, "items": ["x", 2], "loose": 3,
            "missing": [1]}


class ArgumentsBySchema(unittest.TestCase):
    """A value is a string when the tool's schema admits only strings besides null, however the schema says it; else
    it is decoded, Python's True/False and single-quoted objects included where the schema asks for those types."""

    def test_whole(self):
        body = qwen_call("edit", **WRITTEN)[len("<tool_call>"):-len("</tool_call>")]
        self.assertEqual(parse_tool_call(body, SCHEMA).arguments, EXPECTED)

    def test_streamed(self):
        text = "Ok.</think>\n\n" + qwen_call("edit", **WRITTEN)
        for step in (1, 5, len(text)):
            p = OutputParser(thinking=True, tools=[SCHEMA], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            whole = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(json.loads(streamed), EXPECTED, step)
            self.assertEqual(whole[0].arguments, EXPECTED, step)

    def test_text_a_schema_does_not_decode_stays_text(self):
        body = qwen_call("edit", flag="maybe", opts="{not: valid", items="[open")[len("<tool_call>"):-len("</tool_call>")]
        self.assertEqual(parse_tool_call(body, SCHEMA).arguments, {"flag": "maybe", "opts": "{not: valid",
                                                                   "items": "[open"})

    def test_a_plain_string_stays_as_written(self):
        body = qwen_call("edit", old='{"a": 1}', new="null")[len("<tool_call>"):-len("</tool_call>")]
        self.assertEqual(parse_tool_call(body, SCHEMA).arguments, {"old": '{"a": 1}', "new": "null"})


if __name__ == "__main__":
    unittest.main()
