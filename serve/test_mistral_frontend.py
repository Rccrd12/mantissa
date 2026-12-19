"""Mistral 5 Nano's output as the server reads it: [THINK]...[/THINK] and [TOOL_CALLS]NAME[ARGS]{...} (MistralRewriter),
streamed in pieces that cut its marks anywhere."""
import tempfile
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, MistralRewriter, OutputParser, openai_to_messages
from serve.server import ByteTokenizer, Service

# the template Mistral 5 Nano's GGUF carries (tokenizer.chat_template of AtomicChat's MXFP4_MOE conversion)
TEMPLATE = r"""{{- bos_token -}}
{%- if messages[0]['role'] == 'system' -%}
    {{- '[SYSTEM_PROMPT]' + messages[0]['content'] + '[/SYSTEM_PROMPT]' -}}
{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high', 'max'] else 'low' -%}
{{- '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]' -}}
{%- for message in messages -%}
    {%- if message['role'] == 'user' -%}
        {{- '[INST]' + message['content'] + '[/INST]' -}}
    {%- elif message['role'] == 'assistant' -%}
        {{- message['content'] + eos_token -}}
    {%- elif not (loop.first and message['role'] == 'system') -%}
        {{- raise_exception('Expected text messages with user, assistant or initial system role') -}}
    {%- endif -%}
{%- endfor -%}
"""


def events(chunks, thinking=True):
    p = OutputParser(thinking=thinking, tools=[{"name": "get_weather"}], mistral=True)
    out = []
    for c in chunks:
        out += p.feed(c)
    return out + p.finish()


def split_everywhere(text):
    """Every way of cutting `text` in two pieces, and one character at a time."""
    yield [text]
    for i in range(1, len(text)):
        yield [text[:i], text[i:]]
    yield list(text)


class MistralOutput(unittest.TestCase):
    def kinds(self, evs):
        text = {}
        calls = []
        for e in evs:
            if e.kind == "tool_call":
                calls.append((e.call.name, e.call.arguments))
            elif e.kind in ("reasoning", "content"):
                text[e.kind] = text.get(e.kind, "") + e.text
        return text, calls

    def test_thinking_then_answer(self):
        for chunks in split_everywhere("[THINK]Let me think.[/THINK]Paris."):
            self.assertEqual(self.kinds(events(chunks)), ({"reasoning": "Let me think.", "content": "Paris."}, []))

    def test_answer_without_thinking_block(self):
        self.assertEqual(self.kinds(events(["Paris."])), ({"content": "Paris."}, []))
        self.assertEqual(self.kinds(events(["Paris."], thinking=False)), ({"content": "Paris."}, []))

    def test_calls(self):
        text = '[THINK]ok[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}' \
               '[TOOL_CALLS]get_weather[ARGS]{}</s>'
        for chunks in split_everywhere(text):
            got = self.kinds(events(chunks))
            self.assertEqual(got[1], [("get_weather", {"city": "Paris", "days": 3}), ("get_weather", {})], chunks)
            self.assertEqual(got[0], {"reasoning": "ok"})

    def test_call_cut_off(self):
        text, calls = self.kinds(events(['[TOOL_CALLS]get_weather[ARGS]{"city": "Par']))
        self.assertEqual(calls, [])                     # (not a call: its text)

    def test_long_call_streams(self):
        body = "x" * 3000
        r = MistralRewriter(thinking=False)
        out = r.feed('[TOOL_CALLS]write_file[ARGS]{"path": "a.txt", "content": "' + body[:2000])
        self.assertIn("write_file", out)                # (its name goes out before the call ends)
        out += r.feed(body[2000:] + '"}') + r.finish()
        self.assertIn('"' + body + '"', out)


class MistralTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        (Path(d) / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
        cls.t = ChatTemplate(Path(d) / "chat_template.jinja")

    def test_recognised(self):
        self.assertTrue(self.t.mistral)
        self.assertFalse(self.t.qwen or self.t.gemma4 or self.t.inkling)

    def test_levels(self):
        head = '<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS]'
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
        for level, word in (("low", "low"), ("high", "high"), ("max", "max"), (None, "low"), ("none", "low")):
            kw = {"reasoning_effort": level} if level else {}
            self.assertEqual(self.t.render(msgs, **kw), head % word + "[INST]Hi[/INST]")
        self.assertIn('"high"', self.t.render(msgs, reasoning_effort="high", enable_thinking=False))

    def test_tools_and_systems(self):
        msgs = [{"role": "user", "content": "Weather?"}, {"role": "system", "content": "Late note."},
                {"role": "assistant", "content": None,
                 "tool_calls": [{"function": {"name": "w", "arguments": {"c": 1}}}]},
                {"role": "tool", "content": "sunny"}, {"role": "user", "content": "And so?"}]
        tools = [{"type": "function", "function": {"name": "w", "description": "Weather.", "parameters": {}}}]
        self.assertEqual(self.t.render(msgs, tools=tools),
                         '<s>[SYSTEM_PROMPT]Late note.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}'
                         '[/MODEL_SETTINGS][INST]Weather?[/INST][TOOL_CALLS]w[ARGS]{"c": 1}</s>'
                         '[TOOL_RESULTS]sunny[/TOOL_RESULTS]'
                         '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "w", "description": "Weather.", '
                         '"parameters": {}}}][/AVAILABLE_TOOLS][INST]And so?[/INST]')

    def test_tools_reach_the_prompt(self):
        # (the GGUF's own template drops them: the model in the app saw none and only described what it would do)
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "Do it"}]
        bare = {"name": "workspace_copy", "description": "Copy a file.", "parameters": {"type": "object"}}
        out = self.t.render(msgs, tools=[bare])
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "workspace_copy"', out)
        self.assertTrue(out.endswith("[/AVAILABLE_TOOLS][INST]Do it[/INST]"))

    def test_agent_loop_keeps_its_prefix(self):
        # (a tool's result is not a user turn: the tools stay where they were, the engine goes on from its prompt)
        tools = [{"name": "f", "parameters": {}}]
        a = [{"role": "user", "content": "Go"}]
        b = a + [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
                 {"role": "tool", "content": "done"}]
        ra, rb = self.t.render(a, tools=tools), self.t.render(b, tools=tools)
        self.assertTrue(rb.startswith(ra))
        self.assertTrue(rb.endswith('[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]done[/TOOL_RESULTS]'))


class MsTok(ByteTokenizer):
    """ByteTokenizer with Mistral's marks as one token each, </s> its end."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[SYSTEM_PROMPT]",
                                         "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[TOOL_CALLS]",
                                         "[ARGS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
                                         "[/TOOL_RESULTS]"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens["</s>"]}


class Scripted:
    def __init__(self, tok, text):
        self.tok, self.max_context, self.text, self.prompts = tok, 32768, text, []
        self.info = {"engine": "nemochonk", "engine_kind": "nemochonk"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from (self.tok.encode(self.text, parse_special=True) + [self.tok.special_tokens["</s>"]])[:max_new]


class ThinkingOff(unittest.TestCase):
    """Its template has no level that turns the thinking off (low / high / max): with Off the prompt opens and closes it,
    empty, and the model answers (the app's Thinking Off went on reasoning)."""

    def answer(self, effort, script):
        d = tempfile.mkdtemp()
        (Path(d) / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
        tok = MsTok()
        eng = Scripted(tok, script)
        svc = Service(eng, tok, ChatTemplate(Path(d) / "chat_template.jinja"))
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "Hi"}],
                                              "reasoning_effort": effort})
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 200)
        sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
        evs = [x for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()) if kind == "event"]
        prompt = tok.decode(eng.prompts[0])
        return prompt, "".join(e.text for e in evs if e.kind == "content"), "".join(
            e.text for e in evs if e.kind == "reasoning")

    def test_off_closes_the_thinking(self):
        prompt, content, reasoning = self.answer("none", "Hello!")
        self.assertTrue(prompt.endswith("[INST]Hi[/INST][THINK][/THINK]"), prompt)
        self.assertEqual((content, reasoning), ("Hello!", ""))

    def test_a_level_leaves_it_to_the_model(self):
        prompt, content, reasoning = self.answer("high", "[THINK]Greet.[/THINK]Hello!")
        self.assertTrue(prompt.endswith('"high"}[/MODEL_SETTINGS][INST]Hi[/INST]'), prompt)
        self.assertEqual((content, reasoning), ("Hello!", "Greet."))


if __name__ == "__main__":
    unittest.main()
