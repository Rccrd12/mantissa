"""serve/test_qwen_template.py - the Qwen prompt the server renders is Qwen's reference one.

serve/chat_golden.json holds transformers' apply_chat_template output (`hf`) for ten conversations (thinking, a past
turn's reasoning, thinking off, tool call + result, no generation prompt, unicode, whitespace); every one goes through
the server's own path (openai_to_messages -> ChatTemplate.render) and must come out the same text.  serve/chat_template
.jinja is unsloth's Qwen GGUF copy (Qwen's own plus merged system/developer messages and stricter tool
argument checks: the same text for these).  Also: which templates count as Qwen's (tools in OpenAI's form, past
thinking kept) - Inkling's is not.

    python -m unittest serve.test_qwen_template -v
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402

QWEN = ROOT / "serve/chat_template.jinja"


def mantissa_render(tpl: ChatTemplate, case: dict) -> str:
    req = {"messages": copy.deepcopy(case["messages"])}
    if case.get("tools"):
        req["tools"] = copy.deepcopy(case["tools"])
    if case.get("enable_thinking") is False:
        req["chat_template_kwargs"] = {"enable_thinking": False}
    m, t, kw = openai_to_messages(req)
    return tpl.render(m, tools=t, add_generation_prompt=case.get("add_generation_prompt", True), **kw)


class Golden(unittest.TestCase):
    def test_every_golden_case_renders_as_transformers_does(self):
        tpl = ChatTemplate(QWEN)
        cases = json.loads((ROOT / "serve/chat_golden.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 10)
        for case in cases:
            with self.subTest(case["name"]):
                self.assertEqual(mantissa_render(tpl, case), case["hf"])

    def test_tools_flat_or_wrapped_render_the_same(self):
        """A client's tools in OpenAI's form reach the template in that form (Qwen's reference), not flattened."""
        tpl = ChatTemplate(QWEN)
        case = next(c for c in json.loads((ROOT / "serve/chat_golden.json").read_text(encoding="utf-8"))
                    if c.get("tools"))
        out = mantissa_render(tpl, case)
        self.assertIn('<tools>\n{"type": "function", "function": {"name": "get_weather"', out)
        m, t, kw = openai_to_messages({"messages": case["messages"], "tools": case["tools"]})
        self.assertEqual(tpl.render(m, tools=[x.get("function", x) for x in t], **kw), out)


# (another family's template and its tokenizer's literals: Inkling 2's, for what Qwen's alone does)
OTHER = {"inkling": ("tools/ik2/chat_template.jinja", "qwen35",
                     ["<|message_model|>", "<|end_message|>", "<|content_thinking|>", "<|content_text|>"],
                     ["<think>", "</think>"])}


class Family(unittest.TestCase):
    def test_which_templates_are_qwens(self):
        q = ChatTemplate(QWEN)
        self.assertTrue(q.qwen)
        self.assertTrue(q.keeps_thinking)
        for path in ("tools/ik2/chat_template.jinja",):
            with self.subTest(path):
                t = ChatTemplate(ROOT / path)
                self.assertFalse(t.qwen)
                self.assertFalse(t.keeps_thinking)

    def test_past_thinking_sent_back_is_rendered_as_written(self):
        """The web chat sends an answer's reasoning back for a Qwen3.x model: the history then holds the turn as the
        model wrote it after the generation prompt (<think>\\n reasoning \\n</think>\\n\\n answer <|im_end|>)."""
        tpl = ChatTemplate(QWEN)
        u1 = {"role": "user", "content": "What is 17*23?"}
        first = tpl.render(*openai_to_messages({"messages": [u1]})[:2])
        self.assertTrue(first.endswith("<|im_start|>assistant\n<think>\n"))
        written = "17*20 + 17*3 = 391\n</think>\n\n391<|im_end|>"
        a1 = {"role": "assistant", "content": "391", "reasoning_content": "17*20 + 17*3 = 391\n"}
        m, t, kw = openai_to_messages({"messages": [u1, a1, {"role": "user", "content": "Thanks"}]})
        self.assertTrue(tpl.render(m, t, **kw).startswith(first + written + "\n<|im_start|>user\nThanks"))
        # without it (an API client that drops the reasoning) the past turn's think block is empty, as Qwen's is
        m, t, kw = openai_to_messages({"messages": [u1, {"role": "assistant", "content": "391"},
                                                    {"role": "user", "content": "Thanks"}]})
        self.assertIn("<think>\n\n</think>\n\n391<|im_end|>", tpl.render(m, t, **kw))


class KeepPastThinking(unittest.TestCase):
    """The web chat's "Keep past thinking": chat_template_kwargs.preserve_thinking reaches the template - false drops a
    turn's reasoning before the last question (the answer being written keeps its tool rounds'), true keeps it."""

    def test_preserve_thinking(self):
        u1, u2 = {"role": "user", "content": "What is 17*23?"}, {"role": "user", "content": "Thanks"}
        a1 = {"role": "assistant", "content": "391", "reasoning_content": "17*20 + 17*3 = 391"}
        for path in (QWEN, QWEN4):
            tpl = ChatTemplate(path)
            for keep in (True, False):
                with self.subTest(path=path.name, keep=keep):
                    req = {"messages": [u1, a1, u2], "chat_template_kwargs": {"preserve_thinking": keep}}
                    m, t, kw = openai_to_messages(req)
                    self.assertEqual(kw.get("preserve_thinking"), keep)
                    self.assertEqual("17*20 + 17*3" in tpl.render(m, t, **kw), keep)
            # thinking off at the same time: both reach the template
            m, t, kw = openai_to_messages({"messages": [u1, a1, u2], "chat_template_kwargs": {
                "enable_thinking": False, "preserve_thinking": True}})
            self.assertEqual((kw.get("enable_thinking"), kw.get("preserve_thinking")), (False, True))
            # the answer after the last question keeps its reasoning either way (a tool round being written)
            tool_turn = [u1, {**a1, "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "calc", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": "391"}]
            m, t, kw = openai_to_messages({"messages": tool_turn, "chat_template_kwargs": {"preserve_thinking": False}})
            self.assertIn("17*20 + 17*3", tpl.render(m, t, **kw))


class ServerClose(unittest.TestCase):
    """The thinking closed by the server (its budget at a sentence's or line's end): the tokens the engine goes on from
    are the ones the next request's history renders for that turn, so the next message continues the session."""

    def svc(self, model="qwen"):
        sys.path.insert(0, str(ROOT / "tools"))
        from serve.server import MockEngine, Service
        from serve.test_prompt_memo import MODELS, make_tokenizer
        path, pre, control, user = {**MODELS, **OTHER}[model]
        tok = make_tokenizer(pre, control, user)
        return Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / path)), tok

    def test_the_close_is_the_next_turns_rendering(self):
        svc, tok = self.svc()
        think_end = tok.encode("</think>", parse_special=True)[0]
        im_end = tok.encode("<|im_end|>", parse_special=True)[0]
        u1 = {"role": "user", "content": "What is 17*23?"}
        u2 = {"role": "user", "content": "And times 3?"}
        ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
        for reasoning in ("Let me add: 17*20 = 340, plus 51.\nSo it is 391.", "First 17*20 = 340.\n\n",
                          "ünïcödé 日本語 🚀 and code:\n```python\nx = 1\n```\n  \n"):
            with self.subTest(repr(reasoning[:20])):
                produced = tok.encode(reasoning)
                closed = svc._closed_as_rendered(ids, produced, think_end)
                self.assertIsNotNone(closed)
                self.assertEqual(closed[-3:-2], [think_end])
                keep = len(tok.encode(reasoning.rstrip())) - 2   # (only the trailing whitespace is written anew)
                self.assertEqual(closed[:keep], produced[:keep])
                written = closed + tok.encode("391") + [im_end]   # the engine's answer after the close
                svc._note_written(ids, written, None)
                a1 = {"role": "assistant", "content": "391", "reasoning_content": tok.decode(produced)}
                nxt = svc._as_written(svc.render_ids(*openai_to_messages({"messages": [u1, a1, u2]})))
                self.assertEqual(nxt[:len(ids) + len(written)], ids + written)
        # leading whitespace: the next render writes the reasoning from its first non-blank character - the bare close
        self.assertIsNone(svc._closed_as_rendered(ids, tok.encode("\n  Hm."), think_end))

    def test_the_history_keeps_the_models_own_ids(self):
        """An answer written in other ids than its text tokenizes to (one character a token) goes back in those ids:
        the next prompt starts with everything the engine holds.  An edited history, another template: not."""
        svc, tok = self.svc()
        im_end = tok.encode("<|im_end|>", parse_special=True)[0]
        u1 = {"role": "user", "content": "Read the file and tell me."}
        u2 = {"role": "user", "content": "And then?"}
        ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
        reasoning, answer = "I should read the file first.\n", "The quick brown fox."
        own = [i for ch in reasoning for i in tok.encode(ch)] + tok.encode("</think>", parse_special=True) + \
            tok.encode("\n\n") + [i for ch in answer for i in tok.encode(ch)] + [im_end]
        a1 = {"role": "assistant", "content": answer, "reasoning_content": reasoning}
        canon = svc.render_ids(*openai_to_messages({"messages": [u1, a1, u2]}))
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)   # (the test's premise: other ids)
        svc._note_written(ids, own, None)
        nxt = svc._as_written(canon)
        self.assertEqual(nxt[:len(ids) + len(own)], ids + own)
        self.assertEqual(tok.decode(nxt), tok.decode(canon))          # the same text
        edited = svc.render_ids(*openai_to_messages({"messages": [{"role": "user", "content": "Read it."}, a1, u2]}))
        self.assertEqual(svc._as_written(edited), edited)
        other = {**a1, "content": answer + " Then a dog."}
        changed = svc.render_ids(*openai_to_messages({"messages": [u1, other, u2]}))
        self.assertEqual(svc._as_written(changed), changed)
        ink, _ = self.svc("inkling")
        ink._note_written(ids, own, None)
        self.assertFalse(getattr(ink, "_written", None))

    def test_other_templates_and_prompts_keep_the_bare_close(self):
        svc, tok = self.svc("qwen")
        think_end = tok.encode("</think>", parse_special=True)[0]
        produced = tok.encode("Done.")
        self.assertIsNone(svc._closed_as_rendered(tok.encode("Hello"), produced, think_end))   # (no open <think>\n)
        for model in OTHER:
            with self.subTest(model):
                svc, tok = self.svc(model)
                end = tok.encode("</think>", parse_special=True)[0]
                ids = tok.encode("x<think>\n", parse_special=True)
                self.assertIsNone(svc._closed_as_rendered(ids, tok.encode("Done."), end))


QWEN4 = ROOT / "serve/fixtures/qwen4_35b/chat_template.jinja"


class Qwen4Template(unittest.TestCase):
    """Qwen4-35B-A3B's template (unsloth's GGUF copy): it compiles ({% generation %} blocks), counts as Qwen's (tools
    in OpenAI's form, past thinking kept), and gets the server's levels in its own words - low / high / xhigh, off as
    enable_thinking=false - never one it raises on (medium, auto)."""

    def render(self, **req):
        tpl = ChatTemplate(QWEN4)
        m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "hi"}], **req})
        return tpl.render(m, tools=t, **kw)

    def test_flags(self):
        tpl = ChatTemplate(QWEN4)
        self.assertEqual((tpl.qwen, tpl.keeps_thinking, tpl.qwen4_effort, tpl.forced_thinking),
                         (True, True, True, False))
        self.assertFalse(ChatTemplate(QWEN).qwen4_effort)

    def test_levels(self):
        sys_line = lambda out: out.split("\n")[1]   # noqa: E731
        for effort, word in ((None, "high"), ("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh"),
                             ("max", "xhigh"), ("auto", "high"), ("none", "off")):
            req = {"reasoning_effort": effort} if effort else {}
            with self.subTest(effort):
                out = self.render(**req)
                self.assertEqual(sys_line(out), f"Reasoning effort is set to {word}.<|im_end|>")
                self.assertTrue(out.endswith("<|im_start|>assistant\n<think>" + ("</think>" if word == "off" else "")))
        out = self.render(chat_template_kwargs={"enable_thinking": False})
        self.assertTrue(out.endswith("<think></think>"))

    def test_history_and_tools(self):
        tpl = ChatTemplate(QWEN4)
        out = tpl.render([{"role": "user", "content": "a"},
                          {"role": "assistant", "content": "b", "reasoning_content": "r",
                           "tool_calls": [{"id": "1", "type": "function",
                                           "function": {"name": "f", "arguments": {"x": 1}}}]},
                          {"role": "tool", "tool_call_id": "1", "content": "ok"}],
                         tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
        self.assertIn("<|im_start|>assistant\n<think>r</think>b<tool_call>\n<function=f>\n<parameter=x>\n1\n"
                      "</parameter>\n</function>\n</tool_call><|im_end|>\n", out)
        self.assertIn('<tools>\n{"type": "function", "function": {"name": "f"', out)
        self.assertIn("<|im_start|>tool\nok\n<|im_end|>\n", out)


if __name__ == "__main__":
    unittest.main()
