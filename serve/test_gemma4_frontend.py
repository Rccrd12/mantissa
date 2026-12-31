"""serve/test_gemma4_frontend.py - Gemma 4 (26B-A4B, mantissa-gemma4) in the frontend and the server: Google's chat
template (llama.cpp's google-gemma-4-31B-it.jinja, the GGUF's own) detected and rendered with <bos> and its thinking on
or off, the messages clients send (a tool call's arguments as a JSON string, None content) taken, its answers - the
thinking channel, its own call notation - read into reasoning, answer and tool calls however the stream is cut, its
turn's end and <|tool_response> stops, a required tool call opened in its own form, the loop guard's block in its
form, pictures refused in plain words, and its config's family and defaults.

    python -m unittest serve.test_gemma4_frontend

Offline, no GPU: the template is tools/gemma4/chat_template.jinja, the tokenizer a small stand-in with the template's
marks as single tokens, the engine a scripted one.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from serve import loop_guard, models, server
from serve.frontend import ChatTemplate, Gemma4Rewriter, OutputParser, effort_kwargs, gemma4_messages, \
    openai_to_messages
from serve.server import ByteTokenizer, Service, transcript_section

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "gemma4" / "chat_template.jinja"
PUBLIC_SHA256 = "85a08664d16d8f3be4416c92427b3ac10df1024ac566cc0b4bc3bab409393f98"
BOS, TURN, TURN_END, THINK = "<bos>", "<|turn>", "<turn|>", "<|think|>"
CHAN, CHAN_END, CALL, CALL_END, Q = "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", '<|"|>'
RESP, RESP_END, EOS = "<|tool_response>", "<tool_response|>", "<eos>"
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
ASK = [{"role": "user", "content": "Weather in Paris?"}]
PICTURE = {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}


def public() -> ChatTemplate:
    return ChatTemplate(PUBLIC)


def g4(v) -> str:
    """A value in Gemma's call notation (its template's format_argument, keys bare)."""
    if isinstance(v, str):
        return Q + v + Q
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{g4(x)}" for k, x in sorted(v.items())) + "}"
    if isinstance(v, list):
        return "[" + ",".join(g4(x) for x in v) + "]"
    return json.dumps(v)


def call(name, args) -> str:
    """A tool call as the model writes it (and its template renders a past one)."""
    return CALL + "call:" + name + g4(args) + CALL_END


def thought(text) -> str:
    return CHAN + "thought\n" + text + CHAN_END


class G4Tok(ByteTokenizer):
    """ByteTokenizer with the template's marks as one token each; no "eos" named (the GGUF's ids are under their long
    keys), so every stop token is one the engine ends at, as mantissa-gemma4 does."""
    SPECIALS = ByteTokenizer.SPECIALS + [BOS, TURN, TURN_END, THINK, CHAN, CHAN_END, CALL, CALL_END, Q, RESP, RESP_END,
                                         EOS, "<|tool>", "<tool|>", "<|image|>", "<|image>", "<image|>", "<|video|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {}


class Scripted:
    """Request k's answer is scripts[k] (the last one again after that), then the turn's end.  Records every prompt.
    Like mantissa-gemma4: no logprobs, no logit bias, one conversation."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.scripts = tok, 32768, scripts
        self.prompts, self.sampling = [], []
        self.info = {"engine": "gemma4", "engine_kind": "gemma4"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.sampling.append(dict(sampling or {}))
        text = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        for t in (self.tok.encode(text, parse_special=True) + [self.tok.special_tokens[TURN_END]])[:max_new]:
            yield t


def service(*scripts):
    tok = G4Tok()
    eng = Scripted(tok, *scripts)
    return Service(eng, tok, public()), eng, tok


def answer(svc, req):
    msgs, tools, kw = openai_to_messages(req)
    ids, thinking, max_new = svc.prepare(msgs, tools, kw, 500)
    sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
    events, done = [], None
    for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
        if kind == "event":
            events.append(x)
        elif kind == "done":
            done = x
    return {"content": "".join(e.text for e in events if e.kind == "content"),
            "reasoning": "".join(e.text for e in events if e.kind == "reasoning"),
            "calls": [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], "done": done}


class Template(unittest.TestCase):
    def test_public_copy(self):   # (line endings aside: a checkout may rewrite them)
        raw = PUBLIC.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PUBLIC_SHA256)

    def test_detected(self):
        t = public()
        self.assertTrue(t.gemma4)
        self.assertFalse(t.qwen or t.qwen4_effort or t.keeps_thinking or t.inkling or t.forced_thinking)
        self.assertEqual(t.call_end, CALL_END)
        self.assertEqual(t.thinking_levels, ("none", "on"))

    def test_other_templates_are_not(self):
        for path in ("serve/chat_template.jinja", "serve/fixtures/qwen4_35b/chat_template.jinja",
                     "tools/ik2/chat_template.jinja"):
            t = ChatTemplate(ROOT / path)
            self.assertFalse(t.gemma4, path)
            self.assertEqual(t.call_end, "</tool_call>", path)

    def test_thinking_on_and_off(self):
        # any level is on (<|think|> in the system turn; the model opens its own channel), "none" off (the prompt
        # closes an empty channel); told nothing: on, as the parser reads the turn
        t = public()
        for word in ("on", "low", "medium", "high", "xhigh", "max", "auto", None):
            with self.subTest(word=word):
                out = t.render(ASK, **effort_kwargs(word))
                self.assertEqual(out, BOS + TURN + "system\n" + THINK + "\n" + TURN_END + "\n" + TURN + "user\n"
                                 "Weather in Paris?" + TURN_END + "\n" + TURN + "model\n")
                self.assertFalse(t.opens_thinking(out))
        for word in ("none", False, "off", "minimal"):
            with self.subTest(word=word):
                out = t.render(ASK, **effort_kwargs(word))
                self.assertEqual(out, BOS + TURN + "user\nWeather in Paris?" + TURN_END + "\n" + TURN + "model\n" +
                                 CHAN + "thought\n" + CHAN_END)

    def test_render_system_and_history(self):
        t = public()
        out = t.render([{"role": "system", "content": "Be terse."}] + ASK +
                       [{"role": "assistant", "content": "Sunny."}, {"role": "user", "content": "Thanks"}])
        self.assertEqual(out, BOS + TURN + "system\n" + THINK + "\nBe terse." + TURN_END + "\n" + TURN + "user\n"
                         "Weather in Paris?" + TURN_END + "\n" + TURN + "model\nSunny." + TURN_END + "\n" + TURN +
                         "user\nThanks" + TURN_END + "\n" + TURN + "model\n")

    def test_history_as_clients_send_it(self):
        # a past call's arguments as a JSON string (OpenAI's form) and its content None: they go in as an object and
        # ""; the same prompt as the canonical form.  The result follows the call in the same model turn, and the
        # model goes on from there (no new turn opened)
        t = public()
        flat = [x["function"] for x in TOOLS]
        tc = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"days": 2, "city": "Paris"}'}}
        given = ASK + [{"role": "assistant", "content": None, "reasoning_content": "Look it up.", "tool_calls": [tc]},
                       {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'}]
        canon = json.loads(json.dumps(given))
        canon[1]["content"] = ""
        canon[1]["tool_calls"][0]["function"]["arguments"] = {"city": "Paris", "days": 2}
        out = t.render(given, tools=flat)
        self.assertEqual(out, t.template.render(messages=canon, tools=TOOLS, add_generation_prompt=True,
                                                enable_thinking=True, bos_token=BOS))
        self.assertIn("<|tool>declaration:get_weather{description:" + Q + "The weather of a city." + Q, out)
        self.assertTrue(out.endswith(TURN + "model\n" + CHAN + "thought\nLook it up.\n" + CHAN_END +
                                     call("get_weather", {"city": "Paris", "days": 2}) + RESP +
                                     "response:get_weather{value:" + Q + '{"temp": 21}' + Q + "}" + RESP_END), out)

    def test_messages(self):
        got = gemma4_messages([{"role": "assistant", "content": None, "tool_calls": [
            {"function": {"name": "f", "arguments": ""}}, {"function": {"name": "g", "arguments": "not json"}},
            {"function": {"name": "h", "arguments": "[1, 2]"}}, {"function": {"name": "i"}}]}])
        self.assertEqual(got[0]["content"], "")
        self.assertEqual([c["function"]["arguments"] for c in got[0]["tool_calls"]],
                         [{}, {"_raw": "not json"}, {"value": [1, 2]}, {}])


class Parser(unittest.TestCase):
    ARGS = {"city": 'a <b> "c"\n\\d', "days": 3, "opts": {"x": [1, -2.5, None], "y": "z", "on": False}, "ok": True}
    OUT = {
        "think+text": (thought("Let me see.") + "The answer is 4.", "Let me see.", "The answer is 4.", []),
        "text only": ("Hi there!", "", "Hi there!", []),
        "empty thought": (thought("") + "Hi there!", "", "Hi there!", []),
        "think+call": (thought("Need it.") + call("get_weather", ARGS), "Need it.", "", [("get_weather", ARGS)]),
        "text+calls": ("Looking." + call("get_weather", {"city": "Rome"}) + call("get_time", {}),
                       "", "Looking.", [("get_weather", {"city": "Rome"}), ("get_time", {})]),
        "a quote mark in text": ("Gemma writes " + Q + " around strings.", "", "Gemma writes " + Q + " around strings.", []),
    }

    def feed(self, text, thinking, step):
        p, events = OutputParser(thinking=thinking, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 gemma4=True), []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content").strip(),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_however_cut(self):
        for name, (text, reasoning, content, calls) in self.OUT.items():
            for thinking in (False, True):
                for step in (1, 2, 3, 7, 1000):
                    with self.subTest(name=name, thinking=thinking, step=step):
                        self.assertEqual(self.feed(text, thinking, step), (reasoning, content, calls))

    def test_the_templates_own_form_reads_back(self):
        # what the template writes for a past call is what the parser reads
        tc = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": self.ARGS}}
        out = public().render(ASK + [{"role": "assistant", "content": "", "tool_calls": [tc]}],
                              add_generation_prompt=False)
        written = out[out.index(CALL):out.index(CALL_END) + len(CALL_END)]
        self.assertEqual(self.feed(written, False, 3), ("", "", [("get_weather", self.ARGS)]))

    def test_unreadable_call_stays_text(self):
        for body in ("call:get_weather{city:" + Q + "Pa", "call:get_weather{city:" + Q + "Paris" + Q + "} more",
                     "call:{city:1}", "call:get_weather{city=1}", "get_weather"):
            with self.subTest(body=body):
                r = Gemma4Rewriter(thinking=False)
                out = r.feed(CALL + body + CALL_END) + r.finish()
                self.assertEqual(out, body)
        r = Gemma4Rewriter(thinking=False)          # (the answer cut off inside a call: its text)
        self.assertEqual(r.feed(CALL + "call:get_weather{city:" + Q + "Pa") + r.finish(),
                         "call:get_weather{city:" + Q + "Pa")

    def test_long_call_streams(self):   # (a file written into a tool: its pieces go out as they come)
        html = "<!DOCTYPE html>\n<p class=\"a\">x \\ y</p>\n" * 120
        args = {"path": "game.html", "content": html, "lines": 240, "opts": {"a": [1, "<b>"]}}
        text = thought("Writing it.") + call("write_file", args)
        for step in (1, 5, 64):
            with self.subTest(step=step):
                p, before = OutputParser(thinking=True, stream_tools=True, gemma4=True), []
                cut = text.index(html) + len(html) - 40     # (inside the file, near its end)
                for i in range(0, cut, step):
                    before += p.feed(text[i:min(i + step, cut)])
                streamed = "".join(e.text for e in before if e.kind == "tool_args")
                self.assertTrue(any(e.kind == "tool_start" for e in before))
                self.assertGreater(len(streamed), len(html) // 2)   # (most of the file out before the call ends)
                rest = p.feed(text[cut:]) + p.finish()
                calls = [(e.call.name, e.call.arguments) for e in before + rest if e.kind == "tool_call"]
                self.assertEqual(calls, [("write_file", args)])
                whole = "".join(e.text for e in before + rest if e.kind == "tool_args")
                self.assertEqual(json.loads(whole), args)   # (the pieces make the same JSON)

    def test_channel_name_split(self):
        r = Gemma4Rewriter(thinking=True)
        out = "".join(r.feed(x) for x in (CHAN + "tho", "ught", "\nHm", "m." + CHAN_END + "Ok")) + r.finish()
        self.assertEqual(out, "Hmm.</think>Ok")

    def test_transcript_sections(self):
        p = OutputParser(thinking=True, gemma4=True)
        self.assertEqual(transcript_section(p, CHAN), "thinking")
        p.feed(CHAN + "thought\nx")
        self.assertEqual(transcript_section(p, "x"), "thinking")
        self.assertEqual(transcript_section(p, CHAN_END), "answer")
        p.feed(CHAN_END + "y" + CALL + "call:f{")
        self.assertEqual(transcript_section(p, "a"), "tool call")
        self.assertIsNone(transcript_section(p, CALL_END))


class Serving(unittest.TestCase):
    def test_stop(self):
        svc, _, tok = service("x")
        for s in (TURN_END, EOS, RESP):
            self.assertIn(tok.special_tokens[s], svc.stop_ids, s)
        self.assertEqual(svc.eos_ids, svc.stop_ids)          # (the engine ends at every one of them)
        self.assertEqual(svc.think_end_id, tok.special_tokens[CHAN_END])

    def test_thinking_and_answer(self):
        svc, eng, tok = service(thought("Thinking.") + "Hello.")
        got = answer(svc, {"messages": ASK})
        self.assertEqual((got["reasoning"], got["content"], got["calls"]), ("Thinking.", "Hello.", []))
        prompt = tok.decode(eng.prompts[0])
        self.assertTrue(prompt.startswith(BOS + TURN + "system\n" + THINK), prompt)
        self.assertTrue(prompt.endswith(TURN + "user\nWeather in Paris?" + TURN_END + "\n" + TURN + "model\n"))
        self.assertEqual(eng.prompts[0].count(tok.special_tokens[BOS]), 1)   # (the template's <bos>, no other)

    def test_thinking_off(self):
        svc, eng, tok = service("Hello.")
        got = answer(svc, {"messages": ASK, "reasoning_effort": "none"})
        self.assertEqual((got["reasoning"], got["content"]), ("", "Hello."))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(TURN + "model\n" + CHAN + "thought\n" + CHAN_END))
        self.assertNotIn(THINK, tok.decode(eng.prompts[0]))

    def test_tool_call_stops_at_the_response_mark(self):
        svc, eng, _ = service(thought("Look it up.") + call("get_weather", {"city": "Paris", "days": 2}) + RESP +
                              "response:get_weather{value:1}")
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris", "days": 2})])
        self.assertEqual((got["reasoning"], got["content"]), ("Look it up.", ""))

    def test_the_conversation_goes_on_after_a_result(self):
        # the result in the model's own turn, the model goes on from it: no new turn in the prompt
        svc, eng, tok = service("It is 21 degrees.")
        tc = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        got = answer(svc, {"messages": ASK + [{"role": "assistant", "content": None, "tool_calls": [tc]},
                                              {"role": "tool", "tool_call_id": "c1", "content": "21"}],
                           "tools": TOOLS})
        self.assertEqual(got["content"], "It is 21 degrees.")
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(
            call("get_weather", {"city": "Paris"}) + RESP + "response:get_weather{value:" + Q + "21" + Q + "}" +
            RESP_END))

    def test_required_call_opens_in_its_own_form(self):
        svc, eng, tok = service(Q.join(["city:", "Rome", "}"]) + CALL_END)
        got = answer(svc, {"messages": ASK, "tools": TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        want = tok.encode(TURN + "model\n" + CHAN + "thought\n" + CHAN_END + CALL + "call:get_weather{",
                          parse_special=True)
        self.assertEqual(eng.prompts[0][-len(want):], want)     # (thinking off for a required call)
        self.assertEqual(got["calls"], [("get_weather", {"city": "Rome"})])
        svc, eng, tok = service("get_weather{city:" + Q + "Oslo" + Q + "}" + CALL_END)   # (any tool)
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(CALL + "call:"))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Oslo"})])

    def test_loop_guard_block_in_its_form(self):
        # the server's answer to a blocked call follows the model's <tool_call|>: the result mark, the result, a note
        svc, _, tok = service("x")
        rep = loop_guard.ToolRepeat("get_weather", 3)
        got = svc._block_suffixes({("get_weather", '{"city": "Paris"}'): rep}, [t["function"] for t in TOOLS],
                                  {"enable_thinking": True})
        self.assertIsNotNone(got)
        _, ids, thinks = got[("get_weather", '{"city": "Paris"}')]
        text = tok.decode(ids)
        self.assertTrue(text.startswith(RESP + "response:get_weather{"), text)
        self.assertTrue(text.endswith(TURN + "model\n"), text)
        self.assertFalse(thinks)

    def test_pictures_are_refused_in_plain_words(self):
        svc, eng, _ = service("x")
        msgs, tools, kw = openai_to_messages({"messages": [PICTURE]})
        with self.assertRaises(ValueError) as e:
            svc.prepare(msgs, tools, kw, 100)
        self.assertIn("on mantissa-gemma4 reads text only without the image encoder", str(e.exception))
        self.assertEqual(eng.prompts, [])

    def test_pictures_with_the_encoder(self):
        """With the image encoder: the template's one <|image|> a picture becomes <|image> + one <|image|> per image
        token + <image|> (Gemma's processor's form, what mantissa-gemma4 --vision matches to the GENI records); the
        same text in a message stays text; videos are refused."""
        import contextlib
        import tempfile

        class FakeVision:
            def __init__(self, d):
                self.dir = Path(d)
                self.rows = self.dir / "img.sve"
                self.rows.write_bytes(b"rows")
            owed = False

            def encode(self, source):
                return self.rows, 3

            def active(self):
                return contextlib.nullcontext(self)

        tok = G4Tok()
        with tempfile.TemporaryDirectory() as d:
            svc = Service(Scripted(tok, "x"), tok, public(), vision=FakeVision(d))
            two = {"role": "user", "content": [{"type": "text", "text": "Compare <|image|> and"},
                                               {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                                               {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}]}
            msgs, tools, kw = openai_to_messages({"messages": [two]})
            ids, _, _ = svc.prepare(msgs, tools, kw, 100)
            pad, boi, eoi = (tok.special_tokens[x] for x in ("<|image|>", "<|image>", "<image|>"))
            self.assertEqual(ids.count(pad), 6)                  # (two pictures of three rows, not the text's)
            run = [boi, pad, pad, pad, eoi]
            at = [i for i in range(len(ids)) if ids[i:i + 5] == run]
            self.assertEqual(len(at), 2)
            self.assertIn("Compare <|image|> and", tok.decode(ids))
            self.assertEqual(svc.embeddings.path.read_bytes(), b"rowsrows")
            svc.embeddings.path.unlink(missing_ok=True)
            video = {"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}}]}
            msgs, tools, kw = openai_to_messages({"messages": [video]})
            with self.assertRaises(ValueError) as e:
                svc.prepare(msgs, tools, kw, 100)
            self.assertIn("reads pictures, not videos", str(e.exception))

    def test_engine_takes_vision(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        exe = d / "mantissa-gemma4"
        exe.write_text(f"#!{sys.executable}\nprint('[--mtp A.gguf]\\n[--vision (--serve takes pictures)]')\n")
        exe.chmod(0o755)
        self.assertTrue(server.engine_takes_vision(str(exe)))
        time.sleep(0.01)
        exe.write_text(f"#!{sys.executable}\nprint('[--mtp A.gguf] [--attn-blocks 1]')\n")   # (another binary: asked again)
        self.assertFalse(server.engine_takes_vision(str(exe)))
        self.assertFalse(server.engine_takes_vision(str(d / "missing")))

    def test_the_engine_reads_pictures_when_asked(self):
        cfg = {"exe": "build/mantissa-gemma4.exe", "args": ["--model", "m.gguf"], "vision": {"mmproj": "p.gguf"}}
        with patch.object(server, "engine_takes_vision", return_value=True):
            self.assertEqual(server.engine_args(cfg), ["--model", "m.gguf", "--vision"])
            self.assertEqual(server.engine_args(dict(cfg, vision=None)), ["--model", "m.gguf"])
            self.assertNotIn("--vision", server.engine_args(dict(cfg, exe="build/mantissa.exe")))
        # an engine from before --vision would refuse it and not start: text only
        with patch.object(server, "engine_takes_vision", return_value=False):
            self.assertEqual(server.engine_args(cfg), ["--model", "m.gguf"])
            self.assertFalse(server.gemma4_vision_ok(cfg))
        # a picture fits in one prompt pass: the encoder's cap at most the engine's --chunk
        self.assertEqual(server.gemma4_vision_cap(cfg, {"max_tokens": 280})["max_tokens"], 256)
        self.assertEqual(server.gemma4_vision_cap(dict(cfg, args=["--chunk", "512"]), {})["max_tokens"], 280)
        self.assertEqual(server.gemma4_vision_cap(dict(cfg, args=["--chunk", "512"]), {"max_tokens": 280})["max_tokens"],
                         280)

    def test_logprobs_and_bias_are_refused(self):   # (an engine whose INFO names neither)
        svc, _, _ = service("x")
        with self.assertRaises(ValueError):
            svc.check_request({"messages": ASK, "logprobs": True})
        with self.assertRaises(ValueError):
            svc.check_request({"messages": ASK, "logit_bias": {"65": 5}})


class Defaults(unittest.TestCase):
    CFG = {"exe": "C:/Mantissa/build/mantissa-gemma4.exe",
           "args": ["--model", "/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "--max-context", "32768"],
           "model_name": "gemma-4-26b-a4b", "installer": {"family": "gemma4", "quant": "UD-Q4_K_XL"}}

    def test_models_own(self):
        Q = server.mantissa_quants
        self.assertEqual(Q.family_of(self.CFG), "gemma4")
        self.assertEqual(Q.family_of({"exe": "/opt/build/mantissa-gemma4", "args": []}), "gemma4")
        self.assertEqual(Q.model_defaults(self.CFG), ({"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "high"))
        self.assertEqual(Q.config_label(self.CFG), "Gemma-4-26B-A4B · unsloth UD-Q4_K_XL")

    def test_config_effort(self):
        cfg = server.checked_config_effort(dict(self.CFG, reasoning_effort="high"), public(), True)
        self.assertEqual(cfg["reasoning_effort"], "high")
        cfg_on = server.checked_config_effort(dict(self.CFG, reasoning_effort="on"), public(), True)
        self.assertEqual(cfg_on["reasoning_effort"], "on")
        self.assertEqual(server.clean_shared_defaults({"reasoning_effort": "on"}), {"reasoning_effort": "on"})

    def test_settings(self):
        s = models.settings_of(dict(self.CFG, args=self.CFG["args"] + ["--cache-gb", "6", "--cpu-threads", "0"]))
        self.assertEqual((s["context"], s["cache_gb"], s["cpu_threads"], s["prefill_chunk"], s["images"]),
                         (32768, 6.0, 0, None, False))
        out = models.apply(self.CFG, {"context": 65536, "cache_gb": "7.5", "prefill_chunk": 128, "cpu_threads": 8,
                                      "gpus": [0]})
        self.assertEqual(out["args"], ["--model", "/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "--max-context",
                                       "65536", "--cache-gb", "7.5", "--chunk", "128", "--cpu-threads", "8"])
        for bad in ({"parallel": 2}, {"gpus": [0, 1]}, {"images": True}, {"draft": "mtp"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                models.apply(self.CFG, {"gpus": [0], **bad})

    def test_its_drafter_switched_off_and_on(self):
        on = dict(self.CFG, args=self.CFG["args"] + ["--mtp", "/models/mtp.gguf"])
        self.assertEqual((models.settings_of(on)["draft"], models.choices(on)["draft"]), ("mtp", ["mtp", "none"]))
        off = models.apply(on, {"draft": "none", "gpus": [0]})
        self.assertNotIn("--mtp", off["args"])
        self.assertEqual((off["mtp_off"], models.settings_of(off)["draft"], models.choices(off)["draft"]),
                         ("/models/mtp.gguf", "none", ["mtp", "none"]))
        again = models.apply(off, {"draft": "mtp", "gpus": [0]})
        self.assertEqual((again["args"][-2:], "mtp_off" in again), (["--mtp", "/models/mtp.gguf"], False))
        self.assertEqual(models.apply(on, {"cache_gb": 6, "gpus": [0]})["args"][-4:-2], ["--mtp", "/models/mtp.gguf"])   # (kept)

    def test_a_block_of_the_models_own_switched_off_and_on(self):
        cfg = {"exe": self.CFG["exe"], "args": ["--model", "/models/GLM-4.7-Flash-Q4_K_M.gguf", "--max-context", "32768"],
               "installer": {"family": "moe"}}
        draft = lambda c: (models.settings_of(c)["draft"], models.choices(c)["draft"])   # noqa: E731
        with patch.object(models.engine_choice, "header", return_value={"arch": "deepseek2", "experts": True, "mtp": True}):
            self.assertEqual(draft(cfg), ("mtp", ["mtp", "none"]))                      # (the engine takes it by itself)
            self.assertEqual(models.apply(cfg, {"draft": "mtp", "gpus": [0]})["args"], cfg["args"])
            off = models.apply(cfg, {"draft": "none", "gpus": [0]})
            self.assertEqual((off["args"][-2:], draft(off)), (["--mtp-nextn", "0"], ("none", ["mtp", "none"])))
            self.assertEqual(models.apply(off, {"draft": "mtp", "gpus": [0]})["args"], cfg["args"])
        with patch.object(models.engine_choice, "header", return_value={"arch": "deepseek2", "experts": True, "mtp": False}):
            self.assertEqual(draft(cfg), ("none", []))
            given = dict(cfg, args=cfg["args"] + ["--mtp-nextn", "/models/MTP.gguf"])   # (an MTP-only GGUF's)
            self.assertEqual(draft(given), ("mtp", ["mtp", "none"]))
            off = models.apply(given, {"draft": "none", "gpus": [0]})
            self.assertEqual((off["mtp_nextn_off"], off["args"][-2:], draft(off)),
                             ("/models/MTP.gguf", ["--mtp-nextn", "0"], ("none", ["mtp", "none"])))
            again = models.apply(off, {"draft": "mtp", "gpus": [0]})
            self.assertEqual((again["args"], "mtp_nextn_off" in again), (given["args"], False))

    def test_its_pictures_kept_on_a_save(self):
        cfg = dict(self.CFG, vision={"mmproj": "/models/vision/mmproj-F16.gguf"})
        self.assertTrue(models.settings_of(cfg)["images"])
        self.assertEqual(models.apply(cfg, {"cache_gb": 6, "gpus": [0]})["vision"], cfg["vision"])


if __name__ == "__main__":
    unittest.main()
