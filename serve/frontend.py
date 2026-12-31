"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    either XML form - the keyed one (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`,
    what Inkling's calls are rewritten into) or Qwen's (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`) - never
    emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import ast
import json
import copy
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.response_schema import json_instruction, with_system_note


# ------------------------------------------------------------------------------------------------ template
class GenerationBlocks(jinja2.ext.Extension):
    """`{% generation %}...{% endgeneration %}` (Qwen4's template: transformers' AssistantTracker marks the assistant's
    tokens with it for return_assistant_tokens_mask) rendered as its body - what apply_chat_template writes."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


_STD_LEVELS = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max")
_PROBE_SENTINEL = "__mantissa_probe_unknown__"
_PROBE_SKIP = frozenset({
    "system", "user", "assistant", "model", "tool", "developer", "role", "content", "text", "type",
    "function", "name", "arguments", "args", "tools", "messages", "true", "false", "null", "undefined",
    "auto", "default", "reasoning", "reasoning_effort", "reasoning_content", "enable_thinking",
    "thinking", "thinking_mode", "preserve_thinking", "add_generation_prompt", "bos_token", "eos_token",
    "image", "image_url", "video", "video_url", "audio", "audio_url", "input_text", "input_image",
    "id", "tool_call_id", "tool_calls", "thought", "string", "mapping", "iterable", "boolean",
})
_EFFORT_LIT = re.compile(r"""['"]([a-z][a-z0-9_-]{1,15})['"]""")


def _jinja_env() -> ImmutableSandboxedEnvironment:
    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols", GenerationBlocks])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


def _extra_effort_candidates(source: str) -> list[str]:
    """Short quoted words appearing near 'effort' in a Jinja template (e.g. a future model's 'ultra'), in source order."""
    if "effort" not in (source or "").lower():
        return []
    found, seen = [], set(_STD_LEVELS) | _PROBE_SKIP
    chunks = [ln for ln in source.splitlines() if "effort" in ln.lower()]
    for m in re.finditer(r"effort[a-z0-9_]*\s*=\s*\{[^}]{0,600}\}", source, re.I | re.S):
        chunks.append(m.group(0))
    for chunk in chunks:
        for word in _EFFORT_LIT.findall(chunk):
            if word not in seen:
                seen.add(word)
                found.append(word)
    return found


def probe_jinja_thinking(source: str, template=None, *, can_close_think: bool = False) -> tuple[str, ...]:
    """Discover the thinking levels a Jinja chat template actually acts on by rendering a one-message probe.

    Returns an ordered tuple of level names (e.g. ('none', 'on'), ('none', 'low', 'high', 'xhigh'),
    ('none', 'minimal', 'low', 'medium', 'high', 'xhigh'), ('none', 'low', 'high', 'ultra'), or () when the
    template has no thinking support).  Duplicate aliases that produce the exact same rendered prompt (such as
    Inkling's 'max' == 'xhigh' or Qwen3's 'high' == 'xhigh') are collapsed to one level.
    """
    src = source or ""
    if template is None:
        if not src.strip():
            return ()
        try:
            template = _jinja_env().from_string(src)
        except Exception:  # noqa: BLE001 - malformed/unsupported template: fall back to markers
            if any(m in src for m in ("<|channel>thought", "enable_thinking", "<think>", "[THINK]", "reasoning_content")):
                return ("none", "on")
            return ()

    probe_msgs = [{"role": "user", "content": "hi"}]

    def render(**kw) -> str | None:
        try:
            return template.render(messages=probe_msgs, add_generation_prompt=True,
                                   bos_token="<bos>", eos_token="<eos>", **kw)
        except Exception:  # noqa: BLE001
            return None

    base = render()
    if base is None:
        return ()
    on_out = render(enable_thinking=True)
    off_out = render(enable_thinking=False)
    has_off = on_out is not None and off_out is not None and on_out != off_out

    candidates = list(_STD_LEVELS) + _extra_effort_candidates(src)

    def probe_efforts(extra_kw: dict) -> tuple[bool, list[str]]:
        sent = render(reasoning_effort=_PROBE_SENTINEL, **extra_kw)
        groups: OrderedDict[str, list[str]] = OrderedDict()
        for w in candidates:
            if extra_kw.get("enable_thinking") is True and w in ("none", "off"):
                continue
            out = render(reasoning_effort=w, **extra_kw)
            if out is None:
                continue
            groups.setdefault(out, []).append(w)

        if not any(out != sent for out in groups):
            return False, []

        off_via_effort = False
        chosen: list[str] = []
        for out, words in groups.items():
            if has_off and out == off_out:
                off_via_effort = True
                continue
            if out == sent:
                non_off = [w for w in words if w not in ("none", "off")]
                rep = next((w for w in non_off if re.search(rf"\b{re.escape(w)}\b", out)), None)
                if rep is None:
                    rep = next((w for w in non_off if re.search(rf"""['"]{re.escape(w)}['"]""", src)), None)
                if rep is not None:
                    chosen.append(rep)
                continue
            if all(w in ("none", "off") for w in words):
                off_via_effort = True
                continue
            rep = next((w for w in words if re.search(rf"\b{re.escape(w)}\b", out)), None) or words[0]
            chosen.append(rep)
        return off_via_effort, chosen

    off_eff, levels = probe_efforts({})
    if not levels and has_off and base == off_out:
        off_eff2, levels2 = probe_efforts({"enable_thinking": True})
        if levels2:
            off_eff, levels = off_eff or off_eff2, levels2

    if levels:
        order = {w: i for i, w in enumerate(candidates)}
        levels = sorted(dict.fromkeys(levels), key=lambda w: order.get(w, 999))
        return ("none", *levels) if (has_off or off_eff) else tuple(levels)

    if has_off:
        return ("none", "on")
    if can_close_think and (base.rstrip().endswith("<think>") or bool(re.search(r"set\s+enable_thinking\s*=\s*true", src))):
        return ("none", "on")
    return ()


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        env = _jinja_env()
        self.source = Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)
        # a Qwen template that sets enable_thinking = true itself opens <think> whatever it is told.  Thinking off (a
        # client's, or a forced tool call's) closes the block the way Qwen's template writes thinking off -
        # <think>\n\n</think>\n\n - so the prompt and the server's parser agree
        self.forced_thinking = bool(re.search(r"set\s+enable_thinking\s*=\s*true", self.source))
        # A Qwen template writes each tool as `tool | tojson`, and Qwen's reference render (transformers'
        # apply_chat_template) gets the tools in OpenAI's form - {"type": "function", "function": {...}} - so that is
        # how they go in.
        self.qwen = ("<|im_start|>" in self.source and "<function=" in self.source and "tool | tojson" in self.source)
        # ... and it keeps a past turn's thinking (reasoning_content) unless told preserve_thinking=false: a client that
        # sends the reasoning back gets the conversation as the model wrote it (the engine then goes on from it)
        self.keeps_thinking = self.qwen and ("preserve_thinking is undefined or preserve_thinking is true" in self.source
                                             or "preserve_thinking | default(true)" in self.source)
        # Qwen4's template (Qwen4-35B-A3B, unsloth's GGUF copy): reasoning_effort xhigh / high (its default) / low / off,
        # any other word an error, as is enable_thinking=true with off; it always writes the effort in a system line
        # and opens <think> (closed at once when off)
        self.qwen4_effort = self.qwen and "Supported efforts are xhigh, high, low and off" in self.source
        # Inkling 2 (thinkingmachines' own template, tools/ik2/chat_template.jinja): typed segments in place of tags -
        # <|content_thinking|>, <|content_text|>, a tool call <|message_model|>NAME<|content_invoke_tool_json|>{"name",
        # "args"}<|end_message|> - which InklingRewriter turns into what OutputParser reads; reasoning_effort by name
        # (none .. max, its effort_map) or a number; tool call arguments must be objects
        self.inkling = "<|content_invoke_tool_json|>" in self.source and "effort_map" in self.source
        # Gemma 4 (Google's template, tools/gemma4/chat_template.jinja: llama.cpp's google-gemma-4-31B-it.jinja, the same
        # as the GGUF's): turns <|turn>ROLE ... <turn|>, its thinking a channel - <|channel>thought\n...<channel|> -
        # turned on by <|think|> in the system turn (enable_thinking), a tool call
        # <|tool_call>call:NAME{key:<|"|>text<|"|>,n:3}<tool_call|>, after which the model writes <|tool_response>
        # and the result goes in its own turn.  No levels: on or off.  Gemma4Rewriter turns the output into what
        # OutputParser reads.
        self.gemma4 = "<|tool_call>call:" in self.source and "<|channel>thought" in self.source
        # Mistral 5 Nano (the GGUF's template): [MODEL_SETTINGS]{"reasoning_effort": low | high | max}[/MODEL_SETTINGS]
        # before the turns, low when told nothing; its thinking [THINK]...[/THINK] and its calls
        # [TOOL_CALLS]NAME[ARGS]{...} are read by MistralRewriter.  No level turns thinking off
        self.mistral = "[MODEL_SETTINGS]" in self.source and "[INST]" in self.source
        # the text that ends a tool call in this template's own form (the loop guard's block, _block_suffixes)
        self.call_end = G4_CALL_END if self.gemma4 else CALL_END
        probed = probe_jinja_thinking(self.source, self.template, can_close_think=True)
        # Mistral 5 Nano's template has low/high/max, and Mantissa turns thinking off via empty [THINK][/THINK]
        if self.mistral and "none" not in probed:
            probed = ("none", *(probed or ("low", "high", "max")))
        self._thinking_levels = probed

    @property
    def thinking_levels(self) -> tuple[str, ...]:
        """The thinking levels this template acts on, from off / shortest to longest (empty: the model does not think).
        Discovered by probing the compiled Jinja template once at load and exposed on /health."""
        return self._thinking_levels

    def opens_thinking(self, prompt: str) -> bool:
        """Whether a rendered prompt ends in an open thinking block."""
        return prompt.rstrip().endswith("<think>")

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        name = kwargs.pop("effort_name", None)   # (effort_kwargs: the client's own word for a level - Inkling's)
        if kwargs.get("reasoning_effort") == AUTO:   # "auto": the model's own default - the template is told nothing
            kwargs.pop("reasoning_effort")
            name = None
        if self.inkling:
            # thinking off is effort "none" (the template's 0); "minimal" is its own 0.1; a level it knows by name goes
            # as it is; none named: the template's default (0.9, its "high")
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if name == "minimal":
                kwargs["reasoning_effort"] = "minimal"
            elif off:
                kwargs["reasoning_effort"] = "none"
            elif level in INKLING_EFFORT:
                kwargs["reasoning_effort"] = level
            return self.template.render(messages=inkling_messages(messages), tools=tools,
                                        add_generation_prompt=add_generation_prompt, **kwargs)
        if self.gemma4:
            # on or off: any level is on, "none" (enable_thinking=false) off.  Its default when told nothing is off, so
            # the template is always told (the parser reads a turn as reasoning unless it is off); and always told the
            # same on every render, the history's too - its system turn's <|think|> depends on it
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs.pop("thinking_mode", None)
            off = off or level in ("none", "off", "no_think")
            kwargs.setdefault("bos_token", G4_BOS)
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=gemma4_messages(messages), tools=tools,
                                        add_generation_prompt=add_generation_prompt, enable_thinking=not off, **kwargs)
        if self.mistral:
            # the server's levels in its words: low, high, max; off and auto are its default, low
            kwargs.pop("enable_thinking", None)
            kwargs.pop("thinking_mode", None)
            level = kwargs.pop("reasoning_effort", None)
            if level in ("low", "high", "max"):
                kwargs["reasoning_effort"] = level
            # (rendered here, not by the GGUF's template: it drops the tools, so the model never saw them)
            return mistral_render(messages, tools, kwargs.get("reasoning_effort") or "low")
        if self.qwen4_effort:
            # the server's levels in Qwen4's words (low / high / max -> low / high / xhigh; auto or none named: its
            # default, high); thinking off as enable_thinking=false alone, which its template writes as off
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs.pop("thinking_mode", None)
            if off or level in ("none", "off", "no_think"):
                kwargs["enable_thinking"] = False
            elif level in QWEN4_EFFORT:
                kwargs["reasoning_effort"] = QWEN4_EFFORT[level]
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if name and name in self._thinking_levels and name not in ("none", "on"):
            # a template whose probe discovered this effort word (including "minimal" or a future model's custom word)
            kwargs.pop("enable_thinking", None)
            kwargs["reasoning_effort"] = name
        elif kwargs.get("reasoning_effort") in QWEN_EFFORT:
            kwargs["reasoning_effort"] = QWEN_EFFORT[kwargs["reasoning_effort"]]
        if add_generation_prompt:
            # The parser treats a generated turn as reasoning unless explicitly disabled. Pass
            # that same default to templates which use enable_thinking; templates which ignore it
            # remain unchanged.
            kwargs["enable_thinking"] = kwargs.get("enable_thinking") is not False
        if self.qwen and tools:
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        out = self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                   **kwargs)
        if self.forced_thinking and add_generation_prompt and kwargs.get("enable_thinking") is False and \
                out.endswith("<think>\n"):
            out += "\n</think>\n\n"
        return out

# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   ("text", "input_text", None))


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")

# Thinking levels: the server's own are Off, Low, High and Max.  Clients spell them many ways and everything maps onto
# those four: OpenAI's "medium" is High, "xhigh" is Max.  "auto" (or "default") is the model's own default: the
# template is told no level at all.
AUTO = "auto"
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None, "no_think": None,
          "on": AUTO, "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max",
          "auto": AUTO, "default": AUTO}
QWEN_EFFORT = {"low": "low", "high": "medium", "max": "xhigh"}   # the same levels in a Qwen3.x template's words
QWEN4_EFFORT = {"low": "low", "high": "high", "max": "xhigh", "xhigh": "xhigh"}   # ... and in Qwen4's
# the client's own word among these reaches a template that names its levels (effort_kwargs' "effort_name": Inkling's,
# binary "on" for on/off templates, or "minimal" where a template distinguishes it from off), the other templates get
# the four above
EFFORT_NAMES = ("on", "minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_WORDS = "none, auto, on, minimal, low, medium, high, xhigh or max"


def effort_level(value, extra=()) -> str | None:
    """A client's spelling -> the level's name (none / low / high / max, auto, or a word in `extra`); None when none
    is given or it is unknown."""
    if value is None or value == "":
        return None
    if value is False:
        return "none"
    key = str(value).strip().lower()
    if key in EFFORT:
        return EFFORT[key] or "none"
    return key if extra and key in extra else None


def effort_name(value, extra=()) -> str | None:
    """A client's spelling -> the level's own name (none / auto / on / minimal / low / medium / high / xhigh / max, or
    a word in `extra`); None when none is given or it is unknown."""
    level = effort_level(value, extra)
    if level is None:
        return None
    key = str(value).strip().lower()
    if key in EFFORT_NAMES or (extra and key in extra):
        return key
    return level


def effort_kwargs(value, extra=()) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash;
    `extra` accepts any custom effort level discovered on the active template (e.g. a future model's 'ultra')."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        if extra and key in extra:
            return {"reasoning_effort": key, "effort_name": key}
        raise ValueError(f"unknown reasoning effort {value!r}: use {EFFORT_WORDS}")
    level = EFFORT[key]
    if level is None:
        return {"enable_thinking": False, "effort_name": key} if key in EFFORT_NAMES else {"enable_thinking": False}
    name = effort_name(value, extra)
    return {"reasoning_effort": level} if name == level else {"reasoning_effort": level, "effort_name": name}


TOKEN_CAP_HINT = ('to cap the thinking in tokens, set "thinking_budget" (the dashboard\'s Thinking budget) - '
                  'reasoning_effort is not a token count')


def config_effort(value, extra=()):
    """A run config's reasoning_effort, checked before the model loads (#807) -> the value the server keeps: a named
    effort only.  ValueError says what is wrong; a number meant as tokens is pointed to thinking_budget."""
    if (type(value) is int or type(value) is float or
            isinstance(value, str) and value.strip().lstrip("+-").replace(".", "", 1).isdecimal()):
        raise ValueError(f"reasoning_effort is a level ({EFFORT_WORDS}), not a number: {TOKEN_CAP_HINT}")
    effort_kwargs(value, extra)
    return value


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K Low, under 8K High, else Max."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "high" if n < 8192 else "max"}


def _has_media(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as one string, the same forms as an image's: OpenAI
    {"type": "video_url", "video_url": {"url": ...}} (or "video_url": "..."), Responses-style
    {"type": "input_video", "video_url": ...}; Anthropic: {"type": "video", "source": {...}}."""
    if part.get("type") == "video":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no media (unchanged behaviour), otherwise the
    template's list form - text items and image / video items, in order - whose media items carry their source."""
    if not _has_media(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append({"type": "video", "source": _video_source(part)})
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages: list[dict]) -> list[tuple[str, str]]:
    """The (kind, source) of the conversation's media, "image" or "video", in prompt order - the order the
    template renders their markers in, so the order their embeddings are read in."""
    return [(item["type"], item["source"]) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


# A special token's text written INSIDE a message is that text, not the token.  The rendered prompt is encoded with the
# special literals parsed, so a user quoting "</think>", a file an agent reads that holds "<|user|>", or a tool result
# that prints "</tool_response>" handed the model a real end of thinking, a new turn or the end of the result.  Before
# the template is rendered every such literal in the messages and tools is swapped for a private-use character; the
# server turns them back into their text after rendering and encodes those spans as ordinary text
# (Tokenizer.encode(..., plain=spans)).  Only the literals the template itself writes stay special tokens.
LITERAL_MARK0 = 0xF0E00
# typed on purpose: "/nothink" in a user message turns thinking off for that turn, where a model was trained so
KEPT_LITERALS = {"/nothink"}
# a client replaying the model's own raw call text in an assistant message sends the tokens the model wrote
CALL_TAGS = {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"}


def literal_tags(specials) -> dict[str, str]:
    """{literal: its mark} for the tokenizer's special literals (both kinds), longest first as the tokenizer matches
    them - a literal inside a longer one is not marked before it.  {} without any (a tokenizer that has none)."""
    names = sorted({s for s in specials or () if s and s not in KEPT_LITERALS}, key=lambda s: (-len(s), s))
    return {s: chr(LITERAL_MARK0 + k) for k, s in enumerate(names)}


def _mark(text: str, tags: dict[str, str]) -> str:
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str]):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str]) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


def mark_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str]):
    """-> (messages, tools, changed): every special literal in the messages' and tools' text swapped for its mark.
    Nothing to mark: the same objects back and False - such a prompt renders and encodes exactly as before.
    An assistant message keeps the call tags it wrote (its raw call text, replayed) and, when its content opens with a
    whole <think>...</think> block (clients that send the reasoning inline), that one block's two tags: the template
    takes the reasoning apart at them.  Its structured tool_calls are data: everything in them is marked."""
    if not tags or (not _has_tag(messages, tags) and not _has_tag(tools, tags)):
        return messages, tools, False
    own = {t: v for t, v in tags.items() if t not in CALL_TAGS}
    out = []
    for m in messages:
        m = dict(m)
        assistant = m.get("role") == "assistant"
        content = m.get("content")
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, own if assistant and k != "tool_calls" else tags)
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = content[:i] + _mark(content[i:j], own) + "</think>" + _mark(content[j + len("</think>"):], own)
        out.append(m)
    return out, _mark_deep(tools, tags), True


_SAME = object()   # (LiteralMemo: nothing to mark in this text)


class LiteralMemo:
    """mark_literals by text (MANTISSA_PROMPT_MEMO): _mark's answers remembered per text, so a re-sent history costs a dict
    lookup a string instead of every literal searched in every string - a pure function of the text and the tags, the
    same result.  Two generations, cap characters a generation; the old one goes when the new one is full."""

    def __init__(self, tags: dict[str, str], cap: int = 48_000_000):
        self.tags, self.own = tags, {t: v for t, v in tags.items() if t not in CALL_TAGS}
        self.cap, self.chars = cap, 0
        self.new, self.old = ({}, {}), ({}, {})

    def _look(self, text: str, kind: int):
        hit = self.new[kind].get(text)
        if hit is None:
            hit = self.old[kind].get(text)
            if hit is None:
                out = _mark(text, self.own if kind else self.tags)
                hit = _SAME if out is text else out
            self.new[kind][text] = hit
            self.chars += len(text)
            if self.chars > self.cap:
                self.old, self.new, self.chars = self.new, ({}, {}), 0
        return hit

    def mark(self, text: str, kind: int = 0) -> str:
        hit = self._look(text, kind)
        return text if hit is _SAME else hit

    def deep(self, v, kind: int = 0):
        if isinstance(v, str):
            return self.mark(v, kind)
        if isinstance(v, dict):
            return {k: self.deep(x, kind) for k, x in v.items()}
        if isinstance(v, list):
            return [self.deep(x, kind) for x in v]
        return v

    def has(self, v) -> bool:
        if isinstance(v, str):
            return self._look(v, 0) is not _SAME
        if isinstance(v, dict):
            return any(self.has(x) for x in v.values())
        if isinstance(v, list):
            return any(self.has(x) for x in v)
        return False

    def mark_literals(self, messages: list[dict], tools: list[dict] | None):
        """mark_literals(messages, tools, self.tags), the same result."""
        if not self.tags or (not self.has(messages) and not self.has(tools)):
            return messages, tools, False
        out = []
        for m in messages:
            m = dict(m)
            assistant = m.get("role") == "assistant"
            content = m.get("content")
            for k, v in m.items():
                if k != "role":
                    m[k] = self.deep(v, 1 if assistant and k != "tool_calls" else 0)
            if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
                i, j = content.index("<think>") + len("<think>"), content.index("</think>")
                m["content"] = content[:i] + self.mark(content[i:j], 1) + "</think>" + self.mark(content[j + len("</think>"):], 1)
            out.append(m)
        return out, self.deep(tools, 0), True


def unmark_literals(prompt: str, tags: dict[str, str]) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with the marks turned back into their literals' text, and the (start, end) spans of those
    literals in it - the spans the tokenizer encodes as ordinary text."""
    marks = {v: k for k, v in tags.items()}
    if not marks:
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in re.finditer("[" + "".join(map(re.escape, marks)) + "]", prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict] | None) -> list[dict] | None:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list at the start of the prompt: one swap moved the shared prefix back to the system
    prompt and the whole conversation was read again.  A tool set's first request is left as sent (its prompt is what
    the client asked for); later ones with the same names in another order are put back in that first order.
    Duplicate or missing names, or fewer than two tools: as sent."""
    if not tools or len(tools) < 2:
        return tools
    names = [t.get("name") if isinstance(t, dict) else None for t in tools]
    if not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[t["name"]])


def _json_format_note(req: dict, messages: list[dict]) -> list[dict]:
    """response_format json_object / json_schema: the model is told to answer in JSON, with the schema when there is
    one (OpenAI's json_schema.schema, or llama.cpp's response_format.schema), as the Responses API tells it.  The
    answer is still held and its JSON sent alone at the end (server.openai_chunks); nothing checks it against the
    schema."""
    rf = req.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return messages
    spec = rf.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else rf.get("schema")
    return with_system_note(messages, json_instruction(schema if isinstance(schema, dict) else None))


_JSON_KINDS = {str: "a string", int: "a number", float: "a number", bool: "true or false", list: "a list",
               type(None): "null"}


def check_messages(req: dict, nonempty: bool = False) -> None:
    """A request's `messages` has the right shape: a list of objects, and with `nonempty` at least one, each with a
    role.  Else a ValueError in plain words (the server's 400).  Without it an empty list reached the chat template,
    whose error no handler covered, so the connection closed with no answer (Project Maya #1290); a list of strings
    stopped at an AttributeError.  `nonempty` is for the routes that always answer with a completion (Chat Completions,
    Anthropic's messages); the model API's /api/chat takes an empty list as a preload."""
    msgs = req.get("messages")
    if msgs is None:
        if nonempty:
            raise ValueError("`messages` must be a nonempty array of messages")
        return
    if not isinstance(msgs, list):
        raise ValueError(f"`messages` must be a list of messages, not {_JSON_KINDS.get(type(msgs), 'an object')}")
    if nonempty and not msgs:
        raise ValueError("`messages` must be a nonempty array of messages")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise ValueError(f"`messages[{i}]` must be an object (a message with its role and content), not "
                             f"{_JSON_KINDS.get(type(m), 'that')}")
        if nonempty and not isinstance(m.get("role"), str):
            raise ValueError(f"`messages[{i}]` has no role")


def openai_to_messages(req: dict, inkling: bool = False, extra_efforts=()) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs).  inkling (ChatTemplate.inkling):
    a tool call's id, a tool result's tool_call_id and a tool message's name go to the template too - Inkling 2's
    names a result's header <|message_tool|>NAME by them (without, the result reached the model with no tool's name;
    Project Maya's e2bae9e3).  Every other template's messages are unchanged."""
    check_messages(req)
    messages = []
    for m in req.get("messages", []):
        role = m.get("role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content")) if role in ("user", "tool", "assistant") else _text_of(m.get("content"))}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if inkling and role == "tool" and m.get("tool_call_id"):   # (Inkling 2 names a result by its call's id...)
            out["tool_call_id"] = m["tool_call_id"]
        if inkling and role == "tool" and m.get("name"):           # (... or by the tool's name the message gives)
            out["name"] = m["name"]
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", c)
                args = fn.get("arguments")
                if isinstance(args, str):               # the template requires a mapping, not a JSON string
                    args = json.loads(args) if args.strip() else {}
                calls.append({"function": {"name": fn.get("name"), "arguments": args or {}}})
                if inkling and c.get("id"):
                    calls[-1]["id"] = c["id"]
            out["tool_calls"] = calls
        if role == "assistant" and not out["content"] and not out.get("tool_calls") and not out.get("reasoning_content"):
            continue   # an empty turn is not rendered: a history of them teaches the model to answer with nothing
        messages.append(out)
    tools = stable_tool_order([t.get("function", t) if isinstance(t, dict) and t.get("type") == "function" else t
                               for t in req.get("tools") or []] or None)
    tc = req.get("tool_choice")
    if tc == "none":   # the tools stay declared to the client, but none is offered to the model
        tools = None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    kwargs.update(effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort"), extra_efforts))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v, extra_efforts))
    # "required" / a named function: the answer starts with the call (Service.prepare; from Strata #790)
    if tools and tc == "required":
        kwargs["_force_tool"] = ""
    elif tools and isinstance(tc, dict) and tc.get("type") == "function" and (tc.get("function") or {}).get("name"):
        kwargs["_force_tool"] = tc["function"]["name"]
    return _late_system_to_user(_json_format_note(req, messages)), tools, kwargs


def anthropic_to_messages(req: dict, inkling: bool = False, extra_efforts=()) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  inkling: as openai_to_messages
    (a tool_use's id and a tool_result's tool_use_id, as tool_call_id)."""
    check_messages(req)
    messages = []
    system = req.get("system")
    if system:
        text = _text_of(system)
        messages.append({"role": "system", "content": text})
    for m in req.get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_media(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls = [], [], []
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                call = {"function": {"name": block.get("name"), "arguments": block.get("input") or {}}}
                if inkling and block.get("id"):
                    call["id"] = block["id"]
                calls.append(call)
            elif kind == "tool_result":
                result = {"role": "tool", "content": _parts_of(block.get("content"))}
                if inkling and block.get("tool_use_id"):
                    result["tool_call_id"] = block["tool_use_id"]
                messages.append(result)
        if text or calls or reasoning:
            out = {"role": m["role"], "content": "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "parameters": t.get("input_schema", {})} for t in req.get("tools") or []] or None
    tools = stable_tool_order(tools)
    if isinstance(req.get("tool_choice"), dict) and req["tool_choice"].get("type") == "none":
        tools = None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort, extra_efforts))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    tc = req.get("tool_choice") if isinstance(req.get("tool_choice"), dict) else {}
    if tools and tc.get("type") == "any":            # a call is required: the answer starts with it
        kwargs["_force_tool"] = ""
    elif tools and tc.get("type") == "tool" and tc.get("name"):
        kwargs["_force_tool"] = tc["name"]
    return _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    namespace: str | None = None

    def to_openai(self, arguments: str | None = None) -> dict:
        """Keep qualified names for internal routing; expose the reference API shape."""
        namespace = self.namespace
        call = {"id": self.id, "type": "function", "function": {
            "name": self.name.split("::", 1)[-1] if namespace is not None else self.name,
            "arguments": json.dumps(self.arguments, ensure_ascii=False) if arguments is None else arguments}}
        if namespace is not None:
            call["namespace"] = namespace
        return call


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None
    complete: bool = True          # false when the model never closed the call's syntax
    logprobs: list | None = None   # a text event's tokens' OpenAI logprobs entries (a request that asked: Service.run)


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNC_START = "<function="                       # Qwen's form: <function=NAME><parameter=P>V</parameter>...</function>
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"   # the keyed form: NAME<arg_key>K</arg_key><arg_value>V</arg_value>...
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"


def _schema_types(schema, root, depth: int = 0) -> set | None:
    """The JSON types a parameter schema admits ("string", "number", "null"...), or None when it does not say (no type,
    a $ref it cannot follow).  It reads what MCP servers and harnesses generate besides a plain "type": a list of
    types, anyOf/oneOf/allOf (Pydantic's optional field is anyOf string or null), an enum or a const, and a local $ref
    into the tool's own $defs (Pydantic's enums)."""
    if not isinstance(schema, dict) or depth > 8:
        return None
    ref = schema.get("$ref")
    if isinstance(ref, str):
        node = root
        for part in ref.removeprefix("#/").split("/") if ref.startswith("#/") else [None]:
            node = node.get(part) if isinstance(node, dict) and part is not None else None
        return _schema_types(node, root, depth + 1)
    t = schema.get("type")
    if isinstance(t, str):
        return {t}
    if isinstance(t, list) and t and all(isinstance(x, str) for x in t):
        return set(t)
    for key in ("enum", "const"):
        if key in schema:
            values = schema[key] if key == "enum" and isinstance(schema[key], list) else [schema[key]]
            kinds = {_JSON_TYPE.get(type(v)) for v in values}
            return None if not values or None in kinds else kinds
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list) and schema[key]:
            kinds = [_schema_types(s, root, depth + 1) for s in schema[key]]
            return None if any(k is None for k in kinds) else set().union(*kinds)
    if isinstance(schema.get("allOf"), list):
        kinds = [k for k in (_schema_types(s, root, depth + 1) for s in schema["allOf"]) if k is not None]
        return set.intersection(*kinds) if kinds else None
    return None


_JSON_TYPE = {str: "string", bool: "boolean", int: "integer", float: "number", list: "array", dict: "object",
              type(None): "null"}


def _declared_type(schema, root=None):
    """A parameter schema's type for decoding: "string" when every value it admits besides null is a string (a plain
    "type": "string", ["string", "null"], Pydantic's anyOf string or null, an enum of strings), else its "type" when it
    has one, else what _schema_types reads (a set, or None).  A string's value is passed on as the model wrote it: "42"
    or "true" stays text, as the tool's schema asks (decoded, the client's check refused the call)."""
    kinds = _schema_types(schema, root if root is not None else schema)
    if kinds and kinds - {"null"} == {"string"}:
        return "string"
    t = (schema or {}).get("type") if isinstance(schema, dict) else None
    return t if isinstance(t, str) else kinds


def _arg_value(value: str, declared) -> object:
    """A parameter's text as the client gets it: as written when the schema says string, else JSON-decoded when it
    parses (numbers, booleans, objects, arrays), else as written.  Models write a few values Python's way: True/False
    for a boolean, and an object or a list with single quotes, which JSON does not read; those are read when the schema
    asks for that type (else the client's check refused the call)."""
    if declared == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        pass
    kinds = {declared} if isinstance(declared, str) else (declared or set())
    s = value.strip()
    if "boolean" in kinds and s in ("True", "False"):
        return s == "True"
    if kinds & {"object", "array"} and s[:1] in "{[" and s:
        try:
            v = ast.literal_eval(s)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return value
        if isinstance(v, (dict, list)):
            try:
                return json.loads(json.dumps(v))      # (only what JSON can carry: a set or bytes stay text)
            except (TypeError, ValueError):
                return value
    return value


PARAM_END = "</parameter>"
_PARAM_NEXT = ("<parameter=", "</function>")      # what may follow a </parameter> that closes a value


def param_end(rest: str, final: bool = True) -> tuple[int, bool]:
    """Where the `</parameter>` that closes a Qwen value starts in `rest` (the text after `<parameter=P>`): (index,
    False); (index, True) when what follows the one at index has not arrived yet (streaming: wait there); (-1, False)
    when there is none.  Qwen's format has no escaping, so a value may hold the tag itself (an XML file, code that
    writes it): a `</parameter>` closes the value only when the next `<parameter=` or the `</function>` follows it
    (whitespace between), or - `final`, the whole call body read - the body's end.  The reference parser closed at the
    first one and cut such a value there (Qwen/Qwen4-35B-A3B discussion #72, the same fix).  Final, with no
    `</parameter>` followed that way: the first one, as before (a call written some other way keeps its old reading)."""
    first, at = rest.find(PARAM_END), rest.find(PARAM_END)
    while at >= 0:
        after = rest[at + len(PARAM_END):].lstrip()
        if after.startswith(_PARAM_NEXT):
            return at, False
        if not after:
            return at, not final
        if not final and any(t.startswith(after) for t in _PARAM_NEXT):
            return at, True                 # (a tag still arriving)
        at = rest.find(PARAM_END, at + 1)
    return (first, False) if final else (-1, False)


def call_name(body: str) -> str:
    """The tool name of a call body (the text between <tool_call> and </tool_call>), in either form."""
    body = body.strip()
    if body.startswith(FUNC_START):
        return body[len(FUNC_START):].split(">", 1)[0]
    return body.split("<", 1)[0].strip()


class MalformedToolCall(ValueError):
    """A call body that does not parse.  The message (what the client sees) keeps its first 80 characters; `body` is the
    whole of it, for the server's log: a thinking budget that cuts a call off mid-way is read from the end (#613)."""

    def __init__(self, body: str):
        super().__init__("malformed tool call: " + body[:80])
        self.body = body


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """A call body -> ToolCall, in the keyed form (`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`, what
    InklingRewriter writes) or Qwen's (`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>`).  Values are
    JSON-decoded when the tool's schema says the parameter is not a string (or, without a schema, when they parse as
    JSON objects/arrays/numbers/booleans)."""
    body = body.strip()
    params = (schema or {}).get("parameters") or {}
    props = params.get("properties") or {}
    if not body.startswith(FUNC_START):
        name = call_name(body)
        rest = body[len(body.split("<", 1)[0]):]
        if not name or not (rest == "" or rest.lstrip().startswith(ARG_KEY)):
            raise MalformedToolCall(body)
        args = {}
        while ARG_KEY in rest:
            rest = rest[rest.index(ARG_KEY) + len(ARG_KEY):]
            end = rest.find(ARG_KEY_END)
            if end < 0:
                raise MalformedToolCall(body)
            key, rest = rest[:end].strip(), rest[end + len(ARG_KEY_END):]
            v0 = rest.find(ARG_VAL)
            if v0 < 0 or rest[:v0].strip():
                raise MalformedToolCall(body)
            rest = rest[v0 + len(ARG_VAL):]
            end = rest.find(ARG_VAL_END)
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + len(ARG_VAL_END):] if end >= 0 else ""
            args[key] = _arg_value(value, _declared_type(props.get(key), params))
        return ToolCall(name=name, arguments=args)
    if ">" not in body:
        raise MalformedToolCall(body)
    name = body[len(FUNC_START):body.index(">")]
    rest = body[body.index(">") + 1:]
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        close = rest.find(">")
        if close < 0 or "<" in rest[:close]:     # an unclosed <parameter= tag: malformed, as the other cases (#706)
            raise MalformedToolCall(body)
        pname = rest[:close]
        rest = rest[close + 1:]
        end, _ = param_end(rest)
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = _arg_value(value, _declared_type(props.get(pname), params))
    return ToolCall(name=name, arguments=args)


THINK_AGAIN = "\x00think\x00"   # InklingRewriter -> OutputParser: a reasoning block opens (never in model text)


INKLING_EFFORT = ("none", "minimal", "low", "medium", "high", "xhigh", "max")   # (its template's effort_map)


def inkling_messages(messages: list[dict]) -> list[dict]:
    """The messages as Inkling 2's template takes them: a tool call's arguments an object (it refuses a JSON string),
    no None content, a developer message a system one, reasoning as reasoning_content."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = copy.deepcopy(tc)
                fn = tc.setdefault("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except ValueError:
                        fn["arguments"] = {"_raw": args}
                elif args is None:
                    fn["arguments"] = {}
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


INK_THINK, INK_TEXT, INK_CALL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
INK_MODEL, INK_END, INK_EOS = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
INK_OTHER_TEXT = ("<|content_tool_error|>", "<|content_invoke_tool_text|>")


class InklingRewriter:
    """Inkling 2's output rewritten, as it streams, into what OutputParser reads (the keyed tool-call form with JSON
    values).  The model writes typed segments: <|content_thinking|> opens reasoning
    (THINK_AGAIN), <|content_text|> (and the tool-error / text-invoke kinds) opens answer text (</think> while
    reasoning is open), and a tool call is <|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}
    <|end_message|>, which goes out whole at its end as <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>..
    </tool_call> with V JSON.  What stands between segments (the tool's name after <|message_model|>, <|end_message|>)
    is dropped.  A mark split across deltas is held until it is whole."""

    MARKS = (INK_THINK, INK_TEXT, INK_CALL, INK_MODEL, INK_END, INK_EOS) + INK_OTHER_TEXT

    # A long call goes out as it is written: past STREAM_AFTER characters of a body in the usual shape
    # ({"name": "..", "args": {..), its name and then its arguments piece by piece (string values as the model writes
    # them, JSON-quoted, OutputParser's rewriter path), so a client sees a file the model writes into write_file grow
    # instead of nothing for minutes.  A shorter call, or one in another shape, still goes out whole at its end (a
    # malformed one as its text).
    STREAM_AFTER = 1024
    _STRICT_HEAD = re.compile(r'\s*\{\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"args"\s*:\s*\{')
    _KEY = re.compile(r'"((?:[^"\\]|\\.)*)"')

    def __init__(self, thinking: bool = True):
        self.buf = ""
        self.mode = "lead"           # lead (before any segment) | think | text | name | call | between
        self.open = thinking         # the parser is in its reasoning state (it starts there when thinking)
        self.name = ""
        self.body = ""
        self.repaired = 0            # calls read from the loose shapes (_loose)
        self._stream_reset()

    def _stream_reset(self):
        # the call being streamed: None (not yet, or a short one), "whole" (another shape: at its end), else where the
        # reading of its arguments is - key, colon, value, str (inside a string value), raw (another value), after
        # (the arguments closed), bad (they went wrong half-way: closed as they stand at the end)
        self.sstate, self.spos, self.skey, self.sesc, self.sraw = None, 0, "", False, 0

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            hits = [(i, m) for m in self.MARKS for i in (self.buf.find(m),) if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self._text(self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i, m = min(hits)
            if i:
                out.append(self._text(self.buf[:i]))
            self.buf = self.buf[i + len(m):]
            out.append(self._mark(m))
        return "".join(out)

    def _text(self, s: str) -> str:
        if self.mode == "name":
            self.name += s
            return ""
        if self.mode == "call":
            self.body += s
            if self.sstate is None and len(self.body) >= self.STREAM_AFTER:
                m = self._STRICT_HEAD.match(self.body)
                if m is None:
                    self.sstate = "whole"
                    return ""
                self.sstate, self.spos = "key", m.end()
                return self._close() + CALL_START + json.loads('"' + m.group(1) + '"') + self._stream_more()
            return self._stream_more() if self.sstate not in (None, "whole") else ""
        if self.mode == "lead":      # (no segment opened: a model that answers plainly)
            self.mode = "text" if s.strip() else "lead"
            return (self._close() + s) if self.mode == "text" else ""
        return s if self.mode in ("think", "text") else ""

    def _close(self) -> str:
        if self.open:
            self.open = False
            return "</think>"
        return ""

    def _mark(self, m: str) -> str:
        if m == INK_THINK:
            self.mode = "think"
            if self.open:
                return ""
            self.open = True
            return THINK_AGAIN
        if m == INK_TEXT or m in INK_OTHER_TEXT:
            self.mode = "text"
            return self._close()
        if m == INK_MODEL:
            self.mode, self.name = "name", ""
            return ""
        if m == INK_CALL:
            self.mode, self.body = "call", ""
            self._stream_reset()
            return ""
        out = self._end_call() if self.mode == "call" else ""
        self.mode = "between"          # <|end_message|> / the end of sampling: the segment is over
        return out

    def finish(self) -> str:
        """The end of the answer: a mark's partial text held back is text; a call still open goes out as far as it is
        whole (an unfinished one as its text)."""
        rest, self.buf = self.buf, ""
        out = self._text(rest)
        if self.mode == "call":
            out += self._end_call()
            self.mode = "between"
        return out

    def _end_call(self) -> str:
        """The call's end (its <|end_message|>, or the answer's): a streamed one closed, else the whole call."""
        if self.sstate in (None, "whole"):
            return self._call()
        out = self._stream_more()
        if self.sstate == "str":          # (cut off inside a string value: closed where it stands)
            out += '"' + ARG_VAL_END
        elif self.sstate == "raw":
            out += json.dumps(self.body[self.sraw:].strip()).replace("<", "\\u003c") + ARG_VAL_END
        self._stream_reset()
        return out + CALL_END

    def _stream_more(self) -> str:
        """What more of a streamed call's arguments the body now holds, in OutputParser's keyed form with JSON values."""
        out, b = [], self.body
        while self.sstate not in ("after", "bad"):
            while self.spos < len(b) and b[self.spos] in " \t\r\n" and self.sstate != "str":
                self.spos += 1
            if self.spos >= len(b):
                break
            c = b[self.spos]
            if self.sstate == "key":
                if c == ",":
                    self.spos += 1
                elif c == "}":
                    self.spos += 1
                    self.sstate = "after"
                elif c == '"':
                    m = self._KEY.match(b, self.spos)
                    if m is None:
                        break             # (the key still arriving)
                    self.skey, self.spos, self.sstate = json.loads(m.group(0)), m.end(), "colon"
                else:
                    self.sstate = "bad"
            elif self.sstate == "colon":
                if c != ":":
                    self.sstate = "bad"
                    break
                self.spos += 1
                self.sstate = "value"
            elif self.sstate == "value":
                out.append(ARG_KEY + self.skey + ARG_KEY_END + ARG_VAL)
                if c == '"':
                    out.append('"')
                    self.spos += 1
                    self.sstate, self.sesc = "str", False
                else:
                    self.sstate, self.sraw = "raw", self.spos
            elif self.sstate == "str":
                start, i = self.spos, self.spos
                while i < len(b):
                    ch = b[i]
                    if self.sesc:
                        self.sesc = False
                    elif ch == "\\":
                        self.sesc = True
                    elif ch == '"':
                        break
                    i += 1
                out.append(b[start:i].replace("<", "\\u003c"))   # ("<" stands only in strings: no tag in the value)
                self.spos = i
                if i >= len(b):
                    break                 # (the string goes on)
                out.append('"' + ARG_VAL_END)
                self.spos += 1
                self.sstate = "key"
            elif self.sstate == "raw":
                try:
                    _, end = json.JSONDecoder().raw_decode(b, self.sraw)
                except ValueError:
                    break                 # (not whole yet)
                if end >= len(b):
                    break                 # (a number may still go on)
                out.append(b[self.sraw:end].replace("<", "\\u003c") + ARG_VAL_END)
                self.spos, self.sstate = end, "key"
        return "".join(out)

    # The call's JSON as Inkling-2-Mini sometimes writes it: {"name":"read_file"args":{...}} - the comma and the quote
    # before "args" left out (its own top pick there on some prompts, llama.cpp's too: llama.cpp's chat endpoint hides
    # it with its tool-call grammar) - or, sampled, a stray token in their place, or no "args" key at all.  The call's
    # JSON is only ever {"name": .., "args": {..}} and the name is whole, so the first JSON object after it (or its
    # members written without the opening brace) is read as the arguments; anything after them but the closing brace
    # makes it text, as does a body cut off inside.  The name alone: the call with no arguments (the client's tool
    # then says what is missing, where text would end an agent's turn).
    _HEAD = re.compile(r'\s*\{\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
    _ARGS_KEY = re.compile(r'\s*(?:,\s*)?"?args"?\s*:\s*')
    _JUNK = re.compile(r'[^{}"\[\]]{0,8}"?\s*:?\s*')   # (a stray token or two where ,"args": belongs)
    _TAIL = re.compile(r"\s*\}?\s*")

    def _loose(self):
        """(name, args) from a call body json.loads refused, when it is one of the shapes above; else None."""
        m = self._HEAD.match(self.body)
        if not m:
            return None
        name, rest = json.loads('"' + m.group(1) + '"'), self.body[m.end():]
        if self._TAIL.fullmatch(rest):
            return name, {}
        k = self._ARGS_KEY.match(rest) or self._JUNK.match(rest)
        at = rest[k.end():]
        dec = json.JSONDecoder()
        for text in ((at,) if at.startswith("{") else ("{" + at,) if at.startswith('"') else ()):
            try:
                args, end = dec.raw_decode(text)
            except ValueError:
                return None
            if isinstance(args, dict) and self._TAIL.fullmatch(text[end:]):
                return name, args
        return None

    def _call(self) -> str:
        try:
            j = json.loads(self.body)
            name = (j.get("name") if isinstance(j, dict) else None) or self.name.strip()
            args = (j.get("args") if isinstance(j, dict) else None) or {}
            if not name or not isinstance(args, dict):
                raise ValueError(self.body)
        except ValueError:
            loose = self._loose()
            if loose is None or not (loose[0] or self.name.strip()):
                return self._close() + self.body   # (not a call the parser can read: its text, as the answer's)
            name, args = loose[0] or self.name.strip(), loose[1]
            self.repaired += 1
        val = lambda v: json.dumps(v, ensure_ascii=False).replace("<", "\\u003c")   # ("<" occurs in strings only)
        return (self._close() + CALL_START + name +
                "".join(ARG_KEY + k + ARG_KEY_END + ARG_VAL + val(v) + ARG_VAL_END for k, v in args.items()) + CALL_END)


# ------------------------------------------------------------------------------------------------ Mistral 5 Nano
MS_THINK, MS_THINK_END = "[THINK]", "[/THINK]"               # the thinking: [THINK]...[/THINK]
MS_CALLS, MS_ARGS = "[TOOL_CALLS]", "[ARGS]"                 # a call: [TOOL_CALLS]NAME[ARGS]{...}
MS_BOS, MS_EOS = "<s>", "</s>"                               # its text's start, and where its turn ends


class MistralRewriter(InklingRewriter):
    """Mistral 5 Nano's output rewritten, as it streams, into what OutputParser reads - InklingRewriter's work with
    Mistral's marks.  [THINK] opens the reasoning and [/THINK] closes it; a call is [TOOL_CALLS]NAME[ARGS]{JSON
    arguments}, several calls one after the other, each read as InklingRewriter reads {"name": NAME, "args": {...}}
    (whole at its end, or piece by piece once it is long).  The answer's end, </s>, ends a call still open."""

    MARKS = (MS_THINK, MS_THINK_END, MS_CALLS, MS_ARGS, MS_EOS)

    def _mark(self, m: str) -> str:
        out = self._end_call() if self.mode == "call" else ""
        if m == MS_THINK:
            self.mode = "think"
            if self.open:
                return out
            self.open = True
            return out + THINK_AGAIN
        if m == MS_THINK_END:
            self.mode = "text"
            return out + self._close()
        if m == MS_CALLS:
            self.mode, self.name = "name", ""
            return out
        if m == MS_ARGS:
            name = self.name.strip()
            self.mode, self.body = "call", ""
            self._stream_reset()
            return out + self._text('{"name": %s, "args": ' % json.dumps(name))
        self.mode = "between"           # </s>
        return out

    def _end_call(self) -> str:
        """The call's end: its arguments' object closed in the {"name", "args"} body InklingRewriter reads."""
        out = self._text("}")
        return out + super()._end_call()

    def _text(self, s: str) -> str:
        if self.mode == "between" and s.strip():      # (text after a call, with no mark: the answer's)
            self.mode = "text"
            return self._close() + s
        return super()._text(s)


MS_IMG = "[IMG]"   # a picture, one marker: the server makes it its rows' [IMG]s and [IMG_END]


def mistral_render(messages: list[dict], tools: list[dict] | None, effort: str = "low") -> str:
    """Mistral 5 Nano's prompt as Mistral's own tokenizer writes it (mistral-common's InstructTokenizerV15, which
    unsloth's GGUF template mirrors; AtomicChat's has no tools and no tool turns, so neither template is used): the
    tools as [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS] and then [MODEL_SETTINGS] just before the first user message, a
    past call as the model writes it ([TOOL_CALLS]NAME[ARGS]{...}</s>) and a tool's result as
    [TOOL_RESULTS]...[/TOOL_RESULTS] on its own, no [INST].  One system message at the start (the others joined to
    it), a past answer without its thinking.  A picture in a user message or a tool's result is [IMG] where it
    stands; a user turn's one picture, after its text, goes before the text, as mistral-common moves it."""
    system, turns = [], []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        parts = [content or ""] if isinstance(content, str) or content is None else \
            [MS_IMG if p.get("type") == "image" and role in ("user", "tool") else p.get("text", "")
             for p in content if isinstance(p, dict)]
        parts = [x for x in parts if x]
        if role in ("system", "developer"):
            system.append("".join(parts))
            continue
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                args = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                parts.append(MS_CALLS + str(fn.get("name") or "") + MS_ARGS + args)
        elif role != "tool":
            role = "user"
        if turns and turns[-1]["role"] == role and role != "tool":   # (two turns of one side in a row: one turn)
            prev = turns[-1]["parts"]
            if role == "user" and prev and prev[-1] != MS_IMG and parts and parts[0] != MS_IMG:
                parts[0] = "\n\n" + parts[0]                      # (text after text: a blank line between them)
            prev += parts
        else:
            turns.append({"role": role, "parts": parts})
    for t in turns:
        ps = t["parts"]
        if t["role"] == "user" and ps.count(MS_IMG) == 1 and len(ps) > 1 and ps[-1] == MS_IMG:
            ps.insert(0, ps.pop())
        t["content"] = "".join(ps)
    if effort not in ("low", "high", "max"):
        effort = "low"
    out = [MS_BOS]
    if system:
        out.append("[SYSTEM_PROMPT]" + "\n\n".join(system) + "[/SYSTEM_PROMPT]")
    specs = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        specs.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                       "parameters": fn.get("parameters") or {}}})
    head = ("[AVAILABLE_TOOLS]" + json.dumps(specs, ensure_ascii=False) + "[/AVAILABLE_TOOLS]" if specs else "") + \
        '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]'
    first_user = next((i for i, t in enumerate(turns) if t["role"] == "user"), -1)
    if first_user < 0:   # (no user message: the settings after the system prompt)
        out.append(head)
    for i, t in enumerate(turns):
        if t["role"] == "user":
            if i == first_user:
                out.append(head)
            out.append("[INST]" + t["content"] + "[/INST]")
        elif t["role"] == "tool":
            out.append("[TOOL_RESULTS]" + t["content"] + "[/TOOL_RESULTS]")
        else:
            out.append(t["content"] + MS_EOS)
    return "".join(out)


# ------------------------------------------------------------------------------------------------ Gemma 4
G4_BOS = "<bos>"
G4_CHANNEL, G4_CHANNEL_END = "<|channel>", "<channel|>"      # the thinking: <|channel>thought\n...<channel|>
G4_CALL, G4_CALL_END = "<|tool_call>", "<tool_call|>"        # a call: <|tool_call>call:NAME{k:v,...}<tool_call|>
G4_QUOTE = '<|"|>'                                            # a string's quotes inside a call: <|"|>text<|"|>
G4_RESPONSE, G4_TURN_END, G4_EOS = "<|tool_response>", "<turn|>", "<eos>"   # where its turn (or its part) ends


def gemma4_messages(messages: list[dict]) -> list[dict]:
    """The messages as Gemma 4's template takes them: a tool call's arguments an object (it writes a string as it is,
    between the call's braces - OpenAI's JSON string would come out as {{"city": ...}}), no None content."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = copy.deepcopy(tc)
                fn = tc.setdefault("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except ValueError:
                        fn["arguments"] = {"_raw": args}
                    if not isinstance(fn["arguments"], dict):
                        fn["arguments"] = {"value": fn["arguments"]}
                elif args is None:
                    fn["arguments"] = {}
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


class Gemma4Rewriter(InklingRewriter):
    """Gemma 4's output rewritten, as it streams, into what OutputParser reads - InklingRewriter's work with Gemma's
    marks.  <|channel> opens the reasoning (its channel's name, "thought", up to the line's end, dropped), <channel|>
    closes it, and a call <|tool_call>call:NAME{key:<|"|>text<|"|>,n:3,o:{k:[1,2]}}<tool_call|> - Gemma's own notation:
    keys bare, strings between <|"|> marks, the rest as JSON writes it - is turned into JSON as it comes
    ({"name": NAME, "args": {...}}, read by InklingRewriter: whole at its end, or piece by piece once it is long).  A
    call the notation does not read goes out as the text the model wrote.  Text after a call (no mark before it) is
    answer text."""

    MARKS = (G4_CHANNEL, G4_CHANNEL_END, G4_CALL, G4_CALL_END, G4_QUOTE)

    def __init__(self, thinking: bool = True):
        super().__init__(thinking)
        self._g4_reset()

    def _g4_reset(self):
        self.ghead = ""          # the call's text before its arguments' "{" (call:NAME)
        self.gstack = None       # None: before the arguments; then the open containers, [kind "o"|"a", state]; [] done
        self.gtok = ""           # a bare key or value being read, or a quoted key
        self.gquote = None       # inside <|"|>...<|"|>: "key" or "val"
        self.gbad = False        # the notation went wrong: the call is its text (graw)
        self.graw = ""           # the call's text as written
        self.chan = None         # (mode "chan") the channel's name being read

    # -------------------------------------------------------------------------------------------- the stream
    def _text(self, s: str) -> str:
        if self.mode == "chan":
            self.chan += s
            if "\n" not in self.chan:
                return ""
            self.mode = "think"
            s, self.chan = self.chan.split("\n", 1)[1], None
            return s
        if self.mode == "call":
            self.graw += s
            return super()._text(self._g4(s))
        if self.mode == "between" and s.strip():      # (text after a call, with no mark: the answer's)
            self.mode = "text"
            return self._close() + s
        return super()._text(s)

    def _mark(self, m: str) -> str:
        if m == G4_QUOTE:
            if self.mode != "call":
                return self._text(m)                   # (the mark's text outside a call: as written)
            self.graw += m
            return super()._text(self._g4_quote())
        out = ""
        if self.mode == "call" and m != G4_CALL_END:   # (another mark inside a call: the call ends there)
            out = self._end_call()
            self.mode = "between"
        if m == G4_CHANNEL:
            self.mode, self.chan = "chan", ""
            if self.open:
                return out
            self.open = True
            return out + THINK_AGAIN
        if m == G4_CHANNEL_END:
            self.mode = "text"
            return out + self._close()
        if m == G4_CALL:
            self.mode, self.name, self.body = "call", "", ""
            self._stream_reset()
            self._g4_reset()
            return out
        if self.mode == "call":                        # <tool_call|>
            out = self._end_call()
        self.mode = "between"
        return out

    def finish(self) -> str:
        if self.mode == "chan":                        # (the answer ended inside the channel's name)
            self.mode, self.chan = "think", None
        return super().finish()

    def _call(self) -> str:
        try:
            j = json.loads(self.body) if not self.gbad and self.gstack == [] else None
        except ValueError:
            j = None
        if not isinstance(j, dict) or not j.get("name") or not isinstance(j.get("args"), dict):
            return self._close() + self.graw           # (not a call the parser can read: its text)
        return super()._call()

    # -------------------------------------------------------------------------------------------- the notation
    def _g4(self, s: str) -> str:
        """Gemma's call text (quotes aside: _g4_quote) -> the JSON it stands for, as far as it goes."""
        if self.gbad:
            return ""
        if self.gquote == "val":
            return json.dumps(s, ensure_ascii=False)[1:-1]
        if self.gquote == "key":
            self.gtok += s
            return ""
        out = []
        for ch in s:
            if self.gbad:
                break
            out.append(self._g4_char(ch))
        return "".join(out)

    def _g4_char(self, ch: str) -> str:
        if self.gstack is None:                        # call:NAME up to the arguments' "{"
            if ch != "{":
                self.ghead += ch
                return ""
            name = self.ghead.strip()
            name = name[len("call:"):] if name.startswith("call:") else name
            if not name:
                self.gbad = True
                return ""
            self.name, self.gstack = name, [["o", "key"]]
            return '{"name": ' + json.dumps(name, ensure_ascii=False) + ', "args": {'
        if not self.gstack:                            # (after the arguments: nothing more is read)
            if not ch.isspace():
                self.gbad = True
            return ""
        top = self.gstack[-1]
        st = top[1]
        if st == "kname":                              # a bare key, up to its ":"
            if ch != ":":
                self.gtok += ch
                return ""
            top[1] = "value"
            return json.dumps(self.gtok.strip(), ensure_ascii=False) + ":"
        if st == "kcolon":                             # after a quoted key
            if ch.isspace():
                return ""
            if ch != ":":
                self.gbad = True
                return ""
            top[1] = "value"
            return json.dumps(self.gtok, ensure_ascii=False) + ":"
        if st == "bare":                               # a number, true, false, null - up to what ends it
            if ch not in ",}]":
                self.gtok += ch
                return ""
            top[1] = "after"
            return self._g4_bare(self.gtok) + self._g4_char(ch)
        if ch.isspace():
            return ""
        if st == "key":
            if ch == "}":
                return self._g4_close(top)
            self.gtok, top[1] = ch, "kname"
            return ""
        if st == "value":
            if ch == "]" and top[0] == "a":
                return self._g4_close(top)
            top[1] = "after"
            if ch == "{":
                self.gstack.append(["o", "key"])
                return "{"
            if ch == "[":
                self.gstack.append(["a", "value"])
                return "["
            self.gtok, top[1] = ch, "bare"
            return ""
        # "after": a value read - a comma, or its container's end
        if ch == ",":
            top[1] = "key" if top[0] == "o" else "value"
            return ","
        if ch == ("}" if top[0] == "o" else "]"):
            return self._g4_close(top)
        self.gbad = True
        return ""

    def _g4_close(self, top) -> str:
        self.gstack.pop()
        out = "}" if top[0] == "o" else "]"
        return out + ("}" if not self.gstack else "")   # (the arguments' end closes the call's JSON too)

    def _g4_quote(self) -> str:
        if self.gbad:
            return ""
        if self.gquote == "val":
            self.gquote = None
            return '"'
        if self.gquote == "key":
            self.gquote = None
            self.gstack[-1][1] = "kcolon"
            return ""
        top = self.gstack[-1] if self.gstack else None
        if top is not None and top[1] == "key":
            self.gquote, self.gtok = "key", ""
            return ""
        if top is not None and top[1] == "value":
            self.gquote, top[1] = "val", "after"
            return '"'
        self.gbad = True
        return ""

    @staticmethod
    def _g4_bare(tok: str) -> str:
        t = tok.strip()
        if t == "None":                                # (the template writes a null as Python's word)
            return "null"
        try:
            v = json.loads(t)
        except ValueError:
            return json.dumps(t, ensure_ascii=False)   # (a word the notation leaves bare: a string)
        return t if not isinstance(v, str) else json.dumps(t, ensure_ascii=False)


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 strict_tools: bool = False, single_tool: bool = False, token_only_end: bool = False,
                 inkling: bool = False, gemma4: bool = False, mistral: bool = False):
        self.state = "reasoning" if thinking else "content"
        # token_only_end: the vocabulary has the end of thinking as a token, so only that token closes the
        # reasoning - the text "</think>" in it does not (a model that quotes the tag while it talks about it, as in
        # the server's own code, would have its reasoning cut there and spill into the answer).  The server closes it
        # through close_reasoning(), at the token.  A template that spells the end as text (Qwen's) keeps the text
        # search.
        self.token_only_end = token_only_end
        # Inkling 2's typed segments, rewritten into the keyed call form (InklingRewriter): it sends JSON values, so
        # the parser takes them without the tools' schemas
        # (Gemma 4's thinking channel and its own call notation the same way: Gemma4Rewriter)
        self.rewriter = Gemma4Rewriter(thinking) if gemma4 else InklingRewriter(thinking) if inkling else \
            MistralRewriter(thinking) if mistral else None
        self.buf = ""
        self._call_resume = 0        # where the CALL_END search in call state resumes (see _feed)
        self.lead = False
        self.schemas = {} if inkling or gemma4 or mistral else {t.get("name"): t for t in tools or []}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        self.strict_tools, self.single_tool, self.finished = strict_tools, single_tool, False
        # the answer text that has gone out, followed to tell a call from a quoted one (Strata #1058): the open code
        # fence, the current line, and the backticks of the current paragraph
        self.fence, self.line, self.ticks = "", "", 0
        self.malformed: list[str] = []   # the bodies of calls that did not parse (#613), for the server's log
        self._reset_scan()

    def _track(self, text: str) -> str:
        """Follow answer text that goes out (see fence above).  Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                self.line += part
        return text

    def _in_code(self) -> bool:
        """The answer so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def in_code_after(self, text: str) -> bool:
        """Would `text` - the text held back from the stop-marker scan, which has not been fed yet - leave the next
        character inside code?  The scan runs before feed(), so _in_code() alone is the state before this piece.  Tracks
        it on a copy of the state and restores (the answer's own tracking sees the text only in feed)."""
        snap = (self.fence, self.line, self.ticks)
        try:
            self._track(text)
            return self._in_code()
        finally:
            self.fence, self.line, self.ticks = snap

    @property
    def call_opened(self) -> bool:
        """A tool call is being read (its body): inside one, even quoted markers are the call's text."""
        return self.state == "call"

    def _reset_scan(self):
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.sparam = None           # the parameter whose value is being streamed
        self.keyed = False           # the call is in the keyed form (NAME<arg_key>..), not Qwen's (<function=NAME>..)
        self.vend = "</parameter>"   # what ends the value being streamed
        self.scan_final = False      # the scan sees the whole call body (its </tool_call> arrived): see param_end

    def _start_call(self, name: str, out: list, args) -> None:
        self.scall = ToolCall(name=name, arguments={})
        params = (self.schemas.get(name) or {}).get("parameters") or {}
        self.sdeclared = {k: _declared_type(v, params) for k, v in (params.get("properties") or {}).items()}
        out.append(Event("tool_start", call=self.scall))
        args("{")

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                lead = rest.lstrip()
                if not lead or FUNC_START.startswith(lead):
                    return out          # which form it is: not known yet
                if lead.startswith(FUNC_START):
                    a = rest.find(FUNC_START)
                    b = rest.find(">", a + len(FUNC_START))
                    if b < 0:
                        return out
                    self._start_call(rest[a + len(FUNC_START):b], out, args)
                    self.sp += b + 1
                    self.ss = "between"
                else:
                    # keyed: the name runs to the first tag (or the line's end); until one has arrived it may go on
                    b = min((i for i in (rest.find("<"), rest.find("\n", len(rest) - len(lead))) if i >= 0),
                            default=-1)
                    if b < 0 or not rest[:b].strip():
                        return out      # (no name before a tag: malformed - the whole call's parse says so)
                    self._start_call(rest[:b].strip(), out, args)
                    self.sp += b
                    self.keyed, self.vend, self.ss = True, ARG_VAL_END, "between"
            elif self.ss == "between" and self.keyed:
                stripped = rest.lstrip()
                if not stripped.startswith(ARG_KEY):
                    return out          # the next pair still arriving (or the call's end: the caller closes it)
                k1 = stripped.find(ARG_KEY_END)
                if k1 < 0:
                    return out
                after = stripped[k1 + len(ARG_KEY_END):]
                v0 = len(after) - len(after.lstrip())
                if not after[v0:].startswith(ARG_VAL):
                    return out
                pname = self.sparam = stripped[len(ARG_KEY):k1].strip()
                args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                self.sfirst = False
                self.sp += (len(rest) - len(stripped)) + k1 + len(ARG_KEY_END) + v0 + len(ARG_VAL)
                if self.sdeclared.get(pname) == "string":
                    args('"')
                    self.ss, self.sval_started = "str", True     # keyed values are written as they are
                elif self.rewriter is not None:   # Inkling's: a string value arrives JSON-quoted, piece by piece
                    self.ss, self.sval_started = "jstr", False
                else:
                    self.ss = "raw"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = self.sparam = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end, wait = (rest.find(self.vend), False) if self.keyed else param_end(rest, self.scan_final)
                if end >= 0 and not wait:
                    value = rest[:end]
                    if value.endswith("\n") and not self.keyed:
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(self.vend)
                    self.ss = "between"
                    continue
                # (a </parameter> whose next tag has not arrived: held from there - it may close the value, or be its text)
                safe = end if wait else len(rest) - self._hold(rest, (self.vend,))
                if safe > 0 and rest[safe - 1] == "\n" and not self.keyed:   # may be the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "jstr":
                # DsmlRewriter's value: JSON string content between quotes as it is written (its closing quote comes
                # with the end tag), or a string="false" value whole.  A value that is not complete yet is a string's:
                # its pieces go out as they are (issue #403); one that arrives complete takes the raw path.
                end = rest.find(self.vend)
                if end >= 0 and self.sval_started:
                    args(rest[:end])                 # (its last piece and the closing quote)
                    self.sp += end + len(self.vend)
                    self.ss = "between"
                    continue
                if end >= 0:
                    self.ss = "raw"
                    continue
                if not rest or (not self.sval_started and rest[0] != '"'):
                    return out                       # (a string="false" value: complete at its end tag)
                args(rest)
                self.sp += len(rest)
                self.sval_started = True
                return out
            elif self.ss == "raw":
                end, wait = (rest.find(self.vend), False) if self.keyed else param_end(rest, self.scan_final)
                if end < 0 or wait:
                    return out
                value = rest[:end]
                if not self.keyed:
                    if value.startswith("\n"):
                        value = value[1:]
                    if value.endswith("\n"):
                        value = value[:-1]
                v = _arg_value(value, self.sdeclared.get(self.sparam))
                args(json.dumps(v, ensure_ascii=False))
                self.sp += end + len(self.vend)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str" or (self.ss == "jstr" and self.sval_started):
            tail += '"'
        elif self.ss in ("raw", "jstr"):
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def close_reasoning(self) -> list[Event]:
        """The model's end-of-thinking token arrived: the reasoning ends there (token_only_end parsers; a text template
        closes its own through the text).  Returns the events this close makes, if any."""
        if self.state != "reasoning" or self.finished:
            return []
        out = [Event("reasoning", self.buf)] if self.buf else []
        self.buf = ""
        self.state, self.lead = "content", True
        self.fence, self.line, self.ticks = "", "", 0
        return out

    def feed(self, delta: str) -> list[Event]:
        if self.finished:
            return []
        if self.rewriter is not None:
            delta = self.rewriter.feed(delta)
        return self._feed(delta)

    def _feed(self, delta: str) -> list[Event]:
        if self.finished:
            return []
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state != "content" and THINK_AGAIN in self.buf:
                self.buf = self.buf.replace(THINK_AGAIN, "")    # (already reasoning; in a call: not an opening)
            if self.state == "reasoning":
                if self.token_only_end:
                    if self.buf:
                        out.append(Event("reasoning", self.buf))
                        self.buf = ""
                    return out
                i = self.buf.find(THINK_END)
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if i:
                    out.append(Event("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
            elif self.state == "content":
                if self.lead and self.rewriter is None:          # Qwen's newline policy
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                m = self.buf.find(THINK_AGAIN)
                if m >= 0 and CALL_START not in self.buf[:m]:
                    # Inkling thinks again after an answer part: what follows is reasoning until its next </think>
                    text = self.buf[:m].rstrip("\n")
                    if text:
                        out.append(Event("content", self._track(text)))
                    self.buf, self.state = self.buf[m + len(THINK_AGAIN):], "reasoning"
                    continue
                i = self.buf.find(CALL_START)
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # Strata #1058: a <tool_call> inside a code fence or inline code of the answer is a quoted example -
                # text, never a call (an example `rm -rf` must not run).  The text before it decides, so streamed and
                # whole outputs agree; one at the top level, mid-sentence too, is a call as before.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code()
                self.fence, self.line, self.ticks = snap
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if self.rewriter is not None:
                    prefix = self.buf[:i]
                    if prefix.endswith("\n\n"):
                        prefix = prefix[:-2]
                    if prefix:
                        out.append(Event("content", self._track(prefix)))
                elif i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
                self._call_resume = 0
            else:
                # the body accumulates in buf until the call closes, so searching from 0 every
                # delta is O(body) per token.  In call state buf only grows, and a failed search over
                # L chars rules out every start position up to L - len(CALL_END): resume there.
                i = self.buf.find(CALL_END, self._call_resume)
                if i < 0:
                    self._call_resume = max(0, len(self.buf) - len(CALL_END) + 1)
                complete = True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        self.scan_final = True
                        out += self._scan()
                        if self.strict_tools and self.scall is not None:
                            if self.keyed:
                                complete = self.ss == "between" and not self.buf[self.sp:].strip()
                            else:
                                complete = self.ss == "done" and not self.buf[self.sp:].strip()
                        if complete or not self.strict_tools:
                            out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + len(CALL_END):]
                try:
                    call = parse_tool_call(body, self.schemas.get(call_name(body)))
                except MalformedToolCall as e:
                    # a call that does not parse never fails the whole answer (#613: 24K tokens lost to one): one
                    # already announced goes out as written so far, marked incomplete (as one the output ended
                    # inside); one that never got that far is the answer's text, as the model wrote it.  `malformed`
                    # keeps the body for the server's log
                    self.malformed.append(e.body)
                    if self.scall is not None:
                        rest, self.buf = self.buf, body          # (_close_scan reads the body's unscanned rest)
                        out += self._close_scan()
                        self.buf = rest
                        out.append(Event("tool_call", call=self.scall, complete=False))
                    else:
                        out.append(Event("content", self._track(CALL_START + body + CALL_END)))
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call, complete=complete))
                self._reset_scan()
                self.state, self.lead = "content", True
                if self.single_tool and complete:
                    self.buf, self.finished = "", True
                    return out

    def finish(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content)."""
        if self.finished:
            return []
        out = self._feed(self.rewriter.finish()) if self.rewriter is not None else []
        if self.finished:
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            self.scan_final = True              # (nothing more arrives: the body is what there is)
            out += self._scan()                 # the output ended inside a call that was already announced
            if not self.strict_tools:
                out += self._close_scan()
            out.append(Event("tool_call", call=self.scall, complete=not self.strict_tools))
            self.buf = ""
            self._reset_scan()
            return out
        if self.buf:
            if self.strict_tools and self.state == "call":
                out.append(Event("tool_incomplete", complete=False))
                self.buf = ""
                return out
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else CALL_START + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
