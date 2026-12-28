"""Optional recovery of a final Qwen tool call after a literal .NET generic arity mark."""
from __future__ import annotations

import json
import re
import time

from serve.frontend import CALL_END, CALL_START, Event, OutputParser
from serve.response_schema import VALIDATION_CONTEXT, compile_schema


# An escaped arity, a double-quoted arity, or a type wrapped in single backticks.
_ARITY = re.compile(r'(?<![\w`\\])(?:[\w.]+\\`[1-9][0-9]?(?!\w)|"`[1-9][0-9]?"|`[\w.]+`[1-9][0-9]?`)')
_LIMIT = 32768


def after_arity(parser: OutputParser) -> bool:
    """One literal arity in a complete sentence, with all other inline spans balanced."""
    line = parser.line
    if (parser.state != "content" or parser.fence or parser.ticks or parser.buf or len(line) > 4096
            or not line.endswith((".", "!", "?")) or line.count("`") % 2 != 1
            or "``" in line or CALL_START in line or line.startswith(("    ", "\t"))
            or line.lstrip().startswith((">", "~~~"))):
        return False
    match = _ARITY.search(line)
    if not match or _ARITY.search(line, match.end()) or line[:match.start()].count("`") % 2:
        return False
    rest = line[:match.start()] + " " + line[match.end():]
    return "\\`" not in rest and "`" not in re.sub(r"`[^`\r\n]+`", "", rest)


class QwenCallTail:
    """Hold only the ambiguous suffix. Never emit a tool_start before seeing the end of the turn."""

    def __init__(self, end_id: int):
        self.end_id = end_id
        self.parts = []
        self.size = 0
        self.closed = False

    def feed(self, token: int, text: str) -> list[Event]:
        if self.parts is None:                 # overflow: keep the entire remainder as text
            return [Event("content", text)] if text else []
        self.parts.append(text)
        self.size += len(text)
        self.closed = token == self.end_id and text == CALL_END
        if self.size > _LIMIT or len(self.parts) > _LIMIT:
            return self.finish()
        return []

    def finish(self, tools=None, cancel=None) -> list[Event]:
        if not self.parts:
            return []
        xml = "".join(self.parts)
        self.parts = None
        if tools and self.closed and (cancel is None or not cancel.is_set()):
            try:
                call = _checked_call(xml, tools, cancel)
                if call is not None and (cancel is None or not cancel.is_set()):
                    return [call]
            except (ValueError, TypeError, KeyError, RecursionError, ArithmeticError):
                pass                           # malformed call or unsupported schema: preserve the text
        return [Event("content", xml)]


def _checked_call(xml, tools, cancel):
    if (xml.count(CALL_START) != 1 or xml.count(CALL_END) != 1
            or not xml.startswith(CALL_START + "\n<function=") or not xml.endswith("</function>\n" + CALL_END)
            or xml.count("<function=") != 1 or xml.count("</function>") != 1 or "<|im_" in xml or "\x00" in xml):
        return None
    parser = OutputParser(thinking=False, tools=tools, stream_tools=True, strict_tools=True)
    events = parser.feed(xml) + parser.finish()
    calls = [e for e in events if e.kind == "tool_call"]
    if (parser.malformed or len(calls) != 1 or not calls[0].complete
            or any(e.kind not in ("tool_start", "tool_args", "tool_call") for e in events)):
        return None
    call = calls[0].call
    specs = [t for t in tools if t.get("name") == call.name]
    if len(specs) != 1:
        return None
    schema = dict(specs[0]["parameters"])
    if schema.pop("$schema", None) not in (None, "https://json-schema.org/draft/2020-12/schema"):
        return None
    # Defaults are annotations. Never fill in missing values.
    props = schema["properties"]
    if not isinstance(props, dict) or not all(isinstance(p, dict) for p in props.values()):
        return None
    schema["properties"] = {name: {k: v for k, v in p.items() if k != "default"} for name, p in props.items()}
    if (len(call.arguments) != xml.count("<parameter=") or len(call.arguments) != xml.count("</parameter>")
            or not call.arguments.keys() <= props.keys()
            or json.loads("".join(e.text for e in events if e.kind == "tool_args")) != call.arguments):
        return None
    json.dumps(call.arguments, allow_nan=False)
    context = VALIDATION_CONTEXT.set((time.monotonic() + 1.0, cancel))
    try:
        return calls[0] if compile_schema(schema).is_valid(call.arguments) else None
    finally:
        VALIDATION_CONTEXT.reset(context)
