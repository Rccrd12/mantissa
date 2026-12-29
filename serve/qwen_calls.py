"""Optional recovery of a final Qwen tool call after a literal .NET generic arity mark."""
from __future__ import annotations

import json
import re
import time

from serve.frontend import CALL_END, CALL_START, OutputParser
from serve.response_schema import VALIDATION_CONTEXT, compile_schema


# A type's arity, its backtick escaped or not, a double-quoted arity, or a type wrapped in single backticks.
_ARITY = re.compile(r'(?<![\w`\\])(?:[\w.]+\\?`[1-9][0-9]?(?!\w)|"`[1-9][0-9]?"|`[\w.]+`[1-9][0-9]?`)')
_LIMIT = 32768


def after_arity(parser: OutputParser) -> bool:
    """One literal arity in a complete sentence, with all other inline spans balanced.  The call may follow on the next
    line: the parser still holds that newline."""
    line = parser.line.rstrip(" ")
    if (parser.state != "content" or parser.fence or parser.ticks % 2 or parser.buf not in ("", "\n") or len(line) > 4096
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
    """Hold only the ambiguous suffix, until the turn ends or it can no longer be a final call.  Text that turns out not
    to be one goes back to the parser, which reads it as it does without the recovery."""

    def __init__(self, end_id: int):
        self.end_id = end_id
        self.parts = []
        self.size = 0
        self.closed = False

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def feed(self, token: int, text: str) -> bool:
        """Take one token.  False when the tail is no final call: more came after its end, or it is over the limit."""
        more = self.closed
        self.parts.append(text)
        self.size += len(text)
        self.closed = token == self.end_id and text == CALL_END
        return not more and self.size <= _LIMIT and len(self.parts) <= _LIMIT

    def call(self, tools, cancel=None):
        """The tool_call event when the tail is one complete call that fits the request's tools, else None."""
        if not self.closed or cancel is not None and cancel.is_set():
            return None
        try:
            call = _checked_call(self.text, tools, cancel)
        except (ValueError, TypeError, KeyError, RecursionError, ArithmeticError):
            return None                        # malformed call or unsupported schema: it stays text
        return None if cancel is not None and cancel.is_set() else call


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
    schema.pop("$schema", None)    # any draft: compile_schema takes only keywords that mean the same in all of them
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
