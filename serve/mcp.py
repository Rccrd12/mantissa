"""serve/mcp.py - tools from MCP (Model Context Protocol) servers for the web app's chats.

The user adds servers in Settings > Tools (kept in `mcp.json` next to the run config, Claude Desktop's format), lists
them in the run config (`"mcp_servers"`, or Claude Desktop's `"mcpServers"` block pasted as is) or in a separate file
(`--mcp-config`).  The app's file wins a name clash: changing a server from the run config in the app keeps the change
there, and removing it from the app brings back the run config's.  `"disabled": true` keeps a server listed but not
started; `"disabledTools": [...]` hides some of its tools from the model.  Each one is either a program Mantissa starts (`command`, `args`, `env`, `cwd`:
the stdio transport, newline-delimited JSON-RPC 2.0 on its stdin/stdout) or an address (`url`, `headers`: the
Streamable HTTP transport, JSON-RPC POSTed, answered as JSON or as an event stream).  Both are implemented here with
the standard library only; no MCP SDK is needed.

`McpHub` owns every configured server: it starts them in the background when the server starts, offers their tools to
the model as OpenAI function tools named `<server>__<tool>` (two servers may both have a `search`), and routes a call
back to the server that has it.  A server that does not start is left out with one log line; the chat works without
it.  A server that stops later (a crash) is started again on its next call.

Tool results reach the model as text: the MCP content blocks joined, capped at `max_result_chars` (a directory tree or
a web page can be megabytes, far more than a context holds) with a note saying so.  A failed call - the tool's own
error, a crash, a timeout - becomes a result that starts with "error:", so the model can react instead of the chat
breaking.
"""
from __future__ import annotations

import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

try:
    from serve import mcp_script
except ImportError:                                      # (run as `python serve/mcp.py`)
    import mcp_script  # type: ignore[no-redef]

PROTOCOL = "2025-06-18"               # the MCP revision Strata asks for; the server's answer is used as given
DEFAULTS = {"timeout_s": 60.0, "max_result_chars": 20000, "max_rounds": None, "start_timeout_s": 120.0}
# The most an HTTP server's answer may be (a JSON body, or the event stream up to the answering event): one is read in
# memory whole, and a server that sends without end would take the server's RAM.  A result is cut far below this anyway.
MAX_ANSWER_BYTES = 32 << 20


class McpError(RuntimeError):
    """A server answered with an error, stopped, or could not be reached."""


class McpTimeout(McpError):
    pass


class McpCancelled(McpError):
    """The chat was stopped while the call ran."""


class _Slot:
    """One request waiting for its response."""

    def __init__(self):
        self.done = threading.Event()
        self.msg = None
        self.error = None


def _wait(slot: _Slot, timeout: float, cancel: threading.Event | None, what: str):
    """Wait for a response, checking the chat's stop button and the deadline a few times a second."""
    deadline = time.monotonic() + timeout
    while not slot.done.wait(0.05):
        if cancel is not None and cancel.is_set():
            raise McpCancelled("stopped")
        if time.monotonic() > deadline:
            raise McpTimeout(f"{what} timed out after {timeout:g} s")
    if slot.error:
        raise slot.error
    msg = slot.msg
    if "error" in msg:
        err = msg["error"] if isinstance(msg["error"], dict) else {"message": str(msg["error"])}
        raise McpError(f"{err.get('message') or 'error'} (code {err.get('code')})")
    return msg.get("result") or {}


# ------------------------------------------------------------------------------------------------ transports
class StdioTransport:
    """A server Strata starts: JSON-RPC messages one per line on its stdin and stdout; its stderr is its log."""
    kind = "stdio"

    def __init__(self, name: str, cfg: dict):
        self.name, self.cfg = name, cfg
        self.proc = None
        self.lock = threading.Lock()                    # the pending requests
        self.write_lock = threading.Lock()              # stdin; separate, so a full pipe can't block the reader
        self.pending: dict[int, _Slot] = {}
        self.next_id = 0
        self.stderr = collections.deque(maxlen=40)       # its last log lines, for the error message when it fails
        self.protocol = PROTOCOL

    def start(self):
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (self.cfg.get("env") or {}).items()})
        command = str(self.cfg["command"])
        # a program on the PATH (on Windows `npx`, `uvx` and friends are .cmd files found only with their extension),
        # or a file or folder the user picked: a .py runs with Python, a .js with node, a plain script or Lumo's
        # tool.json as one tool (serve/mcp_script.py)
        try:
            argv, cwd = mcp_script.plan(command, [str(a) for a in self.cfg.get("args") or []], self.cfg.get("cwd"),
                                        env.get("PATH"))
        except (mcp_script.PlanError, OSError) as e:
            raise McpError(str(e)) from None
        extra = {}
        if os.name == "nt":
            extra["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            extra["start_new_session"] = True           # its own process group, so close() ends its children too
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         cwd=cwd or None, env=env, **extra)
        except OSError as e:
            raise McpError(mcp_script.friendly(argv[0], e)) from None
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and not getattr(self, "ended", False)

    @staticmethod
    def _lines(f):
        """A pipe's lines until it closes (or close() closed it under us)."""
        try:
            yield from f
        except (OSError, ValueError):
            return

    def _read_stderr(self):
        for raw in self._lines(self.proc.stderr):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self.stderr.append(line)
                if os.environ.get("MANTISSA_DEBUG"):
                    print(f"[mcp {self.name}] {line}", flush=True)

    def _read(self):
        for raw in self._lines(self.proc.stdout):
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:                           # a server that prints to stdout; the spec forbids it
                self.stderr.append(line)
                continue
            for m in msg if isinstance(msg, list) else [msg]:
                if isinstance(m, dict):
                    self._dispatch(m)
        self.ended = True
        code = self.proc.poll()
        err = McpError(f"the server stopped{f' (exit code {code})' if code is not None else ''}{self._tail()}")
        with self.lock:
            slots, self.pending = list(self.pending.values()), {}
        for s in slots:
            s.error = err
            s.done.set()

    def _tail(self) -> str:
        """Its log's telling line: the first that says error (npm's last only points at its own log file), else the
        last one."""
        if not self.stderr:
            return ""
        lines = list(self.stderr)
        missing = next((m for x in lines for m in [re.search(r"No module named '([\w.]+)'", x)] if m), None)
        if missing:                                      # a Python server whose packages aren't in that Python
            pkg = missing.group(1).split(".")[0]
            return f": it needs the Python package {pkg}. Install it with: pip install {pkg}"
        line = next((x for x in lines if re.search(r"\berror\b", x, re.I) and "complete log" not in x), lines[-1])
        return f": {line[:300]}"

    def _dispatch(self, m: dict):
        if "method" in m:
            if "id" in m:                                # a request from the server: we offer no client features
                try:
                    if m["method"] == "ping":
                        self._send({"jsonrpc": "2.0", "id": m["id"], "result": {}})
                    else:
                        self._send({"jsonrpc": "2.0", "id": m["id"],
                                    "error": {"code": -32601, "message": f"method not supported: {m['method']}"}})
                except McpError:
                    pass
            return                                       # notifications (log messages, list changes): not used
        with self.lock:
            slot = self.pending.pop(m.get("id"), None)
        if slot is not None:                             # an answer to a call that timed out is simply dropped
            slot.msg = m
            slot.done.set()

    def _send(self, msg: dict):
        data = json.dumps(msg, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            with self.write_lock:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except (OSError, ValueError):
            raise McpError(f"the server stopped{self._tail()}") from None

    def request(self, method: str, params: dict, timeout: float, cancel=None):
        if not self.alive():
            raise McpError(f"the server is not running{self._tail()}")
        slot = _Slot()
        with self.lock:
            self.next_id += 1
            rid = self.next_id
            self.pending[rid] = slot
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            return _wait(slot, timeout, cancel, method)
        except (McpTimeout, McpCancelled) as e:
            with self.lock:
                self.pending.pop(rid, None)
            try:                                         # tell the server to stop working on it
                self.notify("notifications/cancelled", {"requestId": rid, "reason": str(e)})
            except McpError:
                pass
            raise

    def notify(self, method: str, params: dict | None = None):
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})})

    def close(self):
        """As the spec says: close its stdin, give it a moment to exit, then end it (and what it started)."""
        p = self.proc
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._kill_tree(p)
        for f in (p.stdout, p.stderr):
            try:
                f.close()
            except OSError:
                pass

    @staticmethod
    def _kill_tree(p):
        try:
            if os.name == "nt":                          # npx.cmd -> node: end the whole tree
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10)
            else:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            p.kill()
        except OSError:
            pass


class HttpTransport:
    """A server at an address (Streamable HTTP): every message is a POST; the answer is JSON or an event stream that
    carries it.  The session id the server hands out at `initialize` rides on every later request."""
    kind = "http"

    def __init__(self, name: str, cfg: dict):
        self.name, self.url = name, str(cfg["url"])
        self.headers = {str(k): str(v) for k, v in (cfg.get("headers") or {}).items()}
        self.session = None
        self.protocol = None                             # sent as MCP-Protocol-Version once negotiated
        self.next_id = 0
        self.lock = threading.Lock()
        self.broken = None

    def start(self):
        pass

    def alive(self) -> bool:
        return self.broken is None

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
             "User-Agent": "mantissa", **self.headers}
        if self.session:
            h["Mcp-Session-Id"] = self.session
        if self.protocol:
            h["MCP-Protocol-Version"] = self.protocol
        return h

    def _post(self, msg: dict, rid, timeout: float, slot: _Slot | None):
        try:
            req = urllib.request.Request(self.url, data=json.dumps(msg, ensure_ascii=False).encode("utf-8"),
                                         headers=self._headers(), method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.headers.get("Mcp-Session-Id"):
                    self.session = r.headers["Mcp-Session-Id"]
                if slot is None:                         # a notification: 202, nothing to read
                    return
                ctype = r.headers.get("Content-Type", "")
                if "text/event-stream" in ctype:
                    found = self._from_events(r, rid)
                else:
                    body = r.read(MAX_ANSWER_BYTES + 1)
                    if len(body) > MAX_ANSWER_BYTES:
                        raise McpError(f"the server's answer is larger than {MAX_ANSWER_BYTES >> 20} MB")
                    found = None
                    parsed = json.loads(body) if body.strip() else None
                    for m in parsed if isinstance(parsed, list) else [parsed]:
                        if isinstance(m, dict) and m.get("id") == rid and "method" not in m:
                            found = m
                if found is None:
                    raise McpError("the server's answer did not contain a response")
                slot.msg = found
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except OSError:
                pass
            if e.code == 404 and self.session:           # the session expired: a restart starts a new one
                self.broken = McpError("the server ended the session")
            err = McpError(f"HTTP {e.code} {e.reason}{': ' + detail if detail else ''}")
            if slot is None:
                raise err from None
            slot.error = err
        except (OSError, ValueError, McpError) as e:
            err = e if isinstance(e, McpError) else McpError(f"could not reach {self.url}: {e}")
            if slot is None:
                raise err from None
            slot.error = err
        finally:
            if slot is not None:
                slot.done.set()

    @staticmethod
    def _from_events(r, rid):
        """Read the event stream until the event that answers `rid` (it may carry notifications first)."""
        data, size = [], 0
        while True:
            raw = r.readline(MAX_ANSWER_BYTES + 1)
            if not raw:
                break
            size += len(raw)                             # (one event's bytes: a long stream of small ones is fine)
            if size > MAX_ANSWER_BYTES:
                raise McpError(f"the server's answer is larger than {MAX_ANSWER_BYTES >> 20} MB")
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line:
                size = 0
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif not line and data:
                try:
                    m = json.loads("\n".join(data))
                except ValueError:
                    m = None
                data = []
                for x in m if isinstance(m, list) else [m]:
                    if isinstance(x, dict) and x.get("id") == rid and "method" not in x:
                        return x
        return None

    def request(self, method: str, params: dict, timeout: float, cancel=None):
        if self.broken:
            raise self.broken
        with self.lock:
            self.next_id += 1
            rid = self.next_id
        slot = _Slot()
        # the POST runs on its own thread so the stop button and the deadline are noticed while it waits
        threading.Thread(target=self._post, args=({"jsonrpc": "2.0", "id": rid, "method": method, "params": params},
                                                  rid, timeout + 5, slot), daemon=True).start()
        try:
            return _wait(slot, timeout, cancel, method)
        except (McpTimeout, McpCancelled) as e:
            threading.Thread(target=self._quiet_notify, args=("notifications/cancelled",
                                                              {"requestId": rid, "reason": str(e)}), daemon=True).start()
            raise

    def _quiet_notify(self, method, params):
        try:
            self.notify(method, params)
        except McpError:
            pass

    def notify(self, method: str, params: dict | None = None):
        self._post({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})},
                   None, 10, None)

    def close(self):
        if not self.session:
            return
        try:                                             # end the session on the server (it may not allow that)
            req = urllib.request.Request(self.url, headers=self._headers(), method="DELETE")
            urllib.request.urlopen(req, timeout=3).close()
        except (OSError, ValueError):
            pass


# ------------------------------------------------------------------------------------------------ one server
class McpServer:
    """One configured server: started once (and again after it stopped), with the tools it listed."""

    def __init__(self, name: str, cfg: dict, settings: dict, source: str = "config"):
        self.name, self.cfg, self.settings, self.source = name, cfg, settings, source
        self.kind = "http" if cfg.get("url") else "stdio"
        # idle -> starting -> ready | failed; ready -> stopped when it ends; off: turned off ("disabled": true)
        self.status = "idle" if self.enabled else "off"
        self.error = None
        self.tools: list[dict] = []
        self.info: dict = {}
        self.transport = None
        self.lock = threading.Lock()
        self.last_start = 0.0

    @property
    def enabled(self) -> bool:
        return self.cfg.get("disabled") is not True

    def tool_on(self, tool: str) -> bool:
        return tool not in (self.cfg.get("disabledTools") or [])

    def start(self) -> bool:
        with self.lock:
            if not self.enabled:
                self.status = "off"
                return False
            return self._start()

    def _start(self) -> bool:
        if self.transport is not None:
            self.transport.close()
        self.status, self.error, self.last_start = "starting", None, time.monotonic()
        t = HttpTransport(self.name, self.cfg) if self.kind == "http" else StdioTransport(self.name, self.cfg)
        self.transport = t
        timeout = float(self.settings["start_timeout_s"])
        try:
            t.start()
            res = t.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                           "clientInfo": {"name": "mantissa", "title": "Mantissa", "version": "1"}},
                            timeout)
            t.protocol = str(res.get("protocolVersion") or PROTOCOL)
            self.info = {k: v for k, v in (res.get("serverInfo") or {}).items() if k in ("name", "title", "version")}
            self.info["protocol"] = t.protocol
            t.notify("notifications/initialized")
            tools, cursor = [], None
            for _ in range(100):                         # pages; a server that never stops paging is cut off
                try:
                    page = t.request("tools/list", {"cursor": cursor} if cursor else {}, timeout)
                except McpError as e:
                    if "code -32601" in str(e) and not tools:   # a server without tools (prompts/resources only)
                        break
                    raise
                tools += [x for x in page.get("tools") or [] if isinstance(x, dict) and x.get("name")]
                cursor = page.get("nextCursor")
                if not cursor:
                    break
            self.tools, self.status = tools, "ready"
            names = ", ".join(x["name"] for x in tools[:8]) + (", ..." if len(tools) > 8 else "")
            print(f"[mantissa] MCP server {self.name!r}: {len(tools)} tool{'s' * (len(tools) != 1)}"
                  f"{' (' + names + ')' if tools else ''}", flush=True)
            return True
        except McpError as e:
            self.status, self.error, self.tools = "failed", str(e), []
            t.close()
            print(f"[mantissa] MCP server {self.name!r} did not start: {str(e).rstrip('.')}. Its tools are left out; the chat works "
                  "without them.", flush=True)
            return False

    def call(self, tool: str, arguments: dict, timeout: float, cancel=None) -> dict:
        with self.lock:
            if not self.enabled:
                raise McpError("the server is turned off")
            if self.transport is None or not self.transport.alive():
                # it stopped since its last call (a crash, an expired session): start it again; one that failed to
                # start is tried again at most every 10 s, so a broken command does not run on every call
                if self.status == "failed" and time.monotonic() - self.last_start < 10:
                    raise McpError(f"the server is not running ({self.error or 'it stopped'})")
                print(f"[mantissa] MCP server {self.name!r} had stopped; starting it again", flush=True)
                if not self._start():
                    raise McpError(f"the server could not be started again: {self.error}")
            t = self.transport
        try:
            return t.request("tools/call", {"name": tool, "arguments": arguments}, timeout, cancel)
        except McpError as e:
            if not t.alive():
                self.status, self.error = "stopped", str(e)
            raise

    def close(self):
        with self.lock:
            if self.transport is not None:
                self.transport.close()
            if not self.enabled:
                self.status, self.error, self.tools = "off", None, []
            elif self.status in ("ready", "starting"):
                self.status = "stopped"


# ------------------------------------------------------------------------------------------------ the hub
def result_text(result: dict) -> str:
    """An MCP tool result as the text the model reads: the text blocks as they are, other blocks named."""
    parts = []
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "resource":
            res = block.get("resource") or {}
            parts.append(str(res["text"]) if "text" in res else f"[resource {res.get('uri', '')} "
                                                                  f"({res.get('mimeType', 'binary')}), not shown]")
        elif kind == "resource_link":
            parts.append(f"[resource link: {block.get('name') or ''} {block.get('uri', '')}]".replace("  ", " "))
        elif kind in ("image", "audio"):
            size = len(block.get("data") or "") * 3 // 4
            parts.append(f"[{kind} ({block.get('mimeType', '?')}, {size:,} bytes): not shown to the model]")
        else:
            parts.append(json.dumps(block, ensure_ascii=False))
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(name)) or "x"


class McpHub:
    """Every configured server, and the merged, namespaced tool list the model sees.

    `app_path`: the app's own file (Settings > Tools), where the servers added, changed, turned off or on in the app
    are kept; `base`: the run config's entries, which a server removed from the app goes back to."""

    def __init__(self, servers: dict[str, dict], settings: dict | None = None, app_path=None,
                 app: dict[str, dict] | None = None):
        self.settings = {**DEFAULTS, **(settings or {})}
        self.base = dict(servers)
        self.app_path = app_path
        self.servers = {name: McpServer(name, cfg, self.settings) for name, cfg in servers.items()}
        for name, cfg in (app or {}).items():
            self.servers[name] = McpServer(name, cfg, self.settings, "app")
        self.threads: list[threading.Thread] = []
        self._routes: dict[str, tuple[McpServer, str]] = {}
        self.edit_lock = threading.Lock()

    def start(self, wait: bool = False):
        """Start every server on its own thread (npx may download a package first: that must not delay the chat)."""
        for s in list(self.servers.values()):
            self._spawn(s)
        if wait:
            self.wait(None)

    def _spawn(self, s: McpServer):
        t = threading.Thread(target=s.start, daemon=True, name=f"mcp-{s.name}")
        self.threads = [x for x in self.threads if x.is_alive()] + [t]
        t.start()
        return t

    def wait(self, timeout: float | None) -> None:
        """Wait (up to `timeout` s in all) for servers that are still starting."""
        end = None if timeout is None else time.monotonic() + timeout
        for t in list(self.threads):
            t.join(None if end is None else max(0.0, end - time.monotonic()))

    def routes(self) -> dict[str, tuple[McpServer, str]]:
        """tool name the model sees -> (server, the tool's own name).  A server that stopped after it was ready keeps
        its tools here: a call starts it again.  Servers and tools turned off are left out."""
        out = {}
        for s in list(self.servers.values()):
            if s.status not in ("ready", "stopped") or not s.enabled:
                continue
            for t in s.tools:
                if not s.tool_on(t["name"]):
                    continue
                name = f"{_clean(s.name)}__{_clean(t['name'])}"[:64]
                n = 2
                while name in out:                       # two names that differ only in cleaned characters
                    name = f"{name[:60]}_{n}"
                    n += 1
                out[name] = (s, t["name"])
        self._routes = out
        return out

    def template_tools(self, exclude=()) -> list[dict]:
        """The tools in the chat template's form ({name, description, parameters}); `exclude`: names the request
        brought itself (those win)."""
        out = []
        for name, (s, tool) in self.routes().items():
            if name in exclude:
                continue
            t = next(x for x in s.tools if x["name"] == tool)
            schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
            out.append({"name": name, "description": str(t.get("description") or t.get("title") or ""),
                        "parameters": schema or {"type": "object", "properties": {}}})
        return out

    def read_only(self, name: str) -> bool:
        """Whether a tool says it only reads (MCP's `readOnlyHint` annotation): the chat's Chat permissions offer only
        those, and Ask runs them without a card (serve/agent.py)."""
        server, tool = self.routes().get(name, (None, None))
        if server is None:
            return False
        return self._annotations(server, tool).get("readOnlyHint") is True

    def stays_here(self, name: str) -> bool:
        """Whether a read-only tool also says it reaches nothing outside (`openWorldHint` false; MCP's default is true):
        what a chat on alert still runs without a card (serve/injection.py)."""
        server, tool = self.routes().get(name, (None, None))
        return self.read_only(name) and self._annotations(server, tool).get("openWorldHint") is False

    @staticmethod
    def _annotations(server, tool: str) -> dict:
        t = next((x for x in server.tools if x.get("name") == tool), None) or {}
        return t.get("annotations") if isinstance(t.get("annotations"), dict) else {}

    def openai_tools(self) -> list[dict]:
        return [{"type": "function", "function": t} for t in self.template_tools()]

    def call(self, name: str, arguments: dict, cancel: threading.Event | None = None) -> dict:
        """Run one tool -> {"ok", "text" (what the model reads, capped), "chars" (its full length), "truncated",
        "ms", "server", "tool"}.  Errors become text starting with "error:"; only McpCancelled is raised."""
        t0 = time.monotonic()
        server, tool = self._routes.get(name) or self.routes().get(name, (None, name))
        out = {"server": server.name if server else None, "tool": tool}
        if server is None:
            text, ok = f"error: there is no tool named {name!r}", False
        else:
            try:
                res = server.call(tool, arguments if isinstance(arguments, dict) else {},
                                  float(self.settings["timeout_s"]), cancel)
                text, ok = result_text(res), not res.get("isError")
                if not ok:
                    text = "error: " + (text or "the tool reported an error")
            except McpCancelled:
                raise
            except McpError as e:
                text, ok = f"error: {e}", False
        cap = int(self.settings["max_result_chars"])
        full = len(text)
        if cap > 0 and full > cap:
            text = text[:cap] + (f"\n\n[... truncated: the tool returned {full:,} characters; only the first "
                                 f"{cap:,} are shown]")
        out.update(ok=ok, text=text, chars=full, truncated=cap > 0 and full > cap,
                   ms=int((time.monotonic() - t0) * 1000))
        return out

    def status(self, secrets: bool = False) -> dict:
        """GET /mcp: every server, its state, its entry and its tools (for the web app).  `secrets`: the values of its
        `env` and `headers` too (tokens, often) - only for this PC, which may edit them; others see the names."""
        routes = self.routes()
        servers = []
        for s in list(self.servers.values()):
            names = {tool: n for n, (srv, tool) in routes.items() if srv is s}
            servers.append({"name": s.name, "transport": s.kind, "status": s.status, "error": s.error,
                            "info": s.info, "enabled": s.enabled, "source": s.source,
                            "in_config": s.name in self.base, "config": public_entry(s.cfg, secrets),
                            "log": list(getattr(s.transport, "stderr", None) or [])[-8:] if s.status == "failed" else [],
                            "tools": [{"name": names.get(t["name"], t["name"]), "tool": t["name"],
                                       "on": s.tool_on(t["name"]),
                                       "description": str(t.get("description") or "")[:300]} for t in s.tools]})
        return {"servers": servers, "tools": len(routes), "editable": self.app_path is not None,
                "settings": {k: self.settings[k] for k in ("timeout_s", "max_result_chars", "max_rounds")}}

    # ---------------------------------------------------------------- changes from the app (POST /api/mcp)
    def _save(self):
        """The app's servers into its file, whole (written next to it, then moved over it: never half a file)."""
        if self.app_path is None:
            return
        data = {"mcpServers": {n: s.cfg for n, s in self.servers.items() if s.source == "app"}}
        tmp = f"{self.app_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.app_path)

    def _replace(self, name: str, cfg: dict, source: str, old: str | None = None) -> McpServer:
        """Put a server in (a new one, or a changed one started again); the old one is closed off the lock's path."""
        gone = [self.servers.pop(n) for n in {name, old or name} if n in self.servers]
        s = McpServer(name, cfg, self.settings, source)
        self.servers[name] = s
        for g in gone:
            threading.Thread(target=g.close, daemon=True).start()
        self._spawn(s)
        return s

    def put(self, name: str, cfg: dict, old: str | None = None) -> None:
        """Add a server (`old` None) or change one (`old`: its name before): kept in the app's file and started."""
        name = check_name(name)
        cfg = check_entry(name, cfg)
        with self.edit_lock:
            if (old is None or old != name) and name in self.servers:
                raise ValueError(f"there is already a server named {name}")
            if old is not None and old not in self.servers:
                raise ValueError(f"there is no server named {old}")
            if old is not None:                          # its switches stay as they were
                prev = self.servers[old].cfg
                for k in ("disabled", "disabledTools"):
                    if k in prev and k not in cfg:
                        cfg[k] = prev[k]
            self._replace(name, cfg, "app", old)
            if old is not None and old != name and old in self.base:   # renamed: the run config's comes back
                self.servers[old] = McpServer(old, self.base[old], self.settings)
                self._spawn(self.servers[old])
            self._save()

    def import_json(self, text: str, name: str = "") -> list[str]:
        """Servers pasted as JSON: Claude Desktop's {"mcpServers": {...}}, VS Code's {"servers": {...}}, the block
        itself, or one entry (then `name` names it).  Each is added, or replaces the one of the same name."""
        try:
            data = json.loads(text)
        except ValueError as e:
            raise ValueError(f"this is not valid JSON: {e}") from None
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        block = next((data[k] for k in ("mcpServers", "mcp_servers", "servers") if isinstance(data.get(k), dict)), None)
        if block is None and ("command" in data or "url" in data):
            if not name.strip():
                raise ValueError("give the server a name")
            block = {name: data}
        if block is None:
            block = data
        if not block or not all(isinstance(v, dict) for v in block.values()):
            raise ValueError("no MCP server in it: expected \"command\" or \"url\"")
        entries = {check_name(n): check_entry(n, dict(c)) for n, c in block.items()}
        with self.edit_lock:
            for n, c in entries.items():
                self._replace(n, c, "app")
            self._save()
        return list(entries)

    def remove(self, name: str) -> None:
        """Take a server out of the app's file; one the run config lists too goes back to that entry."""
        with self.edit_lock:
            s = self.servers.get(name)
            if s is None:
                raise ValueError(f"there is no server named {name}")
            if s.source != "app":
                raise ValueError("this server is in the run config: turn it off here, or remove it there")
            if name in self.base:
                self._replace(name, self.base[name], "config")
            else:
                del self.servers[name]
                threading.Thread(target=s.close, daemon=True).start()
            self._save()

    def _own(self, name: str) -> dict:
        """The server's entry as the app keeps it: one from the run config is copied into the app's file first."""
        s = self.servers.get(name)
        if s is None:
            raise ValueError(f"there is no server named {name}")
        if s.source != "app":
            s.cfg, s.source = dict(s.cfg), "app"
        return s.cfg

    def set_enabled(self, name: str, on: bool) -> None:
        with self.edit_lock:
            cfg = self._own(name)
            s = self.servers[name]
            if on:
                cfg.pop("disabled", None)
            else:
                cfg["disabled"] = True
            self._save()
        if on and s.status in ("off", "failed", "idle", "stopped"):
            self._spawn(s)
        elif not on:
            threading.Thread(target=s.close, daemon=True).start()

    def set_tool(self, name: str, tool: str, on: bool) -> None:
        with self.edit_lock:
            cfg = self._own(name)
            off = [t for t in cfg.get("disabledTools") or [] if t != tool]
            if not on:
                off.append(tool)
            if off:
                cfg["disabledTools"] = off
            else:
                cfg.pop("disabledTools", None)
            self._save()

    def restart(self, name: str) -> None:
        """Connect again: the server stopped, started over, its tools listed anew."""
        s = self.servers.get(name)
        if s is None:
            raise ValueError(f"there is no server named {name}")
        if not s.enabled:
            raise ValueError("the server is turned off")
        self._spawn(s)

    def close(self):
        for s in list(self.servers.values()):
            try:
                s.close()
            except Exception:  # noqa: BLE001 - closing is best effort
                pass


# ------------------------------------------------------------------------------------------------ config
def public_entry(cfg: dict, secrets: bool) -> dict:
    """A server's entry for the app: without `secrets`, the values of `env` and `headers` become null."""
    out = {k: cfg[k] for k in ("command", "args", "cwd", "url") if k in cfg}
    for k in ("env", "headers"):
        if isinstance(cfg.get(k), dict) and cfg[k]:
            out[k] = {str(n): (str(v) if secrets else None) for n, v in cfg[k].items()}
    return out


def check_name(name) -> str:
    name = str(name or "").strip()
    if not name:
        raise ValueError("give the server a name")
    if len(name) > 64:
        raise ValueError("the name is longer than 64 characters")
    return name


def check_entry(name, cfg) -> dict:
    """One server's entry, checked (ValueError says what is wrong)."""
    if not isinstance(cfg, dict):
        raise ValueError(f"MCP server {name!r} must be an object with \"command\" or \"url\"")
    if cfg.get("url"):
        if cfg.get("type") == "sse":
            raise ValueError(f"MCP server {name!r} uses the old SSE transport (\"type\": \"sse\"); Mantissa speaks "
                             "Streamable HTTP - most servers offer it at /mcp")
        if not re.match(r"https?://", str(cfg["url"])):
            raise ValueError(f"MCP server {name!r}: the address must start with http:// or https://")
        if not isinstance(cfg.get("headers") or {}, dict):
            raise ValueError(f"MCP server {name!r}: \"headers\" must be an object")
    else:
        if not isinstance(cfg.get("command"), str) or not cfg["command"].strip():
            raise ValueError(f"MCP server {name!r} needs \"command\" (a program to start) or \"url\"")
        if not isinstance(cfg.get("args") or [], list):
            raise ValueError(f"MCP server {name!r}: \"args\" must be a list")
        if not isinstance(cfg.get("env") or {}, dict):
            raise ValueError(f"MCP server {name!r}: \"env\" must be an object")
    if not isinstance(cfg.get("disabledTools") or [], list):
        raise ValueError(f"MCP server {name!r}: \"disabledTools\" must be a list")
    return cfg


def _check_server(name, cfg, where) -> dict:
    try:
        return check_entry(name, cfg)
    except ValueError as e:
        raise SystemExit(f"[mantissa] {where}: {e}") from None


def servers_from(block, where: str) -> dict[str, dict]:
    """{"name": {...}} with the entries checked; one with `"disabled": true` is kept, listed but not started."""
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise SystemExit(f"[mantissa] {where}: the MCP servers must be an object {{\"name\": {{...}}}}")
    return {str(n): _check_server(n, c, where) for n, c in block.items()}


def settings_from(cfg: dict) -> dict:
    """The run config's optional `"mcp"` block: timeout_s, max_result_chars, max_rounds, start_timeout_s.
    No max_rounds (the default): an answer runs as many rounds of tools as it needs; the agent's guards and Stop end a
    loop that goes nowhere."""
    out = {}
    for key, value in (cfg.get("mcp") or {}).items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key in ("timeout_s", "start_timeout_s"):
            if not number or value <= 0:
                raise SystemExit(f"[mantissa] config mcp.{key}={value!r}: expected a number of seconds > 0")
            out[key] = float(value)
        elif key in ("max_result_chars", "max_rounds"):
            if not number or value != int(value) or value < 1:
                raise SystemExit(f"[mantissa] config mcp.{key}={value!r}: expected a positive integer")
            out[key] = int(value)
        else:
            print(f"[mantissa] config mcp.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def app_servers(path) -> dict[str, dict]:
    """The servers added in the app (its file, Claude Desktop's format).  A file that can't be read is set aside with
    one log line, never a reason not to start: the app wrote it, the user can add the servers again."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        block = data.get("mcpServers") if isinstance(data, dict) else None
        out = {}
        for n, c in (block or {}).items():
            try:
                out[check_name(n)] = check_entry(n, c)
            except ValueError as e:
                print(f"[mantissa] {path}: {e}; left out", flush=True)
        return out
    except (OSError, ValueError) as e:
        print(f"[mantissa] {path} can't be read ({e}); the servers added in the app are left out", flush=True)
        return {}


def hub_from_config(cfg: dict, mcp_config_path: str | None = None, app_path=None) -> McpHub | None:
    """The run config's `"mcp_servers"` (or `"mcpServers"`) plus the servers in the --mcp-config file (Claude
    Desktop's format: {"mcpServers": {...}}); a name in both takes the file's entry.  Then the app's own file
    (`app_path`), which wins over both.  None when there are none and no app file to add them to."""
    servers = {}
    servers.update(servers_from(cfg.get("mcp_servers"), "config mcp_servers"))
    servers.update(servers_from(cfg.get("mcpServers"), "config mcpServers"))
    if mcp_config_path:
        try:
            with open(mcp_config_path, encoding="utf-8-sig") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise SystemExit(f"[mantissa] --mcp-config {mcp_config_path}: {e}") from None
        block = data.get("mcpServers", data.get("mcp_servers")) if isinstance(data, dict) else None
        if block is None:
            raise SystemExit(f"[mantissa] --mcp-config {mcp_config_path}: expected {{\"mcpServers\": {{...}}}}")
        servers.update(servers_from(block, f"--mcp-config {mcp_config_path}"))
    app = app_servers(app_path)
    if not servers and not app and app_path is None:
        return None
    return McpHub(servers, settings_from(cfg), app_path=app_path, app=app)


if __name__ == "__main__":                               # python -m serve.mcp config.json: list what a config offers
    hub = hub_from_config(json.load(open(sys.argv[1], encoding="utf-8-sig")) if len(sys.argv) > 1 else {},
                          sys.argv[2] if len(sys.argv) > 2 else None)
    if hub is None:
        sys.exit("no MCP servers configured")
    hub.start(wait=True)
    print(json.dumps(hub.status(), indent=1))
    hub.close()
