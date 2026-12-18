"""serve/mcp_script.py - how Mantissa starts a local MCP server the user picked as a file or a folder, and a script that
is not an MCP server offered to the model as one tool.

Settings > MCP tools takes a command line, but most people have a file: a `server.py`, an `index.js`, a folder, a tool
of Lumo's (a folder with `tool.json` and its script).  `plan()` turns what was given into what to start:

- a `.py` that is an MCP server (it uses the `mcp` package or FastMCP): Python runs it - the folder's own `.venv` or
  `venv` first, else the Python on this PC (the `py` launcher, `python`), else Mantissa's own;
- a `.js`, `.mjs` or `.cjs`: node runs it; a `.ps1`: PowerShell;
- a folder: the file in it that starts it (`tool.json`, `package.json`'s `bin` or `main`, `server.py`, `main.py`,
  `index.js` ... or the only script there);
- `tool.json`, or a script that is not an MCP server: this file runs as the server (`python mcp_script.py <path>`),
  offering one tool.  Its name, description and parameters come from `tool.json` when there is one (Lumo's format:
  `entry`, `args`, `params`, `timeout`), else from the script (its name, its docstring's first line, one `input`).
  A call runs the script with the arguments as JSON in `LUMO_TOOL_INPUT` and on its stdin; what it prints is the
  result, an exit code other than 0 marks it as an error.

Standard library only: this file runs on its own as the server, with whichever Python started it.
"""
from __future__ import annotations

import ast
import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS = (".py", ".pyw", ".js", ".mjs", ".cjs", ".ps1")
# the names a folder's starting file usually has, best first
ENTRY_NAMES = ("server.py", "main.py", "__main__.py", "app.py", "mcp_server.py", "index.js", "server.js", "main.js",
               "dist/index.js", "build/index.js", "index.mjs")
MAX_OUTPUT = 1 << 20                                     # a script's printed result, at most (the model gets far less)


class PlanError(ValueError):
    """What was given can't be started; the message says why, for the app."""


def python_for(script: Path) -> list[str]:
    """The Python that should run a script: its folder's virtual environment, else this PC's, else Mantissa's."""
    for d in (script.parent, script.parent.parent):
        for v in (".venv", "venv", "env"):
            for exe in (d / v / "Scripts" / "python.exe", d / v / "bin" / "python"):
                if exe.is_file():
                    return [str(exe)]
    if os.name == "nt" and shutil.which("py"):
        return [shutil.which("py"), "-3"]
    for name in ("python3", "python"):
        exe = shutil.which(name)
        if exe and "WindowsApps" not in exe:             # (the Store's stub opens the Store instead of running)
            return [exe]
    return [sys.executable]


def runner_for(script: Path) -> list[str]:
    """The program that runs a script file, by its extension."""
    ext = script.suffix.lower()
    if ext in (".py", ".pyw"):
        return python_for(script)
    if ext in (".js", ".mjs", ".cjs"):
        node = shutil.which("node")
        if not node:
            raise PlanError(f"{script.name} needs Node.js, which isn't installed. Get it from nodejs.org.")
        return [node]
    if ext == ".ps1":
        return [shutil.which("powershell") or "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
    return []


def is_mcp_server(script: Path) -> bool:
    """Whether a script is itself an MCP server (it uses the SDK), not a script to be wrapped as one tool."""
    try:
        text = script.read_text(encoding="utf-8", errors="replace")[:200_000]
    except OSError:
        return True
    if script.suffix.lower() in (".py", ".pyw"):
        return bool(re.search(r"^\s*(from\s+(mcp|fastmcp)[\s.]|import\s+(mcp|fastmcp)\b)", text, re.M))
    if script.suffix.lower() in (".js", ".mjs", ".cjs"):
        return "@modelcontextprotocol/sdk" in text or "McpServer" in text
    return True


def entry_in(folder: Path) -> Path:
    """The file that starts what is in a folder."""
    if (folder / "tool.json").is_file():
        return folder / "tool.json"
    pkg = folder / "package.json"
    if pkg.is_file():
        try:
            data = json.loads(pkg.read_text(encoding="utf-8"))
            b = data.get("bin")
            for rel in ([b] if isinstance(b, str) else list(b.values()) if isinstance(b, dict) else []) + [data.get("main")]:
                if isinstance(rel, str) and (folder / rel).is_file():
                    return folder / rel
        except (OSError, ValueError, AttributeError):
            pass
    for rel in ENTRY_NAMES:
        if (folder / rel).is_file():
            return folder / rel
    found = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SCRIPTS)
    mcp_named = [p for p in found if "mcp" in p.stem.lower()]
    if len(mcp_named) == 1:
        return mcp_named[0]
    if len(found) == 1:
        return found[0]
    exes = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".exe"]
    if not found and len(exes) == 1:
        return exes[0]
    if found:
        raise PlanError(f"This folder has several scripts ({', '.join(p.name for p in found[:5])}). Choose the one "
                        "that starts the server.")
    raise PlanError("This folder has no script or program to start. Choose the file that starts the server.")


def described_by(script: Path) -> Path | None:
    """The tool.json beside a script that names it as its entry (a tool of Lumo's), if there is one."""
    meta = script.parent / "tool.json"
    if script.name.lower() == "tool.json" or not meta.is_file():
        return None
    try:
        entry = json.loads(meta.read_text(encoding="utf-8-sig")).get("entry")
    except (OSError, ValueError, AttributeError):
        return None
    return meta if isinstance(entry, str) and entry.replace("\\", "/").split("/")[-1] == script.name else None


def plan(command: str, args: list, cwd: str | None, path_env: str | None = None) -> tuple[list[str], str | None]:
    """What to start for a server's command and arguments -> (argv, working folder).  A command that is a program on
    the PATH or a path to one is started as it is."""
    command = command.strip().strip('"')
    p = Path(os.path.expandvars(os.path.expanduser(command)))
    if not p.exists():
        found = shutil.which(command, path=path_env)     # npx, uvx ... (on Windows .cmd files, found by extension)
        if found:
            return [found, *args], cwd
        looks_like_path = any(c in command for c in "\\/:") or command.lower().endswith(SCRIPTS + (".exe", ".json"))
        if looks_like_path:
            raise PlanError(f"{command} doesn't exist. Check the path, or choose the file again.")
        raise PlanError(f"{command} isn't installed on this PC, or isn't on the PATH.")
    if p.is_dir():
        p = entry_in(p)
    p = p.resolve()
    here = cwd or str(p.parent)
    meta = described_by(p)
    if meta is not None:                                 # a script of Lumo's picked on its own: its tool.json says how
        p = meta
    if p.name.lower() == "tool.json" or (p.suffix.lower() in SCRIPTS and not is_mcp_server(p)):
        return [sys.executable, str(Path(__file__).resolve()), str(p), *args], here
    if p.suffix.lower() in SCRIPTS:
        return [*runner_for(p), str(p), *args], here
    if p.suffix.lower() in (".json", ".txt", ".md", ".toml", ".yaml", ".yml"):
        raise PlanError(f"{p.name} is a settings file, not a program. Choose the script or program that starts the "
                        "server.")
    return [str(p), *args], cwd                          # .exe, .bat, .cmd, a program without an extension


def friendly(command: str, e: OSError) -> str:
    """An OSError from starting a program, said for people (no WinError numbers)."""
    win = getattr(e, "winerror", None)
    name = Path(command).name or command
    if isinstance(e, FileNotFoundError) or win == 2:
        return f"{name} wasn't found. Check the path, or install the program."
    if win == 193 or getattr(e, "errno", None) == 8:
        return f"{name} isn't a program Windows can start. Choose a .py, .js or .exe file."
    if isinstance(e, PermissionError) or win == 5:
        return f"Windows didn't allow starting {name}. If it's a folder, choose the file inside that starts the server."
    return f"{name} could not be started: {e.strerror or e}"


# ------------------------------------------------------------------------------------------------ the file picker
PS_PICK = r"""
# sharp on a high-DPI screen (per-monitor), and Windows' own look, as every app's Open dialog
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class MantissaDpi {
  [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr value);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
'@
try { if (-not [MantissaDpi]::SetProcessDpiAwarenessContext([IntPtr]-4)) { [void][MantissaDpi]::SetProcessDPIAware() } }
catch { try { [void][MantissaDpi]::SetProcessDPIAware() } catch {} }
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true; ShowInTaskbar = $false}
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Title = 'Choose the file that starts the MCP server'
$d.AutoUpgradeEnabled = $true
$d.InitialDirectory = [Environment]::GetFolderPath('MyDocuments')
$d.Filter = 'Scripts and programs|*.py;*.pyw;*.js;*.mjs;*.cjs;*.ps1;*.exe;*.bat;*.cmd;tool.json;package.json|All files|*.*'
if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  [Console]::Out.Write($d.FileName)
}
"""
GENERIC = {"server", "main", "__main__", "app", "index", "tool", "package", "mcp_server", "mcp-server", "cli"}


def pick_file() -> str | None:
    """This PC's own Open dialog, on top of every window: the path chosen, or None when it was closed."""
    if os.name == "nt":
        ps = shutil.which("powershell") or "powershell"
        script = base64.b64encode(PS_PICK.encode("utf-16-le")).decode("ascii")   # (no quoting to get wrong)
        p = subprocess.run([ps, "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-EncodedCommand", script],
                           capture_output=True, timeout=900, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        out = p.stdout.decode("utf-8", "replace").strip()
        if not out and p.returncode != 0:
            err = p.stderr.decode("utf-8", "replace").strip().splitlines()
            raise PlanError(f"The file picker didn't open{': ' + err[0][:200] if err else ''}. Paste the file's path "
                            "instead.")
        return out or None
    for argv in (["zenity", "--file-selection", "--title=Choose the file that starts the MCP server"],
                 ["kdialog", "--getopenfilename"]):
        if shutil.which(argv[0]):
            p = subprocess.run(argv, capture_output=True, timeout=900)
            return p.stdout.decode("utf-8", "replace").strip() or None
    raise PlanError("This system has no file picker: paste the file's path instead.")


def suggested_name(path: str) -> str:
    """A server's name from the file picked: tool.json's own, else the file's or its folder's."""
    p = Path(path)
    if p.name.lower() == "tool.json":
        try:
            name = json.loads(p.read_text(encoding="utf-8-sig")).get("name")
            if name:
                return str(name)[:64]
        except (OSError, ValueError, AttributeError):
            pass
    stem = p.parent.name if p.stem.lower() in GENERIC else p.stem
    stem = re.sub(r"(?i)^(mcp[-_]?server[-_]?|mcp[-_])|([-_]mcp([-_]server)?)$", "", stem) or stem
    return stem[:64]


# ------------------------------------------------------------------------------------------------ the wrapper
def describe(target: Path) -> dict:
    """The one tool a script offers: from tool.json, else from the script itself."""
    if target.name.lower() == "tool.json":
        meta = json.loads(target.read_text(encoding="utf-8-sig"))
        entry = target.parent / str(meta.get("entry") or "")
        props, required = {}, []
        for prm in meta.get("params") or []:
            if not isinstance(prm, dict) or not prm.get("name"):
                continue
            kind = prm.get("type") if prm.get("type") in ("string", "integer", "number", "boolean", "object",
                                                           "array") else "string"
            props[prm["name"]] = {"type": kind, "description": str(prm.get("description") or "")}
            if prm.get("required"):
                required.append(prm["name"])
        return {"name": str(meta.get("name") or target.parent.name), "description": str(meta.get("description") or ""),
                "schema": {"type": "object", "properties": props, **({"required": required} if required else {})},
                "entry": entry, "args": [str(a) for a in meta.get("args") or []],
                "timeout": float(meta.get("timeout") or 120)}
    doc = ""
    if target.suffix.lower() in (".py", ".pyw"):
        try:
            doc = (ast.get_docstring(ast.parse(target.read_text(encoding="utf-8", errors="replace"))) or "")
        except (SyntaxError, ValueError, OSError):
            doc = ""
    return {"name": re.sub(r"[^A-Za-z0-9_-]", "_", target.stem), "entry": target, "args": [], "timeout": 120.0,
            "description": doc.strip().split("\n")[0] or f"Runs {target.name}.",
            "schema": {"type": "object", "properties": {"input": {
                "type": "string", "description": "What to give the script: text, or a JSON object."}}}}


def run_tool(tool: dict, arguments: dict) -> dict:
    """One call: the script with the arguments as JSON in LUMO_TOOL_INPUT and on its stdin; what it prints back."""
    entry = tool["entry"]
    if set(arguments) == {"input"} and isinstance(arguments["input"], str):   # the plain script's one input: a JSON
        try:                                                                 # object given as text goes as the object
            obj = json.loads(arguments["input"])
            if isinstance(obj, dict):
                arguments = obj
        except ValueError:
            pass
    if not entry.is_file():
        return {"content": [{"type": "text", "text": f"{entry} doesn't exist any more."}], "isError": True}
    data = json.dumps(arguments, ensure_ascii=False)
    env = {**os.environ, "LUMO_TOOL_INPUT": data, "MANTISSA_TOOL_INPUT": data, "PYTHONIOENCODING": "utf-8"}
    extra = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
    try:
        p = subprocess.run([*runner_for(entry), str(entry), *tool["args"]], input=data.encode("utf-8"),
                           capture_output=True, cwd=str(entry.parent), env=env, timeout=tool["timeout"], **extra)
    except subprocess.TimeoutExpired:
        return {"content": [{"type": "text", "text": f"the script took more than {tool['timeout']:g} s"}],
                "isError": True}
    except (OSError, PlanError) as e:
        msg = friendly(str(entry), e) if isinstance(e, OSError) else str(e)
        return {"content": [{"type": "text", "text": msg}], "isError": True}
    out = p.stdout[:MAX_OUTPUT].decode("utf-8", "replace").strip()
    err = p.stderr[:MAX_OUTPUT // 4].decode("utf-8", "replace").strip()
    if p.returncode != 0 and err:
        out = (out + "\n\n" if out else "") + err
    return {"content": [{"type": "text", "text": out or "(no output)"}], "isError": p.returncode != 0}


def serve(target: Path) -> int:
    """A stdio MCP server with the one tool (newline-delimited JSON-RPC 2.0, as serve/mcp.py speaks it)."""
    try:
        tool = describe(target)
        failure = None
    except (OSError, ValueError) as e:
        tool, failure = None, f"{target} can't be read: {e}"
    if failure:
        print(failure, file=sys.stderr, flush=True)
        return 1

    def send(msg):
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if not isinstance(m, dict) or "id" not in m or "method" not in m:
            continue                                     # notifications
        method, rid, params = m["method"], m["id"], m.get("params") or {}
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": params.get("protocolVersion") or "2025-06-18", "capabilities": {"tools": {}},
                "serverInfo": {"name": tool["name"], "version": "script"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [{
                "name": tool["name"], "description": tool["description"], "inputSchema": tool["schema"]}]}})
        elif method == "tools/call":
            if params.get("name") != tool["name"]:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "unknown tool"}})
            else:
                args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
                send({"jsonrpc": "2.0", "id": rid, "result": run_tool(tool, args)})
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not supported: {method}"}})
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8") if hasattr(sys.stdin, "reconfigure") else None
    if len(sys.argv) < 2:
        sys.exit("usage: mcp_script.py <tool.json or script>")
    sys.exit(serve(Path(sys.argv[1])))
