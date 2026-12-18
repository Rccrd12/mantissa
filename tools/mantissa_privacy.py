"""tools/mantissa_privacy.py - a report people paste in public (the dashboard's Copy report, --report's
mantissa-report.txt) says nothing about who they are, and its log excerpt stays readable.

    scrub(text)               the user's folders as placeholders (%LOCALAPPDATA%, %APPDATA%, %USERPROFILE% on Windows,
                              ~ elsewhere), any other user's name in a path as <user>, the PC's name as <pc>, and API
                              keys or tokens (Hugging Face, OpenAI, GitHub, a Bearer header, a --api-key value) as ***
    secret_env(env)           a config's "env" with the values of the settings named like a secret as ***
    telling(lines, pattern)   the log lines `pattern` picks, a line that comes again shown once, where it came last, with
                              how many times it came; "no error" alone does not pick a line
"""
from __future__ import annotations

import os
import re
import socket
from pathlib import Path

SECRET_NAME = re.compile(r"key|token|secret|password|auth", re.I)
TOKENS = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
                    r"github_pat_[A-Za-z0-9_]{20,}|xox[abprs]-[A-Za-z0-9-]{10,})")
BEARER = re.compile(r"(\bBearer\s+)[^\s\"',;]+", re.I)
# a flag whose value is a secret: --api-key X, --hf-token=X
SECRET_FLAG = re.compile(r"(--[\w-]*(?:key|token|secret|password)[\w-]*(?:=|\s+))(?!--)[^\s\"',;]+", re.I)
# another user's folder: C:\Users\<name>\..., /mnt/c/Users/<name>/..., /home/<name>/..., /Users/<name>/...
OTHER_USER = re.compile(r"((?:\b[A-Za-z]:|/mnt/[A-Za-z])[\\/]+(?:Users|Documents and Settings)[\\/]+|(?<![\w.])/home/|"
                        r"(?<![\w.:\\/])/Users/)"
                        r"(?!(?:Public|Default|All Users|<user>)(?:[\\/]|$))([^\\/\r\n\"'<>|:;,()]{1,64}?)(?=[\\/])",
                        re.I)
OTHER_USER_END = re.compile(r"((?:\b[A-Za-z]:|/mnt/[A-Za-z])[\\/]+Users[\\/]+|(?<![\w.])/home/)"
                            r"(?!(?:Public|Default|<user>)\b)([^\s\\/\"'<>|:;,()]+)(?=[\s\"',;)]|$)", re.I | re.M)
NO_ERROR = re.compile(r"\bno errors?\b", re.I)


def _path_pattern(folder: str) -> re.Pattern:
    """A folder however it is written: either slash, doubled backslashes (JSON), any case."""
    parts = [re.escape(p) for p in re.split(r"[\\/]+", folder.rstrip("\\/")) if p]
    lead = r"[\\/]+" if folder[:1] in "\\/" else ""
    return re.compile(lead + r"[\\/]+".join(parts) + r"(?![^\\/\s\"'<>|:;,()])", re.I)


def _folders(env, home: str | None, windows: bool) -> list:
    """(folder, placeholder) for this user's folders, the longest first so %LOCALAPPDATA% wins over %USERPROFILE%."""
    pairs = []
    if windows:
        for name in ("LOCALAPPDATA", "APPDATA", "USERPROFILE"):
            v = env.get(name)
            if v:
                pairs.append((v, f"%{name}%"))
    if home:
        pairs.append((home, "%USERPROFILE%" if windows else "~"))
    seen, out = set(), []
    for folder, ph in sorted(pairs, key=lambda p: -len(p[0])):
        key = folder.rstrip("\\/").replace("\\", "/").lower()
        if key in seen or key.count("/") < 1 or len(key) < 4:     # (never a drive or / alone)
            continue
        seen.add(key)
        out.append((_path_pattern(folder), ph))
    return out


def scrub(text: str, env=None, home: str | None = None, host: str | None = None, windows: bool | None = None) -> str:
    """`text` without the user's name, the PC's name or a secret (the module's note).  `env`, `home`, `host` and
    `windows` are this PC's unless given (tests)."""
    env = os.environ if env is None else env
    windows = os.name == "nt" if windows is None else windows
    if home is None:
        try:
            home = str(Path.home())
        except (RuntimeError, KeyError):
            home = None
    for pat, ph in _folders(env, home, windows):
        text = pat.sub(lambda m, ph=ph: ph, text)
    text = OTHER_USER.sub(r"\1<user>", text)
    text = OTHER_USER_END.sub(r"\1<user>", text)
    names = {env.get("USERNAME"), env.get("USER"), env.get("LOGNAME"), Path(home).name if home else None}
    for name in sorted({n for n in names if n and len(n) >= 2 and n.lower() not in ("root", "user", "users")},
                       key=len, reverse=True):
        # the user's name as a folder of its own anywhere else (D:\genti\models)
        text = re.sub(r"(?<=[\\/])" + re.escape(name) + r"(?=[\\/\s\"',;)]|$)", "<user>", text, flags=re.I | re.M)
    if host is None:
        try:
            host = env.get("COMPUTERNAME") or socket.gethostname()
        except OSError:
            host = None
    for h in {host, (host or "").split(".")[0]}:
        if h and len(h) >= 3 and h.lower() not in ("localhost", "mantissa"):
            text = re.sub(r"(?<![\w-])" + re.escape(h) + r"(?![\w-])", "<pc>", text, flags=re.I)
    text = TOKENS.sub("***", text)
    text = BEARER.sub(r"\1***", text)
    return SECRET_FLAG.sub(r"\1***", text)


def secret_env(env: dict) -> dict:
    """A config's settings, the values of those named like a secret (an API key, a token) as ***."""
    return {k: ("***" if SECRET_NAME.search(k) else v) for k, v in (env or {}).items()}


def telling(lines, pattern: re.Pattern, keep: int | None = None) -> list:
    """The lines `pattern` picks, each once where it came last, "(N times)" after one that came more than once; the last
    `keep` of them.  A line picked only by its "no error" (an engine saying all went well) is not one of them."""
    count, last = {}, {}
    for i, ln in enumerate(lines):
        ln = ln.strip()
        if not ln or not pattern.search(NO_ERROR.sub("", ln)):
            continue
        count[ln] = count.get(ln, 0) + 1
        last[ln] = i
    out = [ln + (f"  ({count[ln]} times)" if count[ln] > 1 else "") for ln in sorted(last, key=last.get)]
    return out[-keep:] if keep else out
