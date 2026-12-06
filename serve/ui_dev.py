#!/usr/bin/env python3
"""serve/ui_dev.py - the web app with the mock engine, to work on how it looks and behaves: no model, no GPU.

    python serve/ui_dev.py                  (START-UI-DEV.bat on Windows, ./ui-dev.sh elsewhere)
    python serve/ui_dev.py --port 8091      (any other server.py option goes through as it is)

The page is http://127.0.0.1:8090/ (not 8095, Mantissa's own port, so both can run at once and the browser keeps their
chats apart).  The answers are the files in serve/fixtures/ui_demo/, one a message in turn, round and round: headings,
lists, code, a table, a formula, a long reasoning, none at all.  Edit them, or add one, and start this again.
The files in serve/web are read at every request: change one and reload the page.
MANTISSA_MOCK_TOK_S sets the writing speed (default 120 characters a second; the mock writes a byte a token).
Nothing is written outside this folder: no config, no transcript, no server log, no models.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE / "fixtures" / "ui_demo"


def scripts() -> list[str]:
    files = sorted(DEMO.glob("*.md"))
    texts = [f.read_text(encoding="utf-8").strip() for f in files] or ["Ciao dal motore di prova."]
    return texts * 200                                  # (the mock repeats its last one: a long round instead)


def main() -> int:
    os.environ.setdefault("MANTISSA_MOCK_TOK_S", "120")
    os.environ["MANTISSA_TRANSCRIPT"] = "0"
    os.environ["MANTISSA_SERVER_LOG"] = "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""             # (the mock touches no GPU; this keeps anything it starts off one)
    os.environ.pop("MANTISSA_RESTART_ON_UPDATE", None)
    args = sys.argv[1:]
    if not any(x == "--port" or x.startswith("--port=") for x in args):
        args = ["--port", "8090"] + args
    argv = [str(HERE / "server.py"), "--engine", "mock", "--open"]
    for s in scripts():
        argv += ["--script", s]
    sys.argv = argv + args
    sys.path.insert(0, str(HERE.parent))
    from serve import server
    print("[ui-dev] the mock engine: no model, no GPU. Change serve/web and reload the page; Ctrl+C stops it.",
          flush=True)
    return server.main()


if __name__ == "__main__":
    sys.exit(main())
