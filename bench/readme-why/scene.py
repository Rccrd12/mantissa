#!/usr/bin/env python3
"""The app with the mock engine playing two short scenes for shots.js: python3 scene.py FOLDER [server.py's options].

1. The model copies two files, edits the copies and answers: the file tools and the differences are the app's own.
2. It asks to run a command that wants the internet: the card is the app's own, and shots.js never allows it (the sandbox
   itself is only on Windows, so here the app is only told that it is there).
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "serve")]
docs = Path(sys.argv[1]).resolve() / "Documents"
docs.mkdir(parents=True, exist_ok=True)
(docs / "expenses.py").write_text('''import csv

def total(path):
    rows = csv.reader(open(path))
    next(rows)
    return sum(float(r[1]) for r in rows)

print(total("expenses.csv"))
''')
(docs / "README.md").write_text('''# Expenses

Prints the total of expenses.csv.

    python expenses.py
''')


def call(name: str, **args) -> str:
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


SCENES = [
    call("workspace_copy", path=docs / "expenses.py"),
    call("workspace_copy", path=docs / "README.md"),
    call("workspace_edit", path="expenses.py", old='    rows = csv.reader(open(path))\n    next(rows)\n    return '
         'sum(float(r[1]) for r in rows)', new='    with open(path, newline="") as f:\n        return '
         'sum(float(row["amount"]) for row in csv.DictReader(f))'),
    call("workspace_edit", path="README.md", old="Prints the total of expenses.csv.",
         new="Prints the total of the `amount` column of expenses.csv."),
    "Done: both copies are changed, and your files are as they were.",
    call("run_command", command="pip install matplotlib", reason="Install the chart library", internet="true"),
]

if __name__ == "__main__":
    os.environ.update(MANTISSA_TRANSCRIPT="0", MANTISSA_SERVER_LOG="0", MANTISSA_MOCK_TOK_S="2000")
    from serve import sandbox, server
    sandbox._available.update(ok=True, why="")
    sys.argv = [str(REPO / "serve/server.py"), "--engine", "mock", *(x for s in SCENES for x in ("--script", "</think>\n\n" + s)), *sys.argv[2:]]
    sys.exit(server.main())
