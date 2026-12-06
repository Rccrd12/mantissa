#!/usr/bin/env bash
# Mantissa's app with the mock engine (serve/ui_dev.py): no model, no GPU. Opens http://127.0.0.1:8090/ (in a window
# of its own if pywebview is installed in .venv-ui, else in the browser);
# change a file in serve/web and reload the page. Windows: START-UI-DEV.bat.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv-ui/bin/python ]; then python3 -m venv .venv-ui; fi
.venv-ui/bin/python -c "import jinja2" 2>/dev/null || .venv-ui/bin/python -m pip install --quiet --disable-pip-version-check jinja2 psutil
exec .venv-ui/bin/python serve/ui_dev.py "$@"
