"""serve/test_ui_dev.py - serve/ui_dev.py starts the mock engine with the demo answers, on 8090, and no GPU.

    python -m pytest serve/test_ui_dev.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server, ui_dev  # noqa: E402


def test_demo_answers_each_end_their_reasoning():
    texts = sorted(ui_dev.DEMO.glob("*.md"))
    assert texts
    for f in texts:
        assert "</think>" in f.read_text(encoding="utf-8"), f.name   # (the chat template opens the reasoning)


def test_argv(monkeypatch):
    seen = {}

    def fake_main():
        seen["argv"] = list(sys.argv)
        return 0
    monkeypatch.setattr(server, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["ui_dev.py"])
    for k in ("MANTISSA_MOCK_TOK_S", "MANTISSA_TRANSCRIPT", "MANTISSA_SERVER_LOG", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(k, "x")                      # (restored after the test: main() sets them)
    monkeypatch.delenv("MANTISSA_MOCK_TOK_S")
    assert ui_dev.main() == 0
    a = seen["argv"]
    assert a[1:4] == ["--engine", "mock", "--open"] and a[-2:] == ["--port", "8090"]
    assert a.count("--script") >= len(list(ui_dev.DEMO.glob("*.md"))) * 2
    import os
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["MANTISSA_TRANSCRIPT"] == "0"
    monkeypatch.setattr(sys, "argv", ["ui_dev.py", "--port", "8091"])
    ui_dev.main()
    assert "8090" not in seen["argv"] and seen["argv"][-2:] == ["--port", "8091"]
