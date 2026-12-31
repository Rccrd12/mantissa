"""tools/setup_web.py: the setup in Mantissa's window - its board, its page's API, the answers back to the setup, a
failure's Try again, a stop.  python -m unittest discover -s tools -p "test_*.py" """
from __future__ import annotations

import http.client
import itertools
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup as S  # noqa: E402
import setup_web as W  # noqa: E402


def call(url: str, method: str = "GET", path: str = "/", body=None, token: str | None = None, headers=None):
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    h = dict(headers or {})
    if token is not None:
        h["X-Setup-Token"] = token
    data = None if body is None else json.dumps(body)
    if data is not None:
        h["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    try:
        return r.status, json.loads(raw or b"null")
    except ValueError:
        return r.status, raw


class Run:
    """setup_web.run with `body` in a thread, as mantissa.py runs it; the page's address from the window's note."""

    def __init__(self, body, app_token: str = "secret-of-this-start"):
        self.dir = tempfile.TemporaryDirectory()
        self.note = os.path.join(self.dir.name, ".mantissa-app-ready.json")
        self.result, self.error = None, None
        self.thread = threading.Thread(target=self._go, args=(body, app_token), daemon=True)
        self.thread.start()
        for _ in range(200):
            if os.path.exists(self.note):
                break
            time.sleep(0.02)
        note = json.loads(Path(self.note).read_text(encoding="utf-8"))
        self.state_note = note
        self.url = note["url"]
        self.token = self.url.split("?t=")[1]

    def _go(self, body, app_token):
        try:
            self.result = W.run(body, "9.9.9", None, "START-MANTISSA.bat", self.note, app_token)
        except BaseException as e:                      # noqa: BLE001 - the test reads it
            self.error = e

    def state(self, until=lambda s: True, timeout: float = 10):
        end = time.time() + timeout
        while time.time() < end:
            code, s = call(self.url, path="/api/state?rev=-1", token=self.token)   # (now, not a long poll)
            assert code == 200, (code, s)
            if until(s):
                return s
            time.sleep(0.05)
        raise AssertionError("the board never got there")

    def answer(self, value):
        s = self.state(lambda s: s["question"] is not None)
        return call(self.url, "POST", "/api/answer", {"id": s["question"]["id"], "value": value}, self.token)

    def end(self, timeout: float = 10):
        self.thread.join(timeout)
        assert not self.thread.is_alive()
        S.UI = None
        self.dir.cleanup()


class TestText(unittest.TestCase):
    def test_paragraphs_join_a_terminal_lines_and_keep_commands_apart(self):
        p = W.paragraphs(["  The model is 27.1 GB in 2 files; 2 still to download, about 27 GB, into",
                          r"    D:\models\Qwen   (412 GB free there)",
                          "  The exact commands (resumable: running them again continues an interrupted download):",
                          "    curl -L --fail -o a.gguf https://huggingface.co/x",
                          "  You can also run them yourself (or download the files any other way into that folder), then",
                          "  run START-MANTISSA.bat again."])
        self.assertEqual(p[0], {"text": "The model is 27.1 GB in 2 files; 2 still to download, about 27 GB, into"})
        self.assertEqual(p[1], {"code": r"D:\models\Qwen   (412 GB free there)"})
        self.assertIn("text", p[2])
        self.assertEqual(p[3], {"code": "curl -L --fail -o a.gguf https://huggingface.co/x"})
        self.assertTrue(p[4]["text"].endswith("then run START-MANTISSA.bat again."))

    def test_questions_get_words_for_their_answers(self):
        q, labels, d = W.question_of("  Download about 27 GB now with these commands? (y/n)", ["y", "n"], "n")
        self.assertEqual(q, "Download about 27 GB now?")
        self.assertEqual(labels, [("Yes", "y"), ("No", "n")])
        self.assertEqual(d, 1)
        q, labels, d = W.question_of("  m = measure, y = draft with it, n = no drafting (m/y/n)", ["m", "y", "n"], "m")
        self.assertEqual(q, "")
        self.assertEqual(labels, [("Measure", "m"), ("Draft with it", "y"), ("No drafting", "n")])
        self.assertEqual(d, 0)
        q, labels, _ = W.question_of("Which one?", ["1", "2"], "1")
        self.assertEqual(labels, [("1", "1"), ("2", "2")])


class TestPlain(unittest.TestCase):
    def test_the_page_says_it_short(self):
        self.assertEqual(W.plain("the pack (the engine's index of the model file) and the MTP drafter"),
                         "the pack and the MTP drafter")
        self.assertEqual(W.plain("the model (Qwen4-35B-A3B · ISTA-DASLab GSQ-RCO-IQ3_XXS)"), "the model")
        self.assertEqual(W.brief("ok", "model: Qwen4-35B-A3B · UD-Q4_K_S (34 GB) - unsloth's GGUF of Qwen4-35B-A3B "
                                       "(Apache License 2.0, Qwen/Qwen4-35B-A3B's card)"), "model: Qwen4-35B-A3B · UD-Q4_K_S")
        self.assertEqual(W.brief("ok", "context: 64K tokens (recommended for this PC's VRAM); its KV cache: 0.4 GB"),
                         "context: 64K tokens")
        self.assertEqual(W.brief("ok", "Python 3.12.10 (C:\\Mantissa\\python)"), "Python 3.12.10")
        self.assertEqual(W.brief("warn", "D:\\ is on a spinning hard disk: use an NVMe SSD (--models-dir)"),
                         "D:\\ is on a spinning hard disk: use an NVMe SSD")
        self.assertEqual(W.brief("warn", "a disk (slow) is slow"), "a disk (slow) is slow")
        me = "START-MANTISSA.bat"
        self.assertEqual(W.window_hint("let the download finish, or delete the file and run START-MANTISSA.bat "
                                       "--download-model", me), "let the download finish")
        self.assertEqual(W.window_hint("check the connection, then run START-MANTISSA.bat --download-model again: it "
                                       "continues where it stopped", me), "check the connection")
        self.assertEqual(W.window_hint("run START-MANTISSA.bat --setup to repair it", me), "")
        self.assertEqual(W.window_hint("free some space", me), "free some space")


class TestBoard(unittest.TestCase):
    def test_a_setup_with_fewer_steps(self):
        # Inkling 2 Mini: its own steps on the page (setup.UI.plan), not the nine of Qwen4-35B-A3B's
        b = W.Board(W.WindowBridge(None), "9", "START-MANTISSA.bat", None)
        b.ev_step(1, "checking this PC")
        b.ev_plan({1: "This PC", 2: "Choices", 4: "Engine", 5: "Model", 6: "Tokenizer", 8: "Config"})
        b.ev_step(2, "your choices")
        st = b.state()["steps"]
        self.assertEqual([(x["n"], x["short"]) for x in st],
                         [(1, "This PC"), (2, "Choices"), (4, "Engine"), (5, "Model"), (6, "Tokenizer"), (8, "Config")])

    def test_another_model_at_step_5_keeps_the_names_of_the_steps_done(self):
        """Qwen's steps to the model, then one of the folder's own on llama.cpp: no step under its long title, no name
        listed twice."""
        import mantissa
        b = W.Board(W.WindowBridge(None), "9", "START-MANTISSA.bat", None)
        for n, title in ((1, "checking this PC"), (2, "your choices"), (3, "Python packages and llama.cpp's source"),
                         (4, "the engine"), (5, "the model")):
            b.ev_step(n, title)
        b.ev_plan({**mantissa.LLAMA_STEPS, 7: "Download"})
        shown = lambda: [k for k, _ in itertools.groupby(x["short"] for x in b.state()["steps"])]   # noqa: E731
        self.assertEqual(shown(), ["This PC", "Choices", "Download", "Preparing"])
        for n, title in ((4, "llama.cpp"), (5, "the model"), (8, "the configuration")):
            b.ev_step(n, title)
            self.assertEqual(shown(), ["This PC", "Choices", "Download", "Preparing"], n)

    def test_what_runs_now_and_the_bar_say_it_once(self):
        b = W.Board(W.WindowBridge(None), "9", "START-MANTISSA.bat", None)
        b.ev_step(5, "the model (Qwen4-35B-A3B · ISTA-DASLab GSQ-RCO-IQ3_XXS)")
        self.assertEqual(b.steps[5]["title"], "The model")
        b.ev_say("  Looking for them on this PC first (Hugging Face's and LM Studio's folders) ...")
        self.assertEqual(b.doing, "Looking for them on this PC first")
        b.ev_say("  Downloading the model ...")
        self.assertEqual(b.doing, "Downloading the model")
        b.ev_progress("4.1 / 27.1 GB (15%) · 197 MB/s · 1 min left", 0.15)
        self.assertEqual(b.bar, (0.15, "4.1 / 27.1 GB · 197 MB/s · 1 min left"))

    def test_what_the_card_says_is_never_a_command(self):
        b = W.Board(W.WindowBridge(None), "9", "START-MANTISSA.bat", None)
        b.ev_step(5, "the model")
        b.ev_say("  The model is 27.1 GB in 2 files")
        b.ev_say(r"    mkdir D:\models\Qwen")
        b.ev_say(r"    D:\models\Qwen   (412 GB free there)")
        b.ev_say("  > curl -L -o a.gguf https://huggingface.co/x")
        b.ev_say("mkdir D:\\models")
        self.assertEqual(b.last, "The model is 27.1 GB in 2 files")

    def test_a_failures_hint_keeps_what_to_do(self):
        me = "START-MANTISSA.bat"
        self.assertEqual(W.window_hint(f"install the newest driver from https://www.nvidia.com/drivers, restart, and run {me} again", me),
                         "install the newest driver from https://www.nvidia.com/drivers, restart, and try again")
        self.assertEqual(W.window_hint(f"run {me} again", me), "")
        self.assertEqual(W.window_hint(f"let the download finish, or delete the file and run {me} --download-model", me),
                         "let the download finish")


class TestPage(unittest.TestCase):
    def tearDown(self):
        S.UI = None

    def test_a_setup_answered_on_the_page(self):
        def body():
            S.model_named("Qwen4-35B-A3B")
            S.step(1, "this PC")
            S.ok("GPU 0: RTX 5070 Laptop, 8 GB")
            S.warn("a spinning disk")
            S.say("  Building ...")
            S.progress("layer 3 of 40", 3 / 40)
            S.step(2, "your choices")
            pick = S.UI.choose("Which quant?", ["the smaller, the less RAM;", "the larger, the closer."],
                               [("GSQ-RCO-IQ3_XXS  27.1 GB", "recommended for this PC", "11.3 GiB of experts"),
                                ("UD-Q4_K_S  34.2 GB", None, "17.5 GiB")], 0)
            S.say("  The model is 27.1 GB, into")
            S.say(r"    D:\models   (412 GB free there)")
            S.say("  The exact commands:")
            S.say(r"    curl -L -o D:\models\a.gguf https://huggingface.co/x")
            yes = S.UI.confirm("Download the model now?", [("Model", "Qwen4"), ("Size", "about 27 GB")], "Download",
                               "Not now")
            S.say("  Building ...")
            again = S.ask("  Copy it (1 GB)? (y/n)", ["y", "n"], "y", False)
            return f"{pick}-{yes}-{again}"

        r = Run(body)
        self.assertEqual(r.state_note["state"], "setup")
        code, _ = call(r.url, path="/health")
        self.assertEqual(code, 200)
        s = r.state(lambda s: s["question"] is not None)
        q = s["question"]
        self.assertEqual((q["kind"], q["question"], q["default"]), ("choose", "Which quant?", 0))
        self.assertEqual(q["options"][0]["note"], "recommended for this PC")
        self.assertEqual(q["intro"], ["the smaller, the less RAM; the larger, the closer."])
        self.assertEqual(s["model"], "Qwen4-35B-A3B")
        one = next(x for x in s["steps"] if x["n"] == 1)
        self.assertEqual(one["state"], "warn")
        self.assertEqual([n["kind"] for n in one["notes"]], ["ok", "warn"])
        self.assertEqual([x["n"] for x in s["steps"]], list(range(1, 10)))     # (the steps still to come too)
        code, out = call(r.url, path="/api/out?step=1&from=0", token=r.token)
        self.assertEqual(code, 200)
        self.assertIn("Building ...", [line["text"].strip() for line in out["lines"]])
        # an answer that is not one of the question's, or for another question: refused
        self.assertEqual(call(r.url, "POST", "/api/answer", {"id": q["id"], "value": 7}, r.token)[0], 409)
        self.assertEqual(call(r.url, "POST", "/api/answer", {"id": q["id"] + 1, "value": 1}, r.token)[0], 409)
        self.assertEqual(call(r.url, "POST", "/api/answer", {"id": q["id"], "value": 1}, r.token)[0], 200)
        # the download: what, how much, where - and nothing said before it (the commands are in the log only)
        s = r.state(lambda s: s["question"] is not None and s["question"]["kind"] == "confirm")
        q = s["question"]
        self.assertEqual((q["question"], q["context"], q["values"]), ("Download the model now?", [], [True, False]))
        self.assertEqual([o["label"] for o in q["options"]], ["Download", "Not now"])
        self.assertEqual(q["facts"], [{"name": "Model", "value": "Qwen4"}, {"name": "Size", "value": "about 27 GB"}])
        self.assertEqual(call(r.url, "POST", "/api/answer", {"id": q["id"], "value": True}, r.token)[0], 200)
        # a question after a line that says what runs: none of the lines before it
        s = r.state(lambda s: s["question"] is not None and s["question"]["kind"] == "yn")
        q = s["question"]
        self.assertEqual((q["question"], q["context"]), ("Copy it (1 GB)?", []))
        self.assertEqual(call(r.url, "POST", "/api/answer", {"id": q["id"], "value": "y"}, r.token)[0], 200)
        r.end()
        self.assertIsNone(r.error)
        self.assertEqual(r.result, "1-True-y")
        # done: the page says Mantissa starts while the model loads (the window ends what runs now itself)
        s = r.state(lambda s: s["phase"] == "starting")
        code, _ = call(r.url, "POST", "/api/app/quit", {}, headers={"X-Mantissa-App": "secret-of-this-start"})
        self.assertEqual(code, 409)

    def test_the_models_folder_typed_or_picked_and_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            def body():
                S.step(2, "your choices")
                return S.UI.folder("Where should the model go?", ["a fast SSD"], Path(tmp) / "models", 1.0, "Qwen")

            r = Run(body)
            s = r.state(lambda s: s["question"] is not None)
            q = s["question"]
            self.assertEqual((q["kind"], q["path"], q["sub"]), ("folder", str(Path(tmp) / "models"), "Qwen"))
            self.assertEqual(q["info"]["error"], "")                # (not there yet: made by the download)
            code, info = call(r.url, path="/api/folder?path=relative/path", token=r.token)
            self.assertTrue(info["error"])
            code, info = call(r.url, path="/api/folder?path=" + str(Path(tmp) / "x"), token=r.token)
            self.assertEqual(info["error"], "")
            self.assertGreater(info["free_gb"], 0)
            self.assertEqual(call(r.url, "POST", "/api/answer", {"id": q["id"], "value": "nope"}, r.token)[0], 409)
            want = str(Path(tmp) / "elsewhere")
            self.assertEqual(call(r.url, "POST", "/api/answer", {"id": q["id"], "value": want}, r.token)[0], 200)
            r.end()
            self.assertEqual(r.result, want)

    def test_every_choice_on_one_card(self):
        """The choices' card: the models with their quants and contexts, the folder (checked for the quant chosen),
        the speed test; Install sends them all, an answer the card does not offer is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            spec = {"question": "How should Mantissa be set up?", "intro": ["All set."], "model": 0, "path": tmp,
                    "measure_label": "Measure", "measure_about": "10-40 minutes",
                    "models": [{"id": "qwen", "label": "Qwen4", "note": "recommended", "about": "", "measure": True,
                                "quants": [{"id": "q3", "label": "Q3", "size_gb": 1, "need_gb": 1, "sub": "Q-3",
                                            "note": None, "about": "", "memory": ["a", "b"]},
                                           {"id": "q4", "label": "Q4", "size_gb": 2, "need_gb": 1e9, "sub": "Q-4",
                                            "note": None, "about": "", "memory": ["a", "b"]}],
                                "quant": 0, "context": 1,
                                "contexts": [{"value": 32768, "label": "32K"}, {"value": 65536, "label": "64K"}]},
                               {"id": "ik2", "label": "Inkling", "note": None, "about": "", "measure": False,
                                "quants": [{"id": "", "label": "Q4", "size_gb": 1, "need_gb": 1, "sub": "Ink",
                                            "note": None, "about": "", "memory": None}],
                                "quant": 0, "context": 0, "contexts": [{"value": 16384, "label": "16K"}]}]}

            def body():
                S.step(2, "your choices")
                return S.UI.choices(spec)

            r = Run(body)
            q = r.state(lambda s: s["question"] is not None)["question"]
            self.assertEqual((q["kind"], q["model"], q["path"], len(q["models"])), ("choices", 0, tmp, 2))
            # the folder as the page checks it: for the quant chosen (the larger one does not fit)
            self.assertEqual(call(r.url, path=f"/api/folder?path={tmp}&sub=Q-3", token=r.token)[1]["error"], "")
            self.assertIn("free there", call(r.url, path=f"/api/folder?path={tmp}&sub=Q-4", token=r.token)[1]["error"])
            post = lambda v: call(r.url, "POST", "/api/answer", {"id": q["id"], "value": v}, r.token)[0]  # noqa: E731
            self.assertEqual(post({"model": 0, "quant": 1, "context": 0, "folder": tmp, "measure": True}), 409)
            self.assertEqual(post({"model": 0, "quant": 5, "context": 0, "folder": tmp, "measure": True}), 409)
            self.assertEqual(post({"model": 1, "quant": 0, "context": 1, "folder": tmp, "measure": True}), 409)
            self.assertEqual(post("q3"), 409)
            self.assertEqual(post({"model": 1, "quant": 0, "context": 0, "folder": tmp, "measure": True}), 200)
            r.end()
            self.assertIsNone(r.error)
            self.assertEqual(r.result, {"model": "ik2", "quant": "", "context": 16384, "folder": tmp,
                                        "measure": False,         # (Inkling has no speed test)
                                        "tune": False})           # (a card without the tuning's box)

    def test_another_model_typed_on_the_card(self):
        """Another model typed on the choices' card: its header read (tools/model_add.py, faked here), a repository's
        files listed, a model that won't run here refused, one that runs added to the card's models (the contexts it
        was trained for) and chosen with Install - the setup then gets its verdict."""
        from unittest.mock import patch
        import model_add as MA
        moe = {"kind": "file", "ok": True, "family": "moe", "untested": False, "engine": "MoE engine",
               "name": "Qwen3 30B A3B Instruct 2507", "file_name": "Qwen3-30B-A3B-Instruct-2507",
               "architecture": "qwen3moe", "repo": "someone/Qwen3-30B-A3B-GGUF", "quant": "Q4_K_M", "path": None,
               "source": "someone/Qwen3-30B-A3B-GGUF:Q4_K_M", "size_gb": 0.5, "context_trained": 65536,
               "gated": False, "need_token": False, "problems": [], "warnings": [MA.NOT_MEASURED],
               "notes": [MA.MOE_LIMITS]}
        answers = {"someone/Qwen3-30B-A3B-GGUF": {"kind": "repo", "repo": "someone/Qwen3-30B-A3B-GGUF", "gated": False,
                                                  "need_token": False,
                                                  "quants": [{"quant": "Q4_K_M", "size_gb": 18.6, "files": 1}]},
                   "someone/Qwen3-30B-A3B-GGUF:Q4_K_M": moe,
                   "someone/Dense-GGUF:Q4_K_M": dict(moe, ok=False, family=None, problems=["it is a dense model"]),
                   "someone/Gemma-GGUF:Q4_K_M": dict(moe, family="gemma4", source="someone/Gemma-GGUF:Q4_K_M",
                                                     context_trained=None),
                   "ISTA/Qwen4-GGUF:Q3": dict(moe, family="qwen", listed="q3", source="ISTA/Qwen4-GGUF:Q3"),
                   "/m/nano.gguf": dict(moe, family="mistral5", listed="UD", name="Mistral 5 Nano", repo=None, quant=None,
                                        path="/m/nano.gguf", source="/m/nano.gguf", size_gb=26.8)}

        row = {"where": "", "path": "/m/x.gguf", "size_gb": 1.0, "files": 1, "ok": True, "problems": []}
        answers["/m"] = {"kind": "folder", "path": "/m", "partial": False, "files": [
            dict(row, name="gemma", family="gemma4", engine="MoE engine"),
            dict(row, name="qwen3", family="moe", engine="MoE engine"),
            dict(row, name="later", ok=None, family=None, engine=None)]}

        def look(source, quant=None, opener=None):
            key = f"{source}:{quant}" if quant else source
            if key not in answers:
                raise ValueError("someone/x isn't on Hugging Face.")
            return answers[key]

        with tempfile.TemporaryDirectory() as tmp, patch.object(MA, "look", look):
            ctxs = [{"value": v, "label": f"{v // 1024}K", "note": None} for v in (8192, 32768, 131072)]
            spec = {"question": "How should Mantissa be set up?", "intro": [], "model": 0, "path": tmp,
                    "measure_label": "Measure", "measure_about": "",
                    "add_contexts": ctxs, "add_context": 32768, "add_families": ["qwen", "moe", "mistral5"],
                    "add_own": {"mistral5": {"contexts": ctxs[:2], "context": 1, "extra_gb": 6.9}},
                    "warnings": [{"text": "Answers may be slower.", "tip": "System"}],
                    "models": [{"id": "qwen", "label": "Qwen4", "note": None, "about": "", "measure": True,
                                "quants": [{"id": "q3", "label": "Q3", "size_gb": 1, "need_gb": 1, "sub": "Q-3",
                                            "note": None, "about": "", "memory": None}],
                                "quant": 0, "context": 0, "contexts": [{"value": 65536, "label": "64K"}]}]}

            def body():
                S.step(2, "your choices")
                return S.UI.choices(spec)

            r = Run(body)
            q = r.state(lambda s: s["question"] is not None)["question"]
            get = lambda p: call(r.url, path=p, token=r.token)[1]   # noqa: E731
            self.assertEqual(get("/api/look?source=someone/x")["error"], "someone/x isn't on Hugging Face.")
            self.assertEqual(get("/api/look?source=someone/Qwen3-30B-A3B-GGUF")["verdict"]["kind"], "repo")
            no = get("/api/look?source=someone/Dense-GGUF&quant=Q4_K_M")
            self.assertEqual((no["verdict"]["ok"], "models" in no), (False, False))
            no = get("/api/look?source=someone/Gemma-GGUF&quant=Q4_K_M")      # (no Gemma 4 engine on this PC)
            self.assertEqual(no["verdict"]["problems"], ["the MoE engine doesn't run on this PC's GPU"])
            there = get("/api/look?source=/m")                                       # (a folder: its models to pick)
            self.assertEqual(("models" in there, [(f["name"], f["ok"], f["problems"]) for f in there["verdict"]["files"]]),
                             (False, [("qwen3", True, []), ("later", None, []),
                                      ("gemma", False, ["the MoE engine doesn't run on this PC's GPU"])]))
            self.assertEqual(q["warnings"], spec["warnings"])
            got = get("/api/look?source=ISTA/Qwen4-GGUF&quant=Q3")                   # (on the card already: chosen there)
            self.assertEqual((got["index"], got["quant"], [m["id"] for m in got["models"]]), (0, 0, ["qwen"]))
            got = get("/api/look?source=/m/nano.gguf")                               # (here, its drafter and encoder not)
            m = got["models"][got["index"]]
            self.assertEqual((m["label"], len(m["contexts"]), m["context"]), ("Mistral 5 Nano", 2, 1))
            self.assertEqual({k: m["quants"][0][k] for k in ("on_pc", "left_gb", "need_gb")},
                             {"on_pc": True, "left_gb": 6.9, "need_gb": 7.9})
            got = get("/api/look?source=someone/Qwen3-30B-A3B-GGUF&quant=Q4_K_M")
            self.assertEqual((got["index"], [m["id"] for m in got["models"]]), (1, ["qwen", "add"]))
            m = got["models"][1]
            self.assertEqual((m["label"], m["measure"], m["warnings"], m["about"]),
                             ("Qwen3 30B A3B Instruct 2507", False, [MA.NOT_MEASURED], MA.MOE_LIMITS))
            self.assertEqual([c["value"] for c in m["contexts"]], [8192, 32768])     # (trained for 64K)
            self.assertEqual(m["context"], 1)
            self.assertEqual({k: m["quants"][0][k] for k in ("id", "label", "need_gb", "sub")},
                             {"id": "someone/Qwen3-30B-A3B-GGUF:Q4_K_M", "label": "Q4_K_M", "need_gb": 1.5,
                              "sub": "someone--Qwen3-30B-A3B-GGUF"})
            self.assertEqual(len(get("/api/look?source=someone/Qwen3-30B-A3B-GGUF&quant=Q4_K_M")["models"]), 2)
            self.assertEqual(len(r.state()["question"]["models"]), 2)               # (the board has it too)
            post = lambda v: call(r.url, "POST", "/api/answer", {"id": q["id"], "value": v}, r.token)[0]  # noqa: E731
            self.assertEqual(post({"model": 1, "quant": 0, "context": 2, "folder": tmp}), 409)
            self.assertEqual(post({"model": 1, "quant": 0, "context": 1, "folder": tmp, "measure": True}), 200)
            r.end()
            self.assertIsNone(r.error)
            self.assertEqual(r.result, {"model": "add", "quant": "someone/Qwen3-30B-A3B-GGUF:Q4_K_M", "context": 32768,
                                        "folder": tmp, "measure": False, "tune": False, "verdict": moe})

    def test_browse_picks_a_file_or_its_folder(self):
        from unittest.mock import patch
        r = Run(lambda: S.ask("Go? (y/n)", ["y", "n"], "y", False))
        r.state(lambda s: s["question"] is not None)
        with patch.object(W.pick_path, "model", lambda start: f"{start}/m.gguf"):
            self.assertEqual(call(r.url, "POST", "/api/pick-model", {"start": "/x"}, r.token)[1], {"path": "/x/m.gguf"})
            self.assertEqual(call(r.url, "POST", "/api/pick-model", {"start": "/x"}, "wrong")[0], 403)
        r.answer("y")
        r.end()

    def test_not_found_the_user_shows_where_it_is(self):
        """The model not found: a place on this PC where the user has it (checked as it is typed), or "" for the
        download - anything else refused."""
        with tempfile.TemporaryDirectory() as tmp:
            def body():
                S.step(5, "the model")
                one = S.UI.locate("The model is not on this PC", ["Show where it is."], "Download it (29 GB)")
                two = S.UI.locate("The model is not on this PC", ["It is not there."], "Download it (29 GB)")
                return one, two

            r = Run(body)
            q = r.state(lambda s: s["question"] is not None)["question"]
            self.assertEqual((q["kind"], [o["label"] for o in q["options"]]), ("locate", ["Download it (29 GB)"]))
            nowhere = str(Path(tmp) / "nowhere")
            self.assertFalse(call(r.url, path=f"/api/have?path={nowhere}", token=r.token)[1]["exists"])
            post = lambda v: call(r.url, "POST", "/api/answer", {"id": q["id"], "value": v}, r.token)[0]  # noqa: E731
            self.assertEqual(post(nowhere), 409)
            self.assertEqual(post("relative"), 409)
            self.assertEqual(post(tmp), 200)
            q = r.state(lambda s: s["question"] is not None and s["question"]["id"] != q["id"])["question"]
            self.assertEqual(post(""), 200)
            r.end()
            self.assertIsNone(r.error)
            self.assertEqual(r.result, (tmp, None))

    def test_a_model_of_the_folder_shown_is_picked(self):
        """The models in the folder shown: only one of those listed, and that can run, is an answer."""
        row = {"where": "", "size_gb": 1.0, "files": 1, "family": "moe", "engine": "MoE engine", "problems": []}
        there = {"folder": "/m", "partial": False, "note": "", "models": [
            dict(row, name="mine", path="/m/mine.gguf", ok=True), dict(row, name="later", path="/m/later.gguf", ok=None),
            dict(row, name="half", path="/m/half.gguf", ok=False, problems=["it is incomplete"])]}

        def body():
            S.step(5, "the model")
            return S.UI.locate("The model is not on this PC", ["It is not there."], "Download it (29 GB)", there=there)

        r = Run(body)
        q = r.state(lambda s: s["question"] is not None)["question"]
        self.assertEqual(q["there"], there)
        post = lambda v: call(r.url, "POST", "/api/answer", {"id": q["id"], "value": v}, r.token)[0]  # noqa: E731
        for no in ({"model": "/m/half.gguf"}, {"model": "/etc/passwd"}, {"model": ["/m/mine.gguf"]}, {}, {"whole": True}):
            self.assertEqual(post(no), 409, no)
        self.assertEqual(post({"model": "/m/mine.gguf", "more": 1}), 200)
        r.end()
        self.assertIsNone(r.error)
        self.assertEqual(r.result, {"model": "/m/mine.gguf"})

    def test_the_whole_pc_searched_when_offered_and_asked(self):
        def body():
            S.step(5, "the model")
            one = S.UI.locate("The model is not in the usual places", ["Mantissa looked."], "Download it (29 GB)",
                              "Search the whole PC")
            two = S.UI.locate("The model is not on this PC", ["Mantissa searched every drive."], "Download it (29 GB)")
            return one, two

        r = Run(body)
        q = r.state(lambda s: s["question"] is not None)["question"]
        self.assertEqual(q["whole"], "Search the whole PC")
        post = lambda q, v: call(r.url, "POST", "/api/answer", {"id": q["id"], "value": v}, r.token)[0]  # noqa: E731
        self.assertEqual(post(q, {"whole": True}), 200)
        q = r.state(lambda s: s["question"] is not None and s["question"]["id"] != q["id"])["question"]
        self.assertEqual(q["whole"], "")
        self.assertEqual(post(q, {"whole": True}), 409)                 # (not offered any more)
        self.assertEqual(post(q, ""), 200)
        r.end()
        self.assertIsNone(r.error)
        self.assertEqual(r.result, (True, None))

    def test_the_search_on_the_page_and_its_stop(self):
        def body():
            S.step(5, "the model")
            spec = {"whole": False, "t0": time.time(), "folders": 0, "where": "D", "frac": None, "stopping": False,
                    "places": [{"label": "Downloads", "path": "D", "state": "run", "folders": 3}]}
            S.UI.searching(spec)
            if not S.UI.search_stop.wait(10):
                return "never stopped"
            S.UI.searching(None)
            return "stopped"

        r = Run(body)
        s = r.state(lambda s: s["search"] is not None)
        self.assertEqual(s["search"]["places"][0]["state"], "run")
        self.assertFalse(call(r.url, "POST", "/api/stop-search", {}, "wrong")[0] == 200)
        self.assertTrue(call(r.url, "POST", "/api/stop-search", {}, r.token)[1]["ok"])
        r.end()
        self.assertEqual(r.result, "stopped")

    def test_a_folder_without_room_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("free there", W.folder_info(tmp, 1e9)["error"])
            (Path(tmp) / "Qwen").mkdir()
            (Path(tmp) / "Qwen" / "a.gguf").write_bytes(b"x" * 1000)
            self.assertEqual(W.folder_info(tmp, 0.0000005, "Qwen")["need_gb"], 0)   # (a download begun there counts)

    def test_only_this_start_and_this_pc_reach_the_api(self):
        def body():
            S.step(1, "this PC")
            return S.ask("Go? (y/n)", ["y", "n"], "y", False)

        r = Run(body)
        self.assertEqual(call(r.url, path="/api/state?rev=-1")[0], 403)                # no token
        self.assertEqual(call(r.url, path="/api/state?rev=-1", token="guess")[0], 403)
        port = urlparse(r.url).port
        self.assertEqual(call(r.url, path="/api/state?rev=-1", token=r.token,
                              headers={"Host": f"evil.example:{port}"})[0], 403)   # (DNS rebinding)
        self.assertEqual(call(r.url, path="/../setup_web.py")[0], 404)
        self.assertEqual(call(r.url, path="/setup.js")[0], 200)
        self.assertEqual(call(r.url, "POST", "/api/app/quit", {}, headers={"X-Mantissa-App": "nope"})[0], 403)
        r.answer("y")
        r.end()
        self.assertEqual(r.result, "y")

    def test_a_failure_waits_on_the_page_and_try_again_exits_77(self):
        def body():
            S.step(5, "the model")
            S.fail("not enough free space in D:\\models", "free some space")

        r = Run(body)
        s = r.state(lambda s: s["question"] is not None)
        self.assertEqual(s["question"]["kind"], "fail")
        self.assertEqual(s["failure"], {"msg": "not enough free space in D:\\models", "hint": "free some space"})
        self.assertNotEqual(json.loads(Path(r.note).read_text())["state"], "failed")   # (the page says it, not the splash)
        r.answer("retry")
        r.end()
        self.assertIsInstance(r.error, SystemExit)
        self.assertEqual(r.error.code, W.RETRY_EXIT)

    def test_a_failure_closed_ends_mantissa(self):
        r = Run(lambda: S.fail("no NVIDIA GPU found"))
        r.answer("close")
        r.end()
        self.assertIsInstance(r.error, SystemExit)
        self.assertEqual(r.error.code, 0)

    def test_nothing_downloaded_asks_to_set_up_again(self):
        r = Run(lambda: None)
        s = r.state(lambda s: s["question"] is not None)
        self.assertEqual(s["question"]["kind"], "nothing")
        r.answer("retry")
        r.end()
        self.assertEqual(r.error.code, W.RETRY_EXIT)

    def test_the_window_closed_stops_the_setup(self):
        def body():
            S.step(1, "this PC")
            S.ask("Go? (y/n)", ["y", "n"], "y", False)
            return "answered"

        r = Run(body)
        r.state(lambda s: s["question"] is not None)
        code, _ = call(r.url, "POST", "/api/app/quit", {}, headers={"X-Mantissa-App": "secret-of-this-start"})
        self.assertEqual(code, 200)
        r.end()
        self.assertIsInstance(r.error, KeyboardInterrupt)


if __name__ == "__main__":
    unittest.main()
