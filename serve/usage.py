"""serve/usage.py - what Mantissa served: Settings > Usage.

Every finished request adds to the running model's count: the prompt it read new, the prompt it reused from its own
cache, what it wrote, and the engine's clock for each (so the page can say the average writing and reading speed).  The
count is kept per model (per run config) and per day in token-usage.json beside the configs, so it adds up across
starts; "this start" is the server's own.

The file before it, token-savings.json (the old "Usage and savings" page, with API prices), is read once when there is
no token-usage.json yet: its tokens carry over, its prices are dropped."""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, timedelta
from pathlib import Path

FILE = "token-usage.json"
OLD_FILE = "token-savings.json"
DAYS_KEPT = 400                # (the page shows the last 30; a year and a bit stays in the file)
COUNTS = ("requests", "input", "cached", "output", "prefilled", "prompt_ms", "generated", "decode_ms")


def ledger_path(config: Path, env=None) -> Path | None:
    """Where the count is kept: beside the run config, or MANTISSA_USAGE_PATH (a file; its folder must be writable, the
    temporary file is written next to it; MANTISSA_SAVINGS_PATH, its name before, is read too).  "off" (or "none",
    "0") keeps no file: the count lives only until the stop."""
    e = os.environ if env is None else env
    v = (e.get("MANTISSA_USAGE_PATH") or e.get("MANTISSA_SAVINGS_PATH") or "").strip()
    if v.lower() in ("off", "none", "0"):
        return None
    return Path(v).expanduser() if v else Path(config).parent / FILE


def zero() -> dict:
    return {k: 0 for k in COUNTS}


def rates(c: dict) -> dict:
    """The averages a count gives: writing (tokens the engine generated over its decode clock) and reading (new prompt
    tokens over the prefill clock), in tokens per second; None where nothing was timed."""
    dec = c.get("generated", 0) / (c["decode_ms"] / 1000) if c.get("decode_ms") else None
    pre = c.get("prefilled", 0) / (c["prompt_ms"] / 1000) if c.get("prompt_ms") else None
    return {"decode_tok_s": None if dec is None else round(dec, 1),
            "prefill_tok_s": None if pre is None else round(pre, 1),
            "busy_s": round((c.get("prompt_ms", 0) + c.get("decode_ms", 0)) / 1000, 1)}


def _counts(d) -> dict:
    out = zero()
    if isinstance(d, dict):
        for k in COUNTS:
            v = d.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                out[k] = v
    return out


def _from_savings(old: dict) -> dict:
    """token-savings.json's tokens, as this file keeps them (its "bands" summed; no clock, so no speeds there)."""
    doc = {"since": old.get("since") or time.time(), "models": {}, "days": {}}
    for key, m in (old.get("models") or {}).items():
        if not isinstance(m, dict):
            continue
        c = zero()
        for b in (m.get("bands") or {}).values():
            for k in ("requests", "input", "cached", "output"):
                c[k] += int((b or {}).get(k, 0) or 0)
        doc["models"][key] = {"model": m.get("model"), "quant": m.get("quant"), "since": m.get("since"), **c}
    return doc


class Ledger:
    """The running model's count (`key`: its config's file name), the others' from the file, and the days; one lock."""

    def __init__(self, path: Path | None, key: str, model: str, quant: str | None = None):
        self.path = Path(path) if path else None
        self.key, self.model, self.quant = key, model, quant
        self.lock = threading.Lock()
        self.save_failed = False                      # (one log line for a file that cannot be written, not one per request)
        self.started = time.time()
        self.start = zero()
        self.doc = {"since": time.time(), "models": {}, "days": {}}
        if self.path is not None:
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("models"), dict):
                    self.doc = d
            except FileNotFoundError:
                try:                                  # (the page before: its tokens carry over, once)
                    d = json.loads((self.path.parent / OLD_FILE).read_text(encoding="utf-8"))
                    if isinstance(d, dict) and isinstance(d.get("models"), dict):
                        self.doc = _from_savings(d)
                except (OSError, ValueError):
                    pass
            except (OSError, ValueError):
                pass
        if not isinstance(self.doc.get("days"), dict):
            self.doc["days"] = {}
        for k, m in list(self.doc["models"].items()):
            if not isinstance(m, dict):
                del self.doc["models"][k]
            else:
                m.update(_counts(m))
        me = self.doc["models"].setdefault(key, {"since": time.time(), **zero()})
        me.update(model=model, quant=quant)

    def add(self, prompt_tokens: int, reused: int, output: int, prompt_ms: float | None = None,
            decode_ms: float | None = None, generated: int | None = None, now: float | None = None):
        """One finished request: `prompt_tokens` in all, `reused` of them from the conversation cache, `output` written;
        the engine's clock for reading the new part (`prompt_ms`) and for writing (`generated` tokens in `decode_ms`)."""
        now = time.time() if now is None else now
        reused = max(0, min(int(reused or 0), int(prompt_tokens or 0)))
        fresh = max(0, int(prompt_tokens or 0) - reused)
        add = {"requests": 1, "input": fresh, "cached": reused, "output": max(0, int(output or 0))}
        if prompt_ms and prompt_ms > 0 and fresh:
            add.update(prefilled=fresh, prompt_ms=float(prompt_ms))
        if decode_ms and decode_ms > 0 and generated:
            add.update(generated=int(generated), decode_ms=float(decode_ms))
        day = date.fromtimestamp(now).isoformat()
        with self.lock:
            me = self.doc["models"][self.key]
            me["last"] = now
            dd = self.doc["days"].setdefault(day, {})
            for c in (me, self.start, dd):
                for k, v in add.items():
                    c[k] = c.get(k, 0) + v
            if len(self.doc["days"]) > DAYS_KEPT:
                for k in sorted(self.doc["days"])[:-DAYS_KEPT]:
                    del self.doc["days"][k]
            self._save()

    def _save(self):
        if self.path is None:
            return
        try:
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.doc, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            self.save_failed = False
        except OSError as e:
            if not self.save_failed:
                print(f"[mantissa] could not save the usage count ({self.path.name}): {e}; the count is kept in memory "
                      "(MANTISSA_USAGE_PATH names another file, 'off' keeps none)", flush=True)
            self.save_failed = True

    def answers(self) -> int:
        """How many requests the running model has answered here, in every start."""
        with self.lock:
            return self.doc["models"][self.key].get("requests", 0)

    def summary(self) -> dict:
        """What /metrics carries (every second): the answers and tokens counted, for Settings' list of pages."""
        with self.lock:
            ms = self.doc["models"].values()
            return {"requests": sum(m.get("requests", 0) for m in ms),
                    "tokens": sum(m.get("input", 0) + m.get("cached", 0) + m.get("output", 0) for m in ms)}

    def report(self, days: int = 30, today: date | None = None) -> dict:
        """Settings > Usage (GET /api/usage): the totals, each model's, this start's and the last `days` days."""
        with self.lock:
            total, models = zero(), []
            for key, m in self.doc["models"].items():
                c = _counts(m)
                for k in COUNTS:
                    total[k] += c[k]
                models.append({"key": key, "model": m.get("model"), "quant": m.get("quant"), "since": m.get("since"),
                               "last": m.get("last"), "running": key == self.key, **c, **rates(c)})
            models.sort(key=lambda x: (not x["running"], -(x["input"] + x["cached"] + x["output"])))
            today = today or date.today()
            series = []
            for i in range(days - 1, -1, -1):
                d = (today - timedelta(days=i)).isoformat()
                c = _counts(self.doc["days"].get(d))
                series.append({"date": d, "requests": c["requests"], "read": c["input"] + c["cached"],
                               "wrote": c["output"]})
            active = sum(1 for v in self.doc["days"].values() if _counts(v)["requests"])
            return {"since": self.doc.get("since"), "total": {**total, **rates(total)}, "models": models,
                    "days": series, "active_days": active,
                    "start": {"model": self.model, "quant": self.quant, "started": self.started, **self.start,
                              **rates(self.start)}}

    def reset(self):
        """Start the count again: every model's, the days' and this start's."""
        with self.lock:
            self.doc = {"since": time.time(), "days": {},
                        "models": {self.key: {"since": time.time(), **zero(), "model": self.model, "quant": self.quant}}}
            self.start = zero()
            self.started = time.time()
            self._save()

