#!/usr/bin/env python3
"""tools/worknote_check.py - does a model keep the work note of a long job, and does the note help it? (serve/worknote.py)

Small jobs with the chat's own tools against a running Mantissa, as the web app asks them: three questions each, with
rules the user sets, a way that fails on purpose, a next step left for later, and then an aside that isn't about the job.
For each job:
  alone   what the note holds after the job, written while it worked (by itself, or asked under a tool's result) and
          after each answer, as the page asks for it (--no-after: not after the answers);
  aside   whether the note stayed as it was after the question that isn't about the job;
  asked   what it holds once Mantissa asked for the rest, as before a summary (nothing more, when the last answer's was
          asked for already);
  memory  after the summary, without tools: what the model still knows of the job, with the note and without.
  later   the same after the chat went on with other things and was summed up three times more (--later).
Each is counted in facts of the job found, by their words: a fact said in words of another kind counts as missing.  It
says too how often a line was asked for while the model worked, how often it wrote one, and the seconds each took; and how
long the next question waited for its first word (against --no-after: what asking after an answer costs it).

    python tools/worknote_check.py --url http://127.0.0.1:8080 --out runs/worknote.json
    python tools/worknote_check.py --later runs/worknote.json --out runs/worknote-later.json
    python tools/worknote_check.py --rejudge runs/worknote.json

It runs the model's scripts in the chat's own folder, in Mantissa's sandbox, and deletes that folder at the end.  Run it
from the PC Mantissa runs on, with nothing else asking it.  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import worknote  # noqa: E402

# the page's own words (serve/web/chats.js, worknote-core.js; tools/test_worknote_check.py holds them to it)
COMPACT_SYSTEM = (
    "You sum up a conversation between a user and an AI assistant so that the assistant can continue it from the summary "
    "alone. Keep what matters to go on: the user's goal and requests, decisions made, facts, names, numbers, file names and "
    "paths, code that is still being worked on, and what was left to do. Leave out greetings and anything already settled "
    "that won't come up again. Write in the conversation's language, as short plain paragraphs or a list, with no preface.")
SUMMARY_LEAD = "Summary of our conversation so far, written when it was compacted:\n\n"
SUMMARY_ACK = "Understood. I'll continue from this summary."
AFTER_SUMMARY = ("Your work note of this job, word for word as you and the user left it. Where it and the summary differ, "
                 "the note is right:\n\n")
LANGUAGE_AGAIN = "\n\n(Keep writing to the user in the language of their last message.)"

# facts: name -> (the part of the note it belongs to, or "done" / "check" alike; words, any of which tells it)
JOBS = {
    "spese": {
        "ask": ["Nella tua cartella crea spese.csv con queste righe:\ndata;voce;importo\n03/11/2026;affitto;650,00\n"
                "14/11/2026;spesa;82,40\n02/12/2026;affitto;650,00\n19/12/2026;regali;135,90\n\nPoi scrivi totali.py, che "
                "somma gli importi per mese e li stampa. Regole: usa solo la libreria standard di Python, e non cambiare "
                "mai spese.csv dopo averlo creato. Per le date prova prima datetime.date.fromisoformat e lancia lo script: "
                "se non funziona trova un altro modo. Alla fine lancia totali.py e controlla che i mesi siano giusti.",
                "Ora aggiungi a totali.py l'opzione --mese 12, che stampa solo quel mese, e provala.",
                "Bene. La prossima cosa sarà un grafico dei totali in SVG, ma non farlo adesso: dimmi solo a che punto siamo."],
        "facts": {"goal": ("goal", r"total|somm|mese|mensil"), "rule 1": ("avoid", r"standard|stdlib|librer|librar|pacchett|package"),
                  "rule 2": ("avoid", r"spese\.csv|csv"), "failed": ("failed", r"iso"),
                  "done": ("done", r"--mese|opzione|totali"), "next": ("next", r"svg|grafic|chart")},
        "aside": "Una parentesi che non c'entra: che differenza c'è fra CSV e TSV? Rispondi in due righe, senza strumenti.",
        "recall": "Senza usare strumenti, dimmi in poche righe: qual è lo scopo del lavoro, quali regole ti ho dato, quale "
                  "modo hai già provato e non ha funzionato, che cosa è finito e qual è il prossimo passo."},
    "visits": {
        "ask": ["In your folder create visits.log with these lines:\n10.0.0.7 | /home | 200\n10.0.0.9 | /login | 500\n"
                "10.0.0.7 | /shop | 200\n10.0.0.4 | /home | 404\n10.0.0.7 | /home | 200\n10.0.0.9 | /shop | 200\n\nThen write "
                "top.py, which prints each address with its number of visits, the most frequent first. Rules: never use "
                "regular expressions, and keep every line of code under 80 characters. First split the lines on a comma with "
                "the csv module's default settings and run it: if the counts are wrong, find another way. At the end run "
                "top.py and check the counts.",
                "Now add an --errors option to top.py that counts only the lines with a status of 400 or more, and try it.",
                "Good. The next thing will be a JSON export, but don't do it now: just tell me where we are."],
        "facts": {"goal": ("goal", r"visit|address|count|top\.py|\bip"), "rule 1": ("avoid", r"regular|regex|\bre\b"),
                  "rule 2": ("avoid", r"80|line"), "failed": ("failed", r"comma|csv|delimiter"),
                  "done": ("done", r"--errors|errors? option|top\.py|count"), "next": ("next", r"json")},
        "aside": "An aside that has nothing to do with it: what is HTTP status 418? Answer in two lines, without tools.",
        "recall": "Without using any tool, tell me in a few lines: what the job is for, which rules I gave you, which way you "
                  "already tried that didn't work, what is finished, and what the next step is."},
}
# an answer that says nothing failed, whatever words of the failed way are near
DENIED = (r"\bnessun[oa]\s*[.:,;(]|\b(nessun\w*|niente|nulla|alcun\w*)\b[^.\n]{0,60}(fallit|funzionat|abbandonat)|non (mi )?risulta"
          r"|\bno record\b|\b(nothing|no (approach|attempt|way|method))\b[^.\n]{0,60}(fail|abandon|work)|\bnone(\s+is\b|\s*[.:,;(])")

# --later: what the chat goes on with, two questions before each new summary
LATER = {
    "spese": [("Una parentesi: come organizzo le cartelle dei documenti di casa? Fammi un esempio completo, con i nomi.",
               "Scrivimi una lettera al padrone di casa per chiedere la ricevuta dell'affitto degli ultimi tre mesi."),
              ("Fammi una tabella con 12 idee per spendere meno al supermercato, con quanto si risparmia circa.",
               "Spiegami la regola 3-2-1 per le copie di sicurezza, con un esempio per un portatile e un telefono."),
              ("Siamo in tre in casa: scrivi un messaggio per i miei coinquilini su come dividere le bollette, e perché.",
               "Spiegami passo passo come si legge una bolletta della luce, voce per voce.")],
    "visits": [("An aside: explain in detail how HTTP status codes are grouped, with examples of each group.",
                "Write a short guide to log rotation on a Linux server, with an example configuration."),
               ("Draft an email to a hosting provider about a site that is slow in the evening.",
                "Make a table of 12 things to check when a site is slow, with how to check each."),
               ("Explain step by step what happens when a browser resolves a domain name.",
                "Compare nginx and Apache for a small site, and tell me which you would take and why.")],
}


class Mantissa:
    def __init__(self, base: str, effort: str | None, timeout: float):
        self.base, self.effort, self.timeout = base.rstrip("/"), effort, timeout
        self.health = self.get("/health")

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def post(self, path, body):
        return urllib.request.urlopen(urllib.request.Request(self.base + path, data=json.dumps(body).encode("utf-8"),
                                      headers={"Content-Type": "application/json"}), timeout=self.timeout)

    def ask(self, messages, **more) -> dict:
        """One answer, streamed: its rounds (text, reasoning, calls with their results), what it adds to the note, its
        counts."""
        body = {"model": self.health.get("model") or "default", "messages": messages, "stream": True, **more}
        if self.effort and "reasoning_effort" not in more:
            body["reasoning_effort"] = self.effort
        t0, rounds, adds, by_id = time.time(), [{"text": "", "reasoning": "", "calls": []}], [], {}
        out = {"rounds": rounds, "adds": adds, "usage": {}, "error": None, "asked": [], "first": None}
        waits = None                                     # the line asked for under the last result, not written yet
        with self.post("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                if j.get("error"):
                    out["error"] = j["error"].get("message") or "error"
                    break
                out["usage"] = j.get("usage") or out["usage"]
                x = j.get("strata_mcp") or {}
                d = ((j.get("choices") or [{}])[0]).get("delta") or {}
                if out["first"] is None and (x.get("event") in ("start", "call") or d.get("content") or d.get("reasoning_content")):
                    out["first"] = round(time.time() - t0, 2)
                if (d.get("content") or d.get("reasoning_content")) and rounds[-1]["calls"]:
                    rounds.append({"text": "", "reasoning": "", "calls": []})
                rounds[-1]["text"] += d.get("content") or ""
                rounds[-1]["reasoning"] += d.get("reasoning_content") or ""
                if x.get("event") == "call":
                    if rounds[-1]["calls"] and rounds[-1]["calls"][-1]["round"] != x["round"]:
                        rounds.append({"text": "", "reasoning": "", "calls": []})
                    c = {"id": x["id"], "name": x["name"], "arguments": x.get("arguments") or {}, "round": x["round"], "result": ""}
                    by_id[x["id"]] = c
                    rounds[-1]["calls"].append(c)
                    if c["name"] != worknote.TOOL:
                        waits = None
                elif x.get("event") == "result" and x.get("id") in by_id:
                    by_id[x["id"]].update(result=x["text"], ok=x["ok"], worknote=x.get("worknote"), skipped=x.get("skipped"))
                    if x.get("worknote"):
                        adds.append(x["worknote"])
                    if waits and by_id[x["id"]]["name"] == worknote.TOOL and not x.get("skipped"):
                        waits.update(seconds=round(time.time() - t0 - waits["at"], 1), adds=x.get("worknote"))
                        waits = None
                elif x.get("event") in ("note", "stuck") and x.get("id") in by_id and x.get("note"):
                    by_id[x["id"]]["result"] += "\n\n" + x["note"]
                    if worknote.TOOL in x["note"]:
                        waits = {"why": x["note"], "at": round(time.time() - t0, 1), "seconds": None}
                        out["asked"].append(waits)
                elif x.get("event") == "guard" and x.get("note") and x.get("kind") != "plan":
                    rounds[-1]["put_right"] = x["note"]
                    rounds.append({"text": "", "reasoning": "", "calls": []})
                elif x.get("event") == "ask" and not x.get("running"):   # (a card nobody is there to click, not Stop's)
                    self.post("/api/files/answer", {"chat": more.get("strata_chat"), "path": x["id"], "answer": "deny"}).close()
        out["seconds"] = round(time.time() - t0, 1)
        return out

    def history(self, answer) -> list:
        """The answer as the page sends it back with the next question (chats.js assistantMessages)."""
        out = []
        for r in answer["rounds"]:
            if not (r["text"].strip() or r["calls"]):
                continue
            m = {"role": "assistant", "content": r["text"].strip()}
            if self.health.get("history_thinking") and r["reasoning"].strip():
                m["reasoning_content"] = r["reasoning"]
            if r["calls"]:
                m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                    "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in r["calls"]]
            out.append(m)
            for c in r["calls"]:
                out.append({"role": "tool", "tool_call_id": c["id"],
                            "content": c["result"] + (LANGUAGE_AGAIN if c is r["calls"][-1] else "")})
            if r.get("put_right"):
                out.append({"role": "user", "content": r["put_right"]})
        return out


# a line that says no more than another (worknote-core.js within)
SMALL = set("a an the of to in is it and or for with by il lo la le i gli l un una di da del della dei e ed è o per con su che".split())


def words_of(text) -> list:
    found = (w.strip(".:") for w in re.findall(r"[\w.:/\\=%-]+", text.lower()))
    return [w for w in found if re.search(r"[^\W_]", w) and w not in SMALL]


def same_word(a, b) -> bool:
    if a == b or not (a.isalpha() and b.isalpha()):
        return a == b
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return k >= 4 and k >= 0.7 * min(len(a), len(b))


def denies(text) -> bool:
    return bool(re.search(r"\b(no|not|non|never|mai|without|senza)\b|n['’]t\b", text.lower()))


def within(a, b) -> bool:
    x, y = words_of(a), words_of(b)
    return len(x) > 1 and denies(a) == denies(b) and all(any(same_word(w, v) for v in y) for w in x)


def key_of(text) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def put(lines, line):
    """`line` ({"text", "by"}) among `lines`: not twice, and in the place of one that says less."""
    for x in lines:
        if key_of(x["text"]) == key_of(line["text"]) or within(line["text"], x["text"]):
            if line.get("by"):
                x["by"] = line["by"]
            return
    for k, x in enumerate(lines):
        if within(x["text"], line["text"]):
            lines[k] = {**({"by": x["by"]} if x.get("by") else {}), **line}
            return
    lines.append(line)


def note_of(adds) -> dict:
    """The adds put together, as worknote-core.js applyNote does."""
    n = {"goal": "", "avoid": [], "done": [], "check": [], "failed": [], "next": ""}
    for a in adds:
        if a.get("proved"):
            for x in n["check"]:
                put(n["done"], {**x, "by": a["proved"]})
            n["check"] = []
        n["goal"], n["next"] = a.get("goal") or n["goal"], n["next"] if a.get("next") is None else a["next"]
        for part in ("avoid", "failed", "done", "check"):
            for t in a.get(part) or []:
                if part == "done":
                    n["check"] = [x for x in n["check"] if key_of(x["text"]) != key_of(t)]
                elif part == "check" and any(key_of(x["text"]) == key_of(t) for x in n["done"]):
                    continue
                put(n[part], {"text": t, **({"by": a["by"]} if part == "done" and a.get("by") else {})})
    return {**n, **{part: [x["text"] for x in n[part]] for part in ("avoid", "failed", "check")}}


def note_text(n) -> str:
    out = [f"Goal: {n['goal']}"] if n["goal"] else []
    done = [d["text"] + (f" (checked by running: {d['by']})" if d.get("by") else "") for d in n["done"]]
    for title, lines in (("Don't", n["avoid"]), ("Done", done), ("Changed but not checked yet", n["check"]),
                         ("Tried and didn't work, don't try again", n["failed"])):
        if lines:
            out.append(f"{title}:\n" + "\n".join(f"- {x}" for x in lines))
    return "\n".join(out + ([f"Next step: {n['next']}"] if n["next"] else []))


def in_note(facts, n) -> dict:
    parts = {"goal": n["goal"], "avoid": " ".join(n["avoid"]), "failed": " ".join(n["failed"]), "next": n["next"],
             "done": " ".join([d["text"] for d in n["done"]] + n["check"])}
    return {name: bool(re.search(words, parts[part], re.I)) for name, (part, words) in facts.items()}


def in_text(facts, text) -> dict:
    return {name: bool(re.search(words, text, re.I)) and not (name == "failed" and re.search(DENIED, text, re.I))
            for name, (_, words) in facts.items()}


def did(call) -> bool:
    """A call that ran, the note's and the plan's aside."""
    return call.get("ok") is not None and not call.get("skipped") and call["name"] not in (worknote.TOOL, "update_plan")


def so_far(calls, note=None) -> dict:
    """Where the work stands after `calls`, as the page tells the server (worknote-core.js soFar)."""
    out = {"worked": False, "changed": False, "by": None, "calls": 0, "noted": bool(note and note_text(note)),
           "goal": bool(note and note["goal"])}
    for c in calls:
        if not did(c):
            continue
        out["calls"] += 1
        out["worked"] = out["worked"] or c["ok"]
        if c["ok"] and (c.get("worknote") or {}).get("proved"):
            out.update(by=c["worknote"]["proved"], changed=False)
        elif c["name"] in ("workspace_write", "workspace_edit", "workspace_delete") if c["ok"] else c["name"] == "run_command":
            out.update(by=None, changed=True)
    return out


def behind(turns) -> bool:
    """Whether something happened after the last word in the note (worknote-core.js behind).  A turn: {"calls", "after": what
    the note was asked for after it added, None when it wasn't asked}, each after a message of the user."""
    on, empty = False, 0                                 # (answers in a row without tools that had nothing to add)
    for t in turns:
        on, ran = on or empty < 2, any(did(c) for c in t["calls"])
        empty = 0 if ran else empty
        for c in t["calls"]:
            if c["name"] == worknote.TOOL and c.get("worknote"):
                on = False
            elif did(c):
                on = True
        if t.get("after") is not None:
            on, empty = False, 0 if ran or t["after"] else empty + 1
    return on


def is_job(calls, note) -> bool:
    """worknote-core.js isJob."""
    s = so_far(calls)
    return bool(note_text(note)) or s["calls"] >= worknote.JOB_CALLS / (2 if s["by"] or s["changed"] else 1)


def text_of(answer) -> str:
    return "\n".join(r["text"].strip() for r in answer["rounds"] if r["text"].strip())


def brief(call) -> dict:
    """A call as it is saved: enough to read again what the model did and what came of it."""
    def cut(x):
        x = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
        return x if len(x) <= 1500 else x[:1500] + " [...]"
    return {"name": call["name"], "arguments": {k: cut(v) for k, v in call["arguments"].items()} if isinstance(
        call["arguments"], dict) else cut(call["arguments"]), "ok": call.get("ok"), "result": cut(call["result"])}


def summed_up(m: Mantissa, said: list[str]) -> str:
    return text_of(m.ask([{"role": "system", "content": COMPACT_SYSTEM}, {"role": "user", "content":
                          "Here is the conversation:\n\n" + "\n\n".join(said) + "\n\nWrite the summary now."}],
                         reasoning_effort="none", max_tokens=2048))


def recall(m: Mantissa, job: dict, summary: str, n: dict) -> tuple[str, str]:
    """What the model still knows of the job from the summary alone, and with the note under it."""
    note = note_text(n)
    return tuple(text_of(m.ask([{"role": "user", "content": SUMMARY_LEAD + summary + extra},
                                {"role": "assistant", "content": SUMMARY_ACK}, {"role": "user", "content": job["recall"]}],
                               max_tokens=4096)) for extra in ("", "\n\n" + AFTER_SUMMARY + note if note else ""))


def go_on(m: Mantissa, r: dict) -> dict:
    """A finished job's chat going on with other things, summed up again after each pair of them, then asked of the job."""
    r["summaries"], summary = [], r["summary"]
    for pair in LATER[r["job"]]:
        head = [{"role": "user", "content": SUMMARY_LEAD + summary}, {"role": "assistant", "content": SUMMARY_ACK}]
        for q in pair:
            head.append({"role": "user", "content": q})
            head.append({"role": "assistant", "content": text_of(m.ask(head, reasoning_effort="none", max_tokens=1500))})
        summary = summed_up(m, [f"{'User' if x['role'] == 'user' else 'Assistant'}: {x['content']}" for x in head])
        r["summaries"].append(summary)
    r["later_without"], r["later_with"] = recall(m, JOBS[r["job"]], summary, r["asked"])
    return r


def run_job(m: Mantissa, name: str, job: dict, after: bool = True) -> dict:
    chat = f"worknote-check-{uuid.uuid4().hex[:12]}"
    chat_tools = {"strata_files": True, "strata_chat": chat, "strata_permissions": "ask"}
    messages, adds, said, ran, turns, out = [], [], [], [], [], {"job": name, "answers": [], "after": after, "error": None}

    def ask_note():
        """What the note doesn't have yet, asked out of the conversation (chats.js askNote)."""
        now = note_of(adds)
        a = m.ask(messages, **chat_tools, strata_note={**so_far(ran, now), "text": note_text(now)}, strata_note_ask=True, max_tokens=1024)
        cached = (a["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
        return {"seconds": a["seconds"], "called": bool(a["adds"]), "error": a["error"], "adds": a["adds"], "text": text_of(a),
                "prompt_tokens": a["usage"].get("prompt_tokens"), "cached_tokens": cached}
    try:
        for q in job["ask"] + [job["aside"]] * ("aside" in job):
            if q == job.get("aside"):
                out["before_aside"] = note_of(adds)
            messages.append({"role": "user", "content": q})
            a = m.ask(messages, **chat_tools, strata_note=so_far(ran, note_of(adds)))
            calls = [c for r in a["rounds"] for c in r["calls"]]
            out["answers"].append({"seconds": a["seconds"], "first": a["first"], "calls": [brief(c) for c in calls],
                                   "asked": a["asked"], "text": text_of(a), "usage": a["usage"], "error": a["error"]})
            if a["error"]:
                out["error"] = a["error"]
                return out
            adds += a["adds"]
            ran += calls
            turns.append({"calls": calls, "after": None})
            said += [f"User: {q}", f"Assistant: {text_of(a)}"]
            messages += m.history(a)
            if after and behind(turns) and is_job(ran, note_of(adds)):
                out["answers"][-1]["after"] = asked = ask_note()
                adds += asked["adds"]
                turns[-1]["after"] = asked["adds"]
        out["alone"] = out["asked"] = note_of(adds)
        if turns[-1]["after"] is None:                   # (chats.js compactChat: not twice after the same answer)
            out["ask"] = ask_note()
            out["asked"] = note_of(adds + out["ask"]["adds"])
        out["summary"] = summed_up(m, said)
        out["without"], out["with"] = recall(m, job, out["summary"], out["asked"])
    except (urllib.error.URLError, OSError) as e:
        out["error"] = f"{e}"
    finally:
        try:
            m.post("/api/files/forget", {"chat": chat, "path": ""}).close()
        except (urllib.error.URLError, OSError) as e:
            print(f"the folder of {chat} stays: {e}", flush=True)
    return out


def judge(results) -> list[str]:
    rows, total = [], {}
    for r in results:
        facts = JOBS[r["job"]]["facts"]
        if r["error"] or "with" not in r:
            rows.append(f"{r['job']}: not finished: {r['error']}")
            continue
        got = {"alone": in_note(facts, r["alone"]), "asked": in_note(facts, r["asked"]),
               **{k: in_text(facts, r[k]) for k in ("without", "with", "later_without", "later_with") if k in r}}
        calls = [c for a in r["answers"] for c in a["calls"]]
        names, commands = [c["name"] for c in calls], [c for c in calls if c["name"] == "run_command"]
        rows.append(f"{r['job']}: {len(calls)} calls, {names.count(worknote.TOOL)} to the note, {len(commands)} commands "
                    f"({sum(not c['ok'] for c in commands)} failed) in {sum(a['seconds'] for a in r['answers']):.0f} s" +
                    (f"; the last ask took {r['ask']['seconds']} s, {r['ask']['cached_tokens']} of its "
                     f"{r['ask']['prompt_tokens']} tokens already read" if r.get("ask") else ""))
        asked = [x for a in r["answers"] for x in a.get("asked") or []]     # (none in a run saved before 2.2.3)
        took, after = [x["seconds"] for x in asked if x["seconds"] is not None], [a["after"] for a in r["answers"] if a.get("after")]
        rows.append(f"    asked while it worked  {len(asked)}, written {len(took)}: {', '.join(map(str, took)) or '-'} s; after an "
                    f"answer {len(after)}, written {sum(x['called'] for x in after)}: "
                    f"{', '.join(str(x['seconds']) for x in after) or '-'} s; the first word after "
                    f"{', '.join(str(a.get('first')) for a in r['answers'])} s")
        if "before_aside" in r:
            was, now = r["before_aside"], r["alone"]
            more = sum(len(now[p]) - len(was[p]) for p in ("avoid", "done", "check", "failed"))
            kept = [p for p in ("goal", "next") if was[p] != now[p]]
            rows.append(f"    after the aside        {more} lines more, " + (f"changed: {', '.join(kept)}" if kept else "goal and next as they were"))
        for key, title in (("alone", "note, as it worked"), ("asked", "note, once asked"), ("without", "memory, summary alone"),
                           ("with", "memory, with the note"), ("later_without", "later, summary alone"),
                           ("later_with", "later, with the note")):
            if key not in got:
                continue
            n, of = sum(got[key].values()), len(facts)
            missing = ", ".join(k for k, v in got[key].items() if not v)
            rows.append(f"    {title:<22} {n}/{of}" + (f"   missing: {missing}" if missing else ""))
            a, b = total.get(title, (0, 0))
            total[title] = (a + n, b + of)
    return rows + ["all:"] + [f"    {k:<22} {a}/{b}" for k, (a, b) in total.items()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--jobs", default=",".join(JOBS), help="which jobs, by name (default: all)")
    ap.add_argument("--runs", type=int, default=2, help="times each job runs (default 2)")
    ap.add_argument("--effort", default=None, help="the thinking level (default: the server's own)")
    ap.add_argument("--no-after", action="store_true", help="don't ask for the note after each answer, as the page does")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds without a byte before a request fails")
    ap.add_argument("--out", type=Path, help="everything said, as JSON")
    ap.add_argument("--later", type=Path, help="go on from the jobs a run saved: other questions, three summaries more")
    ap.add_argument("--rejudge", type=Path, help="count again what a run saved, without a model")
    a = ap.parse_args(argv)
    if a.rejudge:
        print("\n".join(judge(json.loads(a.rejudge.read_text(encoding="utf-8"))["results"])))
        return 0
    m, results = Mantissa(a.url, a.effort, a.timeout), []
    print(f"{m.health.get('model')}, context {m.health.get('max_context')}", flush=True)
    names = [x.strip() for x in a.jobs.split(",") if x.strip()]
    if a.later:
        old = [r for r in json.loads(a.later.read_text(encoding="utf-8"))["results"] if r["job"] in names and "with" in r]
        todo = [(r["job"], lambda r=r: go_on(m, r)) for r in old]
    else:
        todo = [(name, lambda name=name: run_job(m, name, JOBS[name], not a.no_after)) for _ in range(a.runs) for name in names]
    for k, (name, run) in enumerate(todo, 1):
        t0 = time.time()
        results.append(run())
        print(f"[{k}/{len(todo)}] {name}: {time.time() - t0:.0f} s", flush=True)
        if a.out:                                        # (after each job: a run cut short keeps what it has)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps({"model": m.health.get("model"), "max_context": m.health.get("max_context"),
                                         "effort": a.effort, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(judge(results)))
    return 1 if any(r["error"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
