"""Two builds of mantissa-nemochonk on one long chat: how much of each prompt they read again, and what they answer.

    python .github/resume_ab.py CONFIG BASE_EXE NEW_EXE OUT_DIR

The chat has a long system prompt, two long texts and long answers; then the same chat comes back with a line more in the
middle of an old answer, with an older question changed, after a new chat with the same system prompt, and as it was.
Twice: "exact" without the CPU lane and the drafter, where an engine repeats its tokens, each prompt also read by a fresh
engine from its first token (both builds have to answer as it does, or as each other), and "as set up", for the times.
Then --check-ckpt: the logits after going back to a checkpoint against a fresh read's.  Writes OUT_DIR/resume.md.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import card_arms as CA  # noqa: E402
import mantissa  # noqa: E402
import strata_tokenizer as ST  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import chat_template_path  # noqa: E402

cf, base, new, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
cfg = json.loads(cf.read_text(encoding="utf-8-sig"))
tdir = Path(cfg.get("tokenizer") or Path(cfg["args"][cfg["args"].index("--pack") + 1]) / "tokenizer")
tok, tpl = ST.Tokenizer.from_dir(tdir), ChatTemplate(chat_template_path(tdir))
enc = lambda s: tok.encode(s, parse_special=True)   # noqa: E731
doc = tok.encode("\n\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs").glob("*.md"))))
part = lambda a, n: tok.decode(doc[a:a + n])   # noqa: E731
SYSTEM = "You are a careful assistant.\n\n" + part(0, 3000)
MARK = "\ue000ANSWER\ue000"


def first(q: str) -> list:
    return enc(tpl.render([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], enable_thinking=False))


def after(q: str) -> list:
    """What the template writes between an answer and the next one."""
    text = tpl.render([{"role": "user", "content": "x"}, {"role": "assistant", "content": MARK}, {"role": "user", "content": q}],
                      enable_thinking=False)
    return enc(text.split(MARK, 1)[1])


class Engine(CA.Engine):
    def ask(self, ids: list, n: int) -> dict:
        self.p.stdin.write(self.M.bench_gen_line(n, ids, self.multi))
        self.p.stdin.flush()
        toks, start = [], None
        for line in self.lines(CA.REPLY_S):
            f = line.split()
            if f[:1] == ["PP"]:
                start = int(f[5])
            elif f[:1] == ["T"]:
                toks.append(int(f[1]))
            elif f[:1] == ["ERR"]:
                raise RuntimeError(line.strip())
            elif f[:1] == ["DONE"]:
                return {"toks": toks, "n": len(ids), "from": start, "ms": float(f[3]), "tok_s": CA.tok_s(int(f[1]), f[4])}


def chat(cfg: dict, exe: str, log: Path) -> list:
    """The whole chat on one engine: (what the prompt is, its ids, the answer)."""
    e, got = Engine({**cfg, "exe": exe}, log), []

    def ask(what: str, ids: list, n: int) -> list:
        r = e.ask(ids, n)
        got.append((what, ids, r))
        print(f"  {log.stem}: {what}: {r['n']} tokens, from {r['from']}, {r['ms'] / 1e3:.2f} s, {len(r['toks'])} written", flush=True)
        eos = set(map(int, str(cfg["args"][cfg["args"].index("--eos") + 1]).split(","))) if "--eos" in cfg["args"] else {2}
        return [t for t in r["toks"] if t not in eos]
    try:
        p1 = first(part(3000, 7000) + "\n\nExplain this text point by point, in detail.")
        a1 = ask("a long text", p1, 900)
        p2 = p1 + a1 + after("Go on, with every setting you left out.")
        a2 = ask("the next message", p2, 900)
        p3 = p2 + a2 + after(part(10000, 4000) + "\n\nNow compare this one with the first, in detail.")
        a3 = ask("a second long text", p3, 1200)
        p4 = p3 + a3 + after("Write a long guide for a beginner from both.")
        a4 = ask("the next message", p4, 1200)
        p5 = p4 + a4 + after("What did I ask first?")
        a5 = ask("the next message", p5, 200)
        p6 = p5 + a5 + after("And what second?")
        note = enc("\n\nReminder: the plan is still open.\n\n")
        cut = len(p2) + len(a2) // 2
        ask("a line more in the 2nd answer", p6[:cut] + note + p6[cut:], 128)
        ask("the 2nd question changed", p1 + a1 + after("Sum it up in five lines."), 128)
        ask("a new chat, the same system prompt", first("Say what you are for in one line."), 64)
        ask("the first chat again", p6, 128)
    finally:
        e.close()
    return got


def without(args: list, *flags: str) -> list:
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in flags:
            skip = True
        else:
            out.append(a)
    return out


exact = {**cfg, "args": without(cfg["args"], "--mtp", "--cpu-threads") + ["--cpu-threads", "0"],
         "env": {**(cfg.get("env") or {}), "NEMO_CPU_THREADS": "0"}}
md, bad = [], False
for name, c in (("exact", exact), ("as set up", cfg)):
    A, B = (chat(c, exe, out / f"{name.replace(' ', '-')}-{w}.log") for w, exe in (("base", base), ("new", new)))
    md += ["", f"### {name}", "", "| prompt | tokens | base: read again | new: read again | the two answers: same tokens |" +
           (" base, new against a fresh read |" if name == "exact" else " speed, tok/s |"), "|---|---:|---:|---:|---:|---:|"]
    for i, ((what, ids, a), (_, ids2, b)) in enumerate(zip(A, B)):
        same = CA.same_until(a["toks"], b["toks"])
        if name == "exact":
            e = Engine({**c, "exe": base}, out / f"fresh-{i}.log")
            f, f2 = (e.ask(ids, len(a["toks"])), None)
            e.close()
            if ids2 != ids:
                e = Engine({**c, "exe": base}, out / f"fresh2-{i}.log")
                f2 = e.ask(ids2, len(b["toks"]))
                e.close()
            last = f"{CA.same_until(a['toks'], f['toks'])}, {CA.same_until(b['toks'], (f2 or f)['toks'])} of {len(f['toks'])}"
        else:
            last = f"{a['tok_s']:.0f}, {b['tok_s']:.0f}"
        md.append(f"| {what}{'' if ids == ids2 else ' (not the same prompt)'} | {a['n']} | {a['n'] - a['from']}, {a['ms'] / 1e3:.2f} s | "
                  f"{b['n'] - b['from']}, {b['ms'] / 1e3:.2f} s | {same} of {len(a['toks'])} | {last} |")
        (out / "resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
md += ["", "### --check-ckpt", "", "```"]
model, ids = cfg["args"][cfg["args"].index("--model") + 1], A[3][1]
(out / "ids.txt").write_text(",".join(map(str, ids)))
for w, exe in (("base", base), ("new", new)):
    for back in (300, 6000):
        r = subprocess.run([exe, "--model", model, "--tokens", f"@{out / 'ids.txt'}", "--max-context", "32768", "--check-ckpt", str(back)],
                           capture_output=True, text=True, env={**__import__("os").environ, **(cfg.get("env") or {})})
        md.append(f"{w}, {back} back: " + (r.stdout.strip() or f"exit {r.returncode}: {r.stderr.strip()[-300:]}"))
        bad = bad or r.returncode != 0
md.append("```")
(out / "resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
sys.exit(bad)
