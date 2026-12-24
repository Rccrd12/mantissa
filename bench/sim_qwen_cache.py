"""Replays the experts an answer picked (MANTISSA_PICKS_TRACE of the Qwen engine) under other rules for the expert cache.
    python sim_qwen_cache.py NAME=TRACE [NAME=TRACE ...] [--tokens 200] [--jobs 8]
One trace a drafter (df=..., mtp=..., off=...), any number of answers in each.  A table a trace: the picks found in VRAM
(%), the distinct experts the CPU computed a token, the experts copied a round, those copied before the answer.
Temporary."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

NE = 256


def load(path, K=8):
    """[(tokens, reused, resident, usage, prompt ids [layer][token][K], rounds [(ids [layer][T][K], kept)])]"""
    raw = np.memmap(path, np.uint8, "r")
    off, out, chunk, win, prompt = 0, [], {}, {}, []
    cur = None
    while off + 16 <= len(raw):
        tag, a, b, nb = np.frombuffer(raw[off:off + 16].tobytes(), np.int32)
        off += 16
        if off + nb > len(raw):
            break
        d = raw[off:off + nb]
        off += nb
        if tag == 1 or tag == 4:
            x = chunk if tag == 1 else win
            if a == 0 and x:   # (the chunk before this one is whole; a window with no end was the prompt's)
                prompt.append(stack(x))
                x.clear()
            x[int(a)] = np.array(d).reshape(int(b), K)
        elif tag == 5:
            if cur is not None and win:
                cur[5].append((stack(win), int(a)))
            win.clear()
        elif tag == 6:
            for x in (chunk, win):
                if x:
                    prompt.append(stack(x))
                    x.clear()
            cur = [int(a), int(b), None, None, np.concatenate(prompt, 1) if prompt else None, []]
            prompt = []
            out.append(cur)
        elif tag == 2:
            cur[2] = np.array(d).reshape(-1, NE).astype(bool)
        elif tag == 3:
            cur[3] = np.frombuffer(d.tobytes(), np.float32).reshape(-1, NE).copy()
    return [c for c in out if len(c[5]) > 8]


def stack(x):
    return np.stack([x[l] for l in sorted(x)])


def count(ids):
    NL = ids.shape[0]
    f = (ids.reshape(NL, -1).astype(np.int64) + np.arange(NL)[:, None] * NE).ravel()
    return np.bincount(f, minlength=NL * NE).reshape(NL, NE).astype(np.float32)


def swaps(R, S, minu, gain, cap, across):
    """the pairs (out, in) the rule would swap, best gains first"""
    NL = R.shape[0]
    c = np.where(R, -np.inf, S)
    v = np.where(R, S, np.inf)
    if across:
        c, v = c.reshape(1, -1), v.reshape(1, -1)
    ci, vi = np.argsort(-c, 1, kind="stable"), np.argsort(v, 1, kind="stable")
    cs, vs = np.take_along_axis(c, ci, 1), np.take_along_axis(v, vi, 1)
    with np.errstate(invalid="ignore"):
        g = cs - vs
    ok = (cs >= minu) & (g >= gain) & np.isfinite(g)
    r, k = np.nonzero(ok)
    if len(r) == 0:
        return r, r
    if len(r) > cap:
        o = np.argsort(-g[r, k], kind="stable")[:cap]
        r, k = r[o], k[o]
    w = c.shape[1]
    return r * w + vi[r, k], r * w + ci[r, k]


def one(job):
    trace, i, tokens, rule = job
    if trace not in CACHE:
        CACHE[trace] = load(trace)
    n, reused, R, U, prompt, rounds = CACHE[trace][i]
    if rule.get("chat"):   # what the last answer left counts only in the same conversation
        rule = dict(rule, old=1.0 if reused > 40 and i > 0 and reused >= CACHE[trace][i - 1][0] - 16 else rule["chat"] - 1)
    R, U = R.copy(), U.copy()
    NL = R.shape[0]
    dec = rule.get("dec", 0.7 ** 0.25)
    minu, gain, cap, across = rule.get("minu", 2.0), rule.get("gain", 1.5), rule.get("cap", 24), rule.get("across", False)
    pre = 0
    if rule.get("seed") and prompt is not None:
        # the prompt's picks, the last tokens weighing most: `span` tokens of memory; then what the last answer left, x `old`
        T = prompt.shape[1]
        d = 1 - 1 / rule.get("span", 256)
        P = np.zeros((NL, NE), np.float64)
        w = d ** np.arange(T - 1, -1, -1.0)
        for l in range(NL):
            np.add.at(P[l], prompt[l].ravel(), np.repeat(w, prompt.shape[2]))
        P *= rule["seed"] / w.sum()   # (counts in `seed` tokens like the prompt's)
        U = (U * rule.get("old", 1.0) + P).astype(np.float32)
        S = U
        if "lent" in rule:   # only the slots the prompt borrowed (any of them) take other experts, at no cost
            on = np.flatnonzero(R.ravel())
            keep = np.random.default_rng(i).permutation(on)[rule["lent"]:]
            S = U.copy()
            S.ravel()[keep] = np.inf
        a, b = swaps(R, S, rule.get("sminu", 0.0), rule.get("sgain", 0.5), rule.get("max", 10 ** 9), across)
        R.ravel()[a] = False
        R.ravel()[b] = True
        pre = len(a)
    hit = got = cpu = copies = tok = nr = 0
    if rule.get("best"):   # what no rule can beat: each round keeps the experts needed soonest, any number of copies
        use = np.stack([count(ids) > 0 for ids, _ in rounds])
        NR = len(rounds)
        nxt = np.full((NR + 1, NL, NE), NR + 1, np.int32)
        for r in range(NR - 1, -1, -1):
            nxt[r] = np.where(use[r], r, nxt[r + 1])
        size = R.sum(1)
    fast = np.zeros_like(U)
    for r, (ids, kept) in enumerate(rounds):
        T = ids.shape[1]
        if tok >= tokens:
            break
        c = count(ids)
        used = c > 0
        hit += float(c[R].sum())
        got += float(c.sum())
        cpu += int((used & ~R).sum())
        tok += kept + 1
        nr += 1
        if rule.get("best"):
            pool = R | used
            key = np.where(pool, nxt[r + 1], NR + 2)
            order = np.argsort(key, 1, kind="stable")
            new = np.zeros_like(R)
            for l in range(NL):
                new[l, order[l, :size[l]]] = True
            new &= pool
            copies += int((new & ~R).sum())
            R = new
            continue
        if rule.get("kept"):
            c = count(ids[:, :kept + 1])
        if rule.get("once"):
            c = np.minimum(c, 1.0)
        U += c
        a, b = swaps(R, U + rule["fast"] * fast if rule.get("fast") else U, minu, gain, rule["cap0"] if nr <= rule.get("r0", 0) else cap, across)
        R.ravel()[a] = False
        R.ravel()[b] = True
        copies += len(a)
        U *= rule["tok"] ** (kept + 1) if rule.get("tok") else rule["row"] ** T if rule.get("row") else dec
        if rule.get("fast"):
            fast = fast * 0.7 + c
    return got, hit, cpu, copies, tok, nr, pre


CACHE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--engine", action="store_true", help="the rules as the engine can run them")
    a = ap.parse_args()
    rules = [("today", {})]
    rules += [(f"decay a round {d}", {"dec": d}) for d in (0.8, 0.87, 0.94, 0.96, 0.975, 0.985)]
    rules += [(f"decay a kept token {d}", {"tok": d}) for d in (0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995)]
    rules += [(f"copies a round {c}", {"cap": c}) for c in (8, 16, 48, 96, 1000)]
    rules += [(f"gain {g}, count {m}", {"gain": g, "minu": m}) for g, m in ((0.5, 2.0), (0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (1.0, 2.0), (2.5, 2.0), (4.0, 2.0))]
    rules += [("kept rows only", {"kept": 1}), ("once a round", {"once": 1}), ("across layers", {"across": True})]
    seeds = [dict(seed=s, span=p, old=o, sgain=g) for s in (4, 12, 30) for p in (64, 512) for o in (0.0, 1.0) for g in (0.5, 1.5)]
    rules += [("prompt: " + " ".join(f"{k} {v}" for k, v in s.items()), s) for s in seeds]
    for t in (0.97, 0.98, 0.99):
        rules.append((f"prompt 12/512/1/0.5, a kept token {t}", dict(seed=12, span=512, old=1.0, sgain=0.5, tok=t)))
        rules.append((f"prompt 30/512/1/0.5, a kept token {t}", dict(seed=30, span=512, old=1.0, sgain=0.5, tok=t)))
        rules.append((f"prompt 30/512/1/0.5, a kept token {t}, 48 copies", dict(seed=30, span=512, old=1.0, sgain=0.5, tok=t, cap=48)))
        rules.append((f"prompt 30/512/1/0.5, a kept token {t}, across layers", dict(seed=30, span=512, old=1.0, sgain=0.5, tok=t, across=True)))
    rules.append(("prompt 30/512/1/0.5, at most 300", dict(seed=30, span=512, old=1.0, sgain=0.5, max=300)))
    rules.append(("prompt 30/512/1/0.5, at most 800", dict(seed=30, span=512, old=1.0, sgain=0.5, max=800)))
    for t, g, c in ((0.98, 0.5, 24), (0.98, 0.5, 48), (0.98, 1.0, 24), (0.99, 1.0, 24)):
        rules.append((f"prompt 30/512/1/0.5, a kept token {t}, gain {g} count 1, {c}", dict(seed=30, span=512, old=1.0, sgain=0.5, tok=t, gain=g, minu=1.0, cap=c)))
    if a.engine:
        base = dict(seed=30, span=512, old=1.0, sgain=0.5, tok=0.97)
        rules = [("today", {}), ("a kept token .97", {"tok": 0.97})]
        for lent in (0, 400, 1200):
            for cap in (24, 48, 96):
                rules.append((f"seed, {lent} lent, {cap} copies", dict(base, lent=lent, cap=cap)))
            rules.append((f"seed, {lent} lent, 96 copies 10 rounds, then 24", dict(base, lent=lent, cap=24, cap0=96, r0=10)))
            rules.append((f"seed, {lent} lent, 96 copies 10 rounds, then 48", dict(base, lent=lent, cap=48, cap0=96, r0=10)))
        b = dict(base, lent=400, cap=48, cap0=96, r0=10)
        for n, x in (("across layers", dict(across=True)), ("count 1 gain .5", dict(minu=1.0, gain=0.5)), ("count 1 gain 1", dict(minu=1.0, gain=1.0)),
                     ("count 1.5 gain 1", dict(minu=1.5, gain=1.0)), ("seed 12", dict(seed=12)), ("seed 60", dict(seed=60)), ("old 0", dict(old=0.0)),
                     ("old .3", dict(old=0.3)), ("old 0 in a new chat", dict(chat=1.0)), ("old .3 in a new chat", dict(chat=1.3)), ("span 128", dict(span=128)),
                     ("span 2048", dict(span=2048)), ("a kept token .96", dict(tok=0.96)), ("a kept token .98", dict(tok=0.98)),
                     ("across, count 1 gain 1, old 0 in a new chat", dict(across=True, minu=1.0, gain=1.0, chat=1.0))):
            rules.append((f"400 lent, 96 x 10, 48; {n}", dict(b, **x)))
    rules.append(("the best possible, by layer", {"best": 1}))
    with ProcessPoolExecutor(a.jobs) as ex:
        for t in a.traces:
            name, path = t.split("=", 1)
            tr = load(path)
            print(f"\n{name}: {len(tr)} answers, prompts of {', '.join(str(x[0] - x[1]) for x in tr)} tokens read; "
                  f"{int(tr[0][2].sum())} slots; first {a.tokens} tokens")
            jobs = [(path, i, a.tokens, r) for _, r in rules for i in range(len(tr))]
            res = list(ex.map(one, jobs, chunksize=len(tr)))
            print(f"{'':62s} in VRAM %  CPU a token  copies a round  before | in VRAM % by answer")
            for j, (label, _) in enumerate(rules):
                x = np.array(res[j * len(tr):(j + 1) * len(tr)], float)
                s = x.sum(0)
                print(f"{label:62s} {100 * s[1] / s[0]:8.1f} {s[2] / s[4]:12.1f} {s[3] / s[5]:15.1f} {x[:, 6].mean():7.0f} | "
                      + " ".join(f"{100 * h / g:.0f}" for g, h in x[:, :2]))


if __name__ == "__main__":
    main()
