"""Replays the rounds of two drafters (MANTISSA_WINDOW_TRACE lines of the MTP's answers and DFlash 2's on the same prompts)
through rules that pick one a round, and prints what each rule would write a second.  Temporary: for the branch's own tests.

    python sim_drafter.py FOLDER [--dump]

FOLDER: one file an answer, its name holding the arm (mtp, dflash2, auto), the prompt and the round (ARM_PROMPT_ROUND.*, any
of - _ . between them); every line "WT p=.. n=.. T=.. a=.. ms=.. sfx=..[ cold] |..." of it is a round.
"""
import bisect
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict

WT = re.compile(r"WT p=(\d+) n=(\d+) T=(\d+) a=(\d+) ms=([\d.]+) sfx=(\d)( cold)? \|(.*)")
MTP, DF = 0, 1


class Round:
    __slots__ = ("p", "T", "a", "ms", "sfx", "cold", "d", "e", "full")

    def __init__(self, m):
        self.p, n, self.T, self.a = (int(m.group(i)) for i in range(1, 5))
        self.ms, self.sfx, self.cold = float(m.group(5)), m.group(6) == "1", bool(m.group(7))
        rest = m.group(8)
        self.d = MTP if "MTP" in rest else DF
        q = [float(x) for x in re.findall(r"/q([\d.]+)", rest)]
        if self.d == MTP:   # the guesses' chances, one after the other
            e, c = 1.0, 1.0
            for x in q[:self.T - 1]:
                c *= x
                e += c
        else:               # the chain by size: q of size 1 is 1
            e = 1.0 + sum(q[1:self.T])
        self.e = e if q else self.a + 1.0
        self.full = self.a == self.T - 1


def load(folder):
    out = {}
    for name in sorted(os.listdir(folder)):
        low = name.lower()
        arm = "auto" if "auto" in low else "dflash2" if "dflash" in low else "mtp" if "mtp" in low else None
        num = re.findall(r"\d+", low.rsplit(".", 1)[0].replace("dflash2", ""))
        if arm is None or not num:
            continue
        prompt = re.sub(r"dflash2|auto|mtp|round|giro|\d+|[-_.]|txt|log|\br\b", " ", low.rsplit(".", 1)[0]).split()
        with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
            rs = [Round(m) for m in map(WT.search, f) if m]
        if rs:
            out[(arm, "-".join(prompt) or "?", int(num[-1]))] = rs
    return out


# ---- the rule of today (src/spec/draft_switch.cpp)
class Today:
    A, TB, BT, BK, TM, FAR = 0.08, 0.05, 4.5, 3.5, 0.15, 0.30
    EV, PR, PRD, FS, FG, BM, FSL, SG = 48, 3, 5, 4, 32, 8, 6, 12
    AL, PT, AN, AG = 0.08, 2.5, 0.15, 0.03

    def __init__(self, start=MTP):
        self.best = start
        self.tok, self.ms = [0.0, 0.0], [0.0, 0.0]
        self.pt = self.pm = self.vt = self.vm = 0.0
        self.ps = self.vs = self.left = self.out = self.full_streak = self.round = self.switches = 0
        self.pooled = self.full_long = self.pfull = self.pshort = False
        self.seen, self.last = [0, 0], [0, 0]
        self.probing, self.ex, self.sx = MTP, 1, 1
        self.hold = self.nt = self.nm = self.lt = self.lm = self.dl = 0.0
        self.pend = []

    def rate(self, d):
        return self.tok[d] / self.ms[d] if self.ms[d] > 0 else 0.0

    def next(self):
        self.round += 1
        d = self.best
        if self.left > 0:
            self.left -= 1
            d = self.probing
        elif self.out == 0:
            o = 1 - self.best
            since = self.round - self.last[o]
            timer = since >= self.EV * self.ex
            full = self.best == MTP and self.full_streak >= (self.FSL if self.full_long else self.FS) and since >= self.FG
            now = self.nt / self.nm if self.nm > 0 else 0.0
            if self.sx > 1 and (now < self.hold * (1 - self.TM) or self.dl < self.PT):
                self.sx = 1
            short = self.best == DF and self.seen[DF] >= self.PR and self.dl < self.BK and since >= self.SG * self.sx
            first = self.seen[o] == 0 and self.seen[self.best] >= (self.EV if self.best == DF else self.PR)
            if first or (self.seen[o] > 0 and (timer or full or short)):
                d = self.probing = o
                self.left = (self.PRD if o == DF else self.PR) - 1
                self.pt = self.pm = 0.0
                self.ps = 0
                self.pfull = full and not timer and self.seen[o] > 0
                self.pshort = short and not timer and self.seen[o] > 0
                self.full_streak = 0
        if d != self.best:
            self.out += 1
        self.pend.append(d != self.best)
        self.last[d] = self.round
        return d

    def observe(self, d, r, ms):
        probe = self.pend.pop(0) if self.pend else d != self.best
        tokens = r.a + 1
        if probe and self.out > 0:
            self.out -= 1
        if ms > 0:
            self.seen[d] += 1
            if d == MTP:
                self.full_streak = self.full_streak + 1 if r.full else 0
            else:
                self.dl = tokens if self.seen[d] == 1 else self.dl + self.AL * (tokens - self.dl)
                w = 1.0 if self.nm == 0 else self.AN
                self.nt += w * (tokens - self.nt)
                self.nm += w * (ms - self.nm)
                w = 1.0 if self.lm == 0 else self.AG
                self.lt += w * (tokens - self.lt)
                self.lm += w * (ms - self.lm)
            if not probe:
                w = 1.0 if self.seen[d] == 1 else self.A
                self.tok[d] += w * (tokens - self.tok[d])
                self.ms[d] += w * (ms - self.ms[d])
            else:
                self.pt += tokens
                self.pm += ms
                self.ps += 1
        if probe and self.left == 0 and self.out == 0 and self.ps > 0:
            self.pooled = self.vs > 0
            self.tok[d] = (self.pt + self.vt) / (self.ps + self.vs)
            self.ms[d] = (self.pm + self.vm) / (self.ps + self.vs)
            self.vt, self.vm, self.vs, self.ps = self.pt, self.pm, self.ps, 0
            self.settle()

    def settle(self):
        o = 1 - self.best
        if not self.seen[o] or not self.seen[self.best]:
            return
        mine, theirs = self.rate(self.best), self.rate(o)
        far_in = self.pooled and theirs > mine * (1 + self.FAR)
        far = self.best == DF and self.seen[DF] >= 2 * self.PRD and self.lt < self.BT
        df = self.lt / self.lm if far and self.lm > 0 else mine
        if self.best == MTP:
            go = theirs > mine * (1 + self.TB) and (self.tok[DF] >= self.BT or far_in)
        else:
            go = self.dl < self.PT or (self.dl < self.BK and not (far and df * (1 + self.TB) >= theirs)) or theirs > df * (1 + self.TM)
        if go:
            self.best = o
            self.switches += 1
            self.vt = self.vm = 0.0
            self.vs = 0
            self.ex = self.sx = 1
            self.full_long = False
        elif self.pshort:
            self.sx = min(self.sx * 2, self.BM)
            self.hold = mine
        elif self.pfull:
            self.full_long = True
        else:
            self.ex = min(self.ex * 2, self.BM)


class Fixed:
    switches = 0

    def __init__(self, d):
        self.d = d

    def next(self):
        return self.d

    def observe(self, d, r, ms):
        pass


class Rates:
    """Each drafter's tokens a millisecond over its last rounds (counts fading by `keep` a round of its own), the tokens
    counted as `mix` of what the guesses' chances promised and the rest of what held; the other drafter tried for `probe`
    rounds after `first` rounds and then every `every`, twice as far apart (up to `most`) after a try that changed nothing."""

    def __init__(self, start=DF, first=8, probe=6, every=48, most=4, keep=0.97, mix=0.5, lead=0.03, prior=0.0, prior_n=0.0,
                 clip=2.0):
        self.__dict__.update(locals())
        self.best, self.switches, self.x = start, 0, 1
        self.t, self.m, self.n = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
        self.since, self.left, self.wait, self.tried = 0, 0, 0, False

    def log_ratio(self):   # ln(DFlash 2's rate / the MTP's), with the prior
        if self.m[0] <= 0 or self.m[1] <= 0:
            return self.prior
        v = math.log((self.t[1] / self.m[1]) / (self.t[0] / self.m[0]))
        n = 1.0 / (1.0 / self.n[0] + 1.0 / self.n[1])
        return (v * n + self.prior * self.prior_n) / (n + self.prior_n)

    def next(self):
        if self.left > 0:
            self.left -= 1
            return 1 - self.best
        if self.wait > 0:   # the try's last rounds not measured yet
            return self.best
        self.since += 1
        if self.since > (self.every * self.x if self.tried else self.first):
            self.left, self.wait, self.since, self.tried = self.probe - 1, self.probe, 0, True
            return 1 - self.best
        return self.best

    def observe(self, d, r, ms):
        if ms > 0:
            if self.m[d] > 0:
                ms = min(ms, self.clip * self.m[d] / self.n[d])
            self.t[d] = self.t[d] * self.keep + self.mix * r.e + (1 - self.mix) * (r.a + 1)
            self.m[d] = self.m[d] * self.keep + ms
            self.n[d] = self.n[d] * self.keep + 1
        if self.wait > 0 and d != self.best:
            self.wait -= 1
            if self.wait == 0:
                v = self.log_ratio() * (1 if self.best == MTP else -1)   # the other's lead
                if v > self.lead:
                    self.best, self.x = 1 - self.best, 1
                    self.switches += 1
                else:
                    self.x = min(self.x * 2, self.most)


def replay(rule, tr, shift, extra, end):
    off = [[r.p for r in t] for t in tr]
    pos, tok, ms_all = max(off[0][0], off[1][0]), 0, 0.0
    cur = rule.next()
    n = [0, 0]
    late = None
    while pos < end:
        d = cur
        i = min(max(bisect.bisect_left(off[d], pos) + shift[d], 0), len(tr[d]) - 1)
        r = tr[d][i]
        cur = rule.next()
        if late:
            rule.observe(*late)
        ms = r.ms + extra[d]
        late = (d, r, 0.0 if r.sfx or r.cold or r.T < 2 else ms)
        pos += r.a + 1
        tok += r.a + 1
        ms_all += ms
        n[d] += 1
    return tok, ms_all, n


def main():
    data = load(sys.argv[1])
    prompts = sorted({k[1] for k in data})
    rounds = sorted({k[2] for k in data})
    print("answers:", len(data), "prompts:", ", ".join(prompts), "rounds:", rounds)
    print("\nanswer: rounds, tokens a round (promised), ms a round (median), tok/s")
    for k in sorted(data):
        for d in (MTP, DF):
            rs = [r for r in data[k] if r.d == d and not r.cold and not r.sfx]
            if len(rs) > 5:
                t, m = sum(r.a + 1 for r in rs), sum(r.ms for r in rs)
                print(f"  {k[0]:8}{k[1]:14}{k[2]} {'DF ' if d else 'MTP'} {len(rs):4} {t / len(rs):5.2f} ({sum(r.e for r in rs) / len(rs):5.2f})"
                      f" {m / len(rs):6.1f} ({st.median(r.ms for r in rs):5.1f}) {1000 * t / m:6.1f}")
    # what having both loaded adds to a round: the auto arm's rounds against the arm's alone, by window size
    extra = [0.0, 0.0]
    for d, arm in ((MTP, "mtp"), (DF, "dflash2")):
        by = defaultdict(lambda: ([], []))
        for k, rs in data.items():
            if k[0] in (arm, "auto"):
                for r in rs:
                    if r.d == d and not r.cold and not r.sfx:
                        by[(k[1], r.T)][k[0] == "auto"].append(r.ms)
        w = [(min(len(a), len(b)), st.median(b) - st.median(a)) for a, b in by.values() if len(a) > 7 and len(b) > 7]
        extra[d] = sum(n * x for n, x in w) / sum(n for n, _ in w) if w else 0.0
    print(f"\nboth loaded: +{extra[0]:.2f} ms an MTP round, +{extra[1]:.2f} ms a DFlash 2 round")
    rules = {
        "mtp alone": lambda: Fixed(MTP), "dflash2 alone": lambda: Fixed(DF), "today": lambda: Today(),
        "today, from df": lambda: Today(DF),
    }
    for mix in (0.0, 0.5, 1.0):
        for first, probe in ((8, 6), (16, 8), (12, 12)):
            for keep in (0.97, 0.985):
                for lead in (0.0, 0.05):
                    rules[f"rates mix{mix} {first}/{probe} keep{keep} lead{lead}"] = \
                        lambda a=(first, probe, keep, mix, lead): Rates(first=a[0], probe=a[1], keep=a[2], mix=a[3], lead=a[4])
    for pn in (4, 10):
        for pr in (0.0, 0.05, 0.1):
            rules[f"rates mix1 8/8 prior{pr}x{pn}"] = lambda a=(pr, pn): Rates(first=8, probe=8, mix=1.0, prior=a[0], prior_n=a[1])
    for first, every, most in ((4, 24, 8), (8, 24, 4), (8, 32, 8), (8, 96, 2)):
        rules[f"rates mix1 {first}/6 every{every} x{most}"] = lambda a=(first, every, most): Rates(first=a[0], probe=6, every=a[1], most=a[2], mix=1.0)
    shifts = [(0, 0), (1, 0), (0, 1), (2, 1), (1, 2), (3, 3)]
    for limit in (200, 700):
        print(f"\ntok/s over the first {limit} tokens; last: the mean over prompts of the time against the better drafter alone")
        head = " " * 40 + "".join(f"{p[:9]:>10}" for p in prompts) + "      loss  switches"
        print(head)
        base = {}
        for name, make in rules.items():
            row, loss, sw = [], [], []
            for p in prompts:
                tok = ms = 0.0
                for rd in rounds:
                    if ("mtp", p, rd) not in data or ("dflash2", p, rd) not in data:
                        continue
                    tr = [data[("mtp", p, rd)], data[("dflash2", p, rd)]]
                    end = min(tr[0][-1].p, tr[1][-1].p, max(tr[0][0].p, tr[1][0].p) + limit)
                    for s in shifts:
                        rule = make()
                        t, m, _ = replay(rule, tr, s, [0.0, 0.0] if isinstance(rule, Fixed) else extra, end)
                        tok += t
                        ms += m
                        sw.append(rule.switches)
                v = 1000 * tok / ms if ms else 0.0
                row.append(v)
                if isinstance(make(), Fixed):
                    base[p] = max(base.get(p, 0.0), v)
            loss = [1 - v / base[p] for v, p in zip(row, prompts) if base.get(p)] if len(base) == len(prompts) else [0]
            print(f"{name:40}" + "".join(f"{v:10.1f}" for v in row) + f"{100 * sum(loss) / len(loss):9.1f}% {sum(sw) / max(len(sw), 1):8.1f}")
    # how soon the two can be told apart: DFlash 2's lead over the first N rounds, by what held and by what was promised
    print("\nln(DFlash 2's rate / the MTP's) over the first N rounds of each: held | promised")
    for p in prompts:
        line = f"  {p:14}"
        for n in (8, 16, 32, 64, 10 ** 6):
            v = [[], []]
            for rd in rounds:
                if ("mtp", p, rd) not in data or ("dflash2", p, rd) not in data:
                    continue
                tr = [[r for r in data[(a, p, rd)] if not r.cold and not r.sfx][:n] for a in ("mtp", "dflash2")]
                for w, f in enumerate((lambda r: r.a + 1, lambda r: r.e)):
                    a, b = (sum(map(f, t)) / sum(r.ms for r in t) for t in tr)
                    v[w].append(math.log(b / a))
            line += f"  {n if n < 1e6 else 'all':>4}: " + " | ".join("/".join(f"{x:+.2f}" for x in w) for w in v)
        print(line)


if __name__ == "__main__":
    main()
