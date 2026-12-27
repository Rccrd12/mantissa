"""tools/gemma4/serve_smoke.py - mantissa-gemma4 --serve, spoken to as serve/server.py does: a greedy request, the
same conversation continued (its prompt starts as the first one's tokens: the engine goes on from its context), a
sampled request, a STOP in the middle of one, a thinking budget (think_budget / think_end), and the greedy answer read
again after a longer text: the model must know its own words.

    python tools/gemma4/serve_smoke.py ENGINE MODEL PROMPT_IDS_FILE
Prints each request's PP / DONE lines and its first tokens; exits 1 if a request ends without DONE, the continued
conversation's prompt was not taken from the context (its PP line's last field: the position it started from) or the
answer read again is the model's first choice for fewer than 9 tokens in 10.
"""
import subprocess
import sys
import time


def main():
    eng, model, ids_file = sys.argv[1:4]
    ids = [int(t) for t in open(ids_file).read().split()]
    p = subprocess.Popen([eng, "--model", model, "--serve", "--max-context", "2048"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1)
    ready = ""
    while not ready.startswith("READY"):
        ready = p.stdout.readline()
        if not ready:
            sys.exit("the engine ended before READY")
        print(ready.strip())
    ok = True

    def gen(head, prompt, stop_after=None):
        nonlocal ok
        p.stdin.write(f"{head} {','.join(map(str, prompt))}\n")
        p.stdin.flush()
        out, pp = [], []
        t0 = time.time()
        while True:
            line = p.stdout.readline()
            if not line:
                ok = False
                print("  no DONE")
                return out, pp
            line = line.strip()
            if line.startswith("T "):
                out.append(int(line[2:]))
                if stop_after is not None and len(out) == stop_after:
                    p.stdin.write("STOP\n")
                    p.stdin.flush()
            elif line.startswith("PP "):
                pp.append(line)
            elif line.startswith("DONE"):
                print(f"  {pp[-1] if pp else '(no PP)'} | {line} | {len(out)} tokens in {time.time() - t0:.1f} s: {out[:12]}")
                return out, pp
            elif line.startswith("ERR"):
                ok = False
                print("  " + line)
                return out, pp

    print("greedy, 48 tokens:")
    a, _ = gen("GEN 48 temperature=0", ids)
    print("the same conversation, continued (the answer and one more user turn):")
    more = ids + a + [106, 107, 105, 2364, 107, 9259, 236888, 106, 107, 105, 4368, 107]
    b, pp = gen("GEN 32 temperature=0", more)
    start = int(pp[0].split()[-1]) if pp else 0
    if start < len(ids):
        ok = False
        print(f"  started from position {start}: the context was not reused")
    print("sampled (temperature 0.8, top_p 0.95, seed 7):")
    gen("GEN 32 temperature=0.8 top_p=0.95 seed=7 penalty_repeat=1.1", ids)
    print("STOP after 5 tokens:")
    c, _ = gen("GEN 200 temperature=0", ids, stop_after=5)
    if len(c) > 12:
        ok = False
        print("  STOP did not stop it")
    print("thinking budget of 3 (think_end=101): the 4th token is 101")
    d, _ = gen("GEN 8 temperature=0 think_budget=3 think_end=101", ids)
    if len(d) < 4 or d[3] != 101 or d[:3] != a[:3]:
        ok = False
        print("  the budget did not close the thinking")
    # A decode pass runs as a CUDA graph captured at the first text's position: read at an earlier one next, it must not
    # see the rows past its own (an MLA model's did: 65 first choices of 199)
    print("the greedy answer read again, after a longer text:")
    for skip, text in ((len(more), more + b), (len(ids), ids + a)):
        p.stdin.write(f"PPL {skip} {','.join(map(str, text))}\n")
        p.stdin.flush()
        line = p.stdout.readline()
        while line and not line.startswith(("PPL ", "ERR")):
            line = p.stdout.readline()
        print("  " + line.strip())
        if not line.startswith("PPL "):
            ok = False
            break
        hits, scored = map(int, line.split()[2:4])
        if hits < 0.9 * scored:
            ok = False
            print(f"  only {hits} of its {scored} tokens are the model's first choice")
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=60)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
