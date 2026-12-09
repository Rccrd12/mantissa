"""tools/gemma4/vision_e2e.py - a picture read by Gemma 4 26B-A4B end to end, as serve/server.py does it on demand:
mantissa-gemma4 --serve --vision starts first (and sizes its expert cache from the whole card), lends the encoder the
VRAM it needs (VLEND), mantissa-vision encodes the picture on the GPU with the model's mmproj and ends, the engine takes
its memory back (VRECLAIM, every expert back in its slot), then GENI asks about the picture; the same conversation goes
on with a second question (the context, picture included, reused) and a text-only request follows.

    python tools/gemma4/vision_e2e.py ENGINE MODEL.gguf MMPROJ.gguf MANTISSA-VISION [--cpu-encoder] [--attn-blocks]

The picture is drawn here (a BMP: a red circle, a blue square and a green triangle on white).  Exits 1 when a step
fails or the answer names neither the shapes nor their colours.
"""
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def picture(path, w=512, h=384):
    """White, a red circle on the left, a blue square in the middle, a green triangle on the right (24-bit BMP)."""
    rows = []
    for y in range(h):
        row = bytearray()
        for x in range(w):
            r, g, b = 255, 255, 255
            if (x - 100) ** 2 + (y - 192) ** 2 < 70 ** 2:
                r, g, b = 220, 20, 20
            elif 200 <= x < 320 and 132 <= y < 252:
                r, g, b = 20, 40, 220
            elif 350 <= x < 490 and y >= 132 and y < 252 and abs(x - 420) <= (y - 132) * 70 / 120:
                r, g, b = 20, 170, 40
            row += bytes((b, g, r))
        row += b"\0" * ((4 - len(row) % 4) % 4)
        rows.append(bytes(row))
    data = b"".join(reversed(rows))   # (BMP: bottom row first)
    hdr = b"BM" + struct.pack("<IHHI", 54 + len(data), 0, 0, 54)
    info = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(data), 2835, 2835, 0, 0)
    pathlib.Path(path).write_bytes(hdr + info + data)


def main():
    eng, model, mmproj, vexe = sys.argv[1:5]
    gpu_encoder = "--cpu-encoder" not in sys.argv[5:]
    extra = ["--attn-blocks", "1"] if "--attn-blocks" in sys.argv[5:] else []
    import jinja2
    import strata_tokenizer as ST
    from gguf_reader import GGUFFile
    tok = ST.Tokenizer.from_gguf(model)
    md = GGUFFile(pathlib.Path(model)).metadata
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="g4vis-"))
    img, emb = tmp / "shapes.bmp", tmp / "shapes.sve"
    picture(img)
    ok = True

    # the encoder's need on this card, measured as the server does (before the model loads)
    need_mb = 0
    if gpu_encoder:
        r = subprocess.run([vexe, "--mmproj", mmproj, "--model", model, "--gpu", "--max-tokens", "280", "--measure"],
                           capture_output=True, text=True, timeout=600)
        mem = [l for l in r.stdout.splitlines() if l.startswith("MEM ")]
        if not mem:
            print("measure: no MEM line\n" + r.stdout[-800:] + r.stderr[-1500:])
            sys.exit(1)
        need_mb = int(mem[0].split()[1]) // (1 << 20) + 1
        print(f"the encoder needs {need_mb} MB on this GPU")

    env = dict(os.environ, MANTISSA_VISION_LEND_MB=str(need_mb)) if need_mb else dict(os.environ)
    p = subprocess.Popen([eng, "--model", model, "--serve", "--vision", "--max-context", "4096", "--chunk", "512", *extra],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
    info = ""
    while True:
        line = p.stdout.readline()
        if not line:
            sys.exit("the engine ended before READY")
        print(line.strip())
        if line.startswith("INFO"):
            info = line
        if line.startswith("READY"):
            break
    lend = int(next((f.split("=")[1] for f in info.split() if f.startswith("vision_lend=")), "0"))

    def say(cmd, expect):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()
        while True:
            l = p.stdout.readline().strip()
            if l.startswith(expect) or l.startswith("ERR") or not l:
                print(f"{cmd} -> {l}")
                return l

    if gpu_encoder and lend == 0:
        print("the engine cannot lend the encoder its memory: the encoder runs on the CPU")
        gpu_encoder = False
    if gpu_encoder:
        got = say("VLEND", "VLENT")
        ok &= got.startswith("VLENT")
    t0 = time.time()
    v = subprocess.Popen([vexe, "--mmproj", mmproj, "--model", model, "--max-tokens", "280"] + (["--gpu"] if gpu_encoder else []),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    while True:
        l = v.stdout.readline()
        if not l:
            sys.exit("mantissa-vision ended before READY")
        if l.startswith("READY") or l.startswith("ERR"):
            print("mantissa-vision: " + l.strip())
            break
    v.stdin.write(f"ENC {img} {emb}\n")
    v.stdin.flush()
    enc = v.stdout.readline().strip()
    print(f"ENC -> {enc} ({time.time() - t0:.1f} s with the encoder's start)")
    v.stdin.write("QUIT\n")
    v.stdin.flush()
    v.wait(timeout=60)
    if not enc.startswith("OK"):
        sys.exit(1)
    n_img = int(enc.split()[1])
    if gpu_encoder:
        ok &= say("VRECLAIM", "VRECLAIMED").startswith("VRECLAIMED")

    env_j = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env_j.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env_j.from_string(md["tokenizer.chat_template"])
    pad = tok.encode("<|image|>", parse_special=True)
    boi = tok.encode("<|image>", parse_special=True)
    eoi = tok.encode("<image|>", parse_special=True)
    assert len(pad) == len(boi) == len(eoi) == 1, (pad, boi, eoi)

    def prompt(messages):
        text = tpl.render(messages=messages, add_generation_prompt=True, bos_token="<bos>", enable_thinking=False)
        ids, out = tok.encode(text, parse_special=True), []
        for t in ids:   # each picture's one <|image|> -> <|image> <|image|> x n <image|>, as Gemma 4's processor writes
            out += boi + pad * n_img + eoi if t == pad[0] else [t]
        return out

    def gen(head, ids):
        nonlocal ok
        p.stdin.write(f"{head} {','.join(map(str, ids))}\n")
        p.stdin.flush()
        out, pp, t0 = [], [], time.time()
        while True:
            l = p.stdout.readline()
            if not l:
                ok = False
                print("  the engine ended")
                return out, pp
            l = l.strip()
            if l.startswith("T "):
                out.append(int(l[2:]))
            elif l.startswith("PP "):
                pp.append(l)
            elif l.startswith("DONE"):
                print(f"  {pp[-1] if pp else '(no PP)'} | {l} | {len(out)} tokens in {time.time() - t0:.1f} s")
                return out, pp
            elif l.startswith("ERR"):
                ok = False
                print("  " + l)
                return out, pp

    q1 = "Describe this picture: which shapes do you see, and what colour is each one?"
    m1 = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q1}]}]
    ids1 = prompt(m1)
    print(f"request 1: {len(ids1)} tokens, {n_img} of them the picture's")
    a1, _ = gen(f"GENI 160 temperature=0 {emb}", ids1)
    ans1 = tok.decode([t for t in a1 if t not in (106, 1)])
    print("answer 1: " + ans1.strip().replace("\n", " / ")[:700])
    low = ans1.lower()
    named = sum(w in low for w in ("circle", "square", "triangle")) + sum(w in low for w in ("red", "blue", "green"))
    if named < 4:
        ok = False
        print(f"  the answer names {named} of the 3 shapes and 3 colours")
    m2 = m1 + [{"role": "assistant", "content": ans1.strip()},
               {"role": "user", "content": "Which shape is on the far right, and what colour is it? One sentence."}]
    ids2 = prompt(m2)
    a2, pp2 = gen(f"GENI 60 temperature=0 {emb}", ids2)
    ans2 = tok.decode([t for t in a2 if t not in (106, 1)])
    print("answer 2: " + ans2.strip().replace("\n", " / ")[:400])
    start = int(pp2[0].split()[-1]) if pp2 else 0
    print(f"  went on from position {start} of {len(ids2)} (the first request's prompt: {len(ids1)})")
    # (the template writes the answer back without what the model wrote around it, so the shared start ends inside
    # the first prompt's last turn: reuse means the engine went on past the picture, not past the whole prompt)
    pic_end = max(i for i, t in enumerate(ids1) if t == eoi[0]) + 1
    if start < pic_end:
        ok = False
        print(f"  the context (with its picture, positions up to {pic_end}) was not reused")
    if "triangle" not in ans2.lower() or "green" not in ans2.lower():
        ok = False
        print("  the second answer does not say a green triangle")
    m3 = [{"role": "user", "content": "In one sentence: what is the capital of Italy?"}]
    a3, _ = gen("GEN 40 temperature=0", prompt(m3))
    ans3 = tok.decode([t for t in a3 if t not in (106, 1)])
    print("answer 3 (text only): " + ans3.strip()[:200])
    if "rome" not in ans3.lower() and "roma" not in ans3.lower():
        ok = False
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=60)
    print("vision e2e: " + ("passed" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
