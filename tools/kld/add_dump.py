#!/usr/bin/env python3
"""tools/kld/add_dump.py - --dump-logits for the engines of Mistral 5 Nano and of the general one, for bench/kld.md.

    python tools/kld/add_dump.py SOURCES

mantissa (Qwen4) writes its logits with --dump-logits FILE --logits-stride N --prefill-until P.  mantissa-nemochonk and
mantissa-gemma4 don't: this adds the same three options to a checkout made for the measurement, which is then built as
usual.  The arithmetic stays the engine's own: a prompt's passes, then a token at a time, as in an answer without a drafter.
Each change needs its place in the source exactly once, or nothing is written."""
import sys
from pathlib import Path

OPTIONS = ('else if (a == "--dump") dump = next();',
           'else if (a == "--dump") dump = next();\n'
           '        else if (a == "--dump-logits") kld_file = next();\n'
           '        else if (a == "--logits-stride") kld_every = std::max(1, std::atoi(next().c_str()));\n'
           '        else if (a == "--prefill-until") kld_until = std::atoi(next().c_str());')
VARS = '    std::string kld_file;\n    int kld_every = 1, kld_until = 0;\n'
# the file: int32 n_vocab, int32 rows, then float32 rows - positions 0, N, 2N, ... and the last one
WRITER = """        if (!kld_file.empty()) {
            const int N = (int) toks.size(), P = std::max(0, std::min(kld_until, N - 1));
            auto kept = [&](int q) { return q % kld_every == 0 || q == N - 1; };
            int32_t head[2] = {(int32_t) NVOCAB, 0};
            for (int q = 0; q < N; ++q) head[1] += kept(q);
            std::ofstream kf(kld_file, std::ios::binary);
            kf.write((const char*) head, sizeof head);
            int32_t done = 0;
            auto put = [&](int q, const float* row) {
                if (!kept(q)) return;
                kf.write((const char*) row, (std::streamsize) NVOCAB * 4);
                ++done;
            };
READ
            kf.close();
            if (done != head[1] || !kf) die("--dump-logits: " + std::to_string(done) + " rows of " + std::to_string(head[1]));
            std::printf("dump-logits: %d rows, %d tokens in the prompt's passes, %d one at a time\\n", done, P, N - P);
            return 0;
        }
"""
MISTRAL = WRITER.replace("NVOCAB", "e.n_vocab").replace("READ", """            e.score_init();
            e.reset();
            e.score_row = put;
            for (int p = 0; p < P; p += e.PMAX)
                if (!e.prompt_chunked || !e.pass(toks.data() + p, std::min(e.PMAX, P - p), p, true))
                    die("--dump-logits needs NEMO_BATCH over 16");
            e.score_row = nullptr;
            for (int q = P; q < N; ++q) {
                e.step(toks[q], q, true);
                put(q, e.h_logits.data());
            }""")
GENERAL = WRITER.replace("NVOCAB", "e.c.n_vocab").replace("READ", """            e.lite = 0;
            e.kld_row = put;
            e.kld_keep = kept;
            const int pass = e.pass_tokens(false);
            for (int p = 0; p < P; p += pass) e.forward(toks.data() + p, std::min(pass, P - p), p, true);
            e.kld_row = nullptr;
            for (int q = P; q < N; ++q) {
                e.forward(&toks[q], 1, q, true);
                put(q, e.h_logits);
            }""")
ROWS = """        if (kld_row && nx_mode == 0) {   // (a prompt's pass: the logits of the kept rows, one at a time)
            if (gmode) die("--dump-logits: a prompt's pass in a graph");
            for (int t = 0; t < T; ++t) {
                if (!kld_keep(pos0 + t)) continue;
                rms(h + (size_t) t * E, out_norm, x, E, 1);
                head_mv(head, x, logits, 1, true, false);   // (every word exact, however the matrix is laid out)
                if (c.softcap > 0) k_softcap<<<nblk(c.n_vocab), TB, 0, s>>>(logits, c.softcap, c.n_vocab);
                CK(cudaMemcpyAsync(h_logits, logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                kld_row(pos0 + t, h_logits);
            }
        }
"""


def before(place: str, text: str):
    return place, text + place


def after(place: str, text: str):
    return place, place + text


CHANGES = {
    "src/nemochonk/nemochonk_main.cu": [
        OPTIONS,
        before("    int score_from = -1,", VARS),
        # (every word's exact score: an answer reads the vocabulary's matrix in two passes, the unlikely words left out)
        ("    e.every_score = !dump.empty() ||", "    e.every_score = !dump.empty() || !kld_file.empty() ||"),
        before("        if (score_from >= 0 || check_ckpt > 0) {\n", MISTRAL)],
    "src/gemma4/gemma4_main.cu": [
        OPTIONS,
        after("#include <fstream>\n", "#include <functional>\n"),
        after("    std::vector<float> dump_logits;\n",
              "    std::function<void(int, const float*)> kld_row;   // --dump-logits\n    std::function<bool(int)> kld_keep;\n"),
        before("        if (want_logits) {\n            const float* hin = h + (size_t) (T - rows) * E;\n", ROWS),
        before("    for (int i = 1; i < argc; ++i) {\n", VARS),
        after('        if (toks.empty()) die("no tokens");\n', GENERAL)],
}


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root, new = Path(sys.argv[1]), {}
    for name, changes in CHANGES.items():
        with open(root / name, encoding="utf-8", newline="") as f:
            raw = f.read()
        s = raw.replace("\r\n", "\n")
        if "--dump-logits" in s:
            print(f"{name}: already there")
            continue
        for place, text in changes:
            if s.count(place) != 1:
                sys.exit(f"{name}: found {s.count(place)} times, not once:\n{place}")
            s = s.replace(place, text)
        new[name] = s.replace("\n", "\r\n") if "\r\n" in raw else s
    for name, s in new.items():
        with open(root / name, "w", encoding="utf-8", newline="") as f:
            f.write(s)
        print(f"{name}: --dump-logits added")
    return 0


if __name__ == "__main__":
    sys.exit(main())
