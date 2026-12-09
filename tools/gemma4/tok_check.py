"""tools/gemma4/tok_check.py - tools/strata_tokenizer.py's "gemma4" scheme against llama.cpp's own tokenizer.

  tok_check.py corpus OUT_FILE [PROMPT_FILE]     write the corpus (texts ended by 0x1E) for llama_tokenize
  tok_check.py check MODEL.gguf CORPUS LLAMA_IDS  encode each text, compare with llama.cpp's ids, round-trip it

The corpus is chosen to hit what the scheme does differently from byte-level BPE: spaces as U+2581 merged across
words, newline runs that are tokens (or not), byte fallback for characters outside the vocabulary, special tokens
written in the text, and a line thousands of characters long (the merges run over a whole line).
Exits 1 on any difference.
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

CORPUS = [
    "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "a\n\nb\n\n\n\n\n\n\n\n\n\n\n\nc",
    "def f(x):\n\treturn x  # comment\n", "你好，世界", "مرحبا بالعالم",
    "\U0001f600\U0001f680\U0001f1fa\U0001f1f8 emoji", "é́ combining", "\x00\x01\x7f control",
    " non-breaking space", "1234567890 3.14159 1e-9", "MixedCASE_and-dashes", "\r\n\r\n", "  ",
    "    four spaces\n        eight\n\t\ttabs", "Café crème brûlée naïve über straße",
    "Привет, мир! こんにちは 한국어 สวัสดี",
    "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Hello!<turn|>",
    "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
    "<start_of_turn> not special here <end_of_turn> <|turn <turn|",
    "https://example.com/path?q=a+b&x=%20y#frag", "{\"key\": [1, 2, {\"n\": null}], \"s\": \"a\\\\n\"}",
    "x" * 5000, ("The quick brown fox jumps over the lazy dog. " * 120).strip(),
    "\U0001d4d7\U0001d4ee\U0001d4f5\U0001d4f5\U0001d4f8 math letters ∑∫√∞",
    " ", "\n", "", "\t", "a b  c   d    e     f",
]


def corpus(out, prompt=None):
    texts = list(CORPUS)
    if prompt:
        texts.append(pathlib.Path(prompt).read_text(encoding="utf-8"))
    pathlib.Path(out).write_bytes(b"".join(t.encode("utf-8") + b"\x1e" for t in texts))
    print(f"{len(texts)} texts")


def check(model, corpus_file, llama_ids):
    import strata_tokenizer as ST
    t0 = time.time()
    tk = ST.Tokenizer.from_gguf(model)
    print(f"loaded in {time.time() - t0:.1f} s: vocab {len(tk.tokens)}, merges {len(tk.ranks)}, pre {tk.pre}")
    texts = [b.decode("utf-8") for b in pathlib.Path(corpus_file).read_bytes().split(b"\x1e")[:-1]]
    want = [[int(x) for x in line.split()] for line in pathlib.Path(llama_ids).read_text().split("\n")[:len(texts)]]
    bad = 0
    t0 = time.time()
    n_tok = 0
    for s, w in zip(texts, want):
        got = tk.encode(s, parse_special=True)
        n_tok += len(got)
        if got != w:
            bad += 1
            i = next((k for k in range(min(len(got), len(w))) if got[k] != w[k]), min(len(got), len(w)))
            print(f"  DIFF {s[:40]!r}: {len(got)} vs llama.cpp's {len(w)} ids, first at {i}: "
                  f"{[tk.tokens[x] for x in got[i:i + 4]]} vs {[tk.tokens[x] for x in w[i:i + 4]]}")
        back = tk.decode(got)
        if back != s:
            print(f"  ROUND TRIP {s[:40]!r} -> {back[:40]!r}")
            bad += 1
    print(f"gemma4 tokenizer: {len(texts)} texts, {n_tok} tokens in {time.time() - t0:.2f} s, {bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "corpus":
        corpus(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        sys.exit(check(*sys.argv[2:5]))
