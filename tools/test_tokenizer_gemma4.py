"""tools/strata_tokenizer.py's "gemma4" scheme (SentencePiece-style BPE) on a small hand-made vocabulary: spaces as
U+2581 merged across words, merges by rank over a whole line, newline runs, byte fallback, special tokens, the round
trip, and the tokenizer/ directory written and read back (merges.json).  The real vocabulary is checked against
llama.cpp's own tokenizer on the GPU runner (tools/gemma4/tok_check.py).

    python -m unittest tools.test_tokenizer_gemma4
"""
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import strata_tokenizer as ST  # noqa: E402

S = "▁"


def vocab():
    toks = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "\n", "\n\n"] + ["<0x%02X>" % b for b in range(256)]
    types = [3, 3, 3, 2, 3, 3, 1, 1] + [6] * 256
    for t in ["a", "b", "d", "e", "h", "l", "o", "r", "w", S, "he", "ll", "llo", "hello", S + "w", "or", S + "wor",
              "ld", S + "world", S + "hello", "o" + S, "lo" + S]:
        toks.append(t)
        types.append(1)
    merges = ["h e", "l l", "ll o", "he llo", S + " w", "o r", S + "w or", "l d", S + "wor ld", S + " hello",
              "\n \n"]
    return toks, merges, types


def tk():
    return ST.Tokenizer(*vocab()[:2], vocab()[2], pre="gemma4")


class Gemma4(unittest.TestCase):
    def pieces(self, t, s, special=False):
        return [t.tokens[i] for i in t.encode(s, parse_special=special)]

    def test_spaces_and_merges(self):
        t = tk()
        self.assertEqual(self.pieces(t, "hello world"), ["hello", S + "world"])
        self.assertEqual(self.pieces(t, " hello"), [S + "hello"])

    def test_newline_runs(self):
        t = tk()
        self.assertEqual(self.pieces(t, "hello\n\nworld"), ["hello", "\n\n", "w", "or", "ld"])
        self.assertEqual(self.pieces(t, "a\n\n\nb"), ["a", "\n\n", "\n", "b"])     # (BPE over a run not in the vocab)

    def test_byte_fallback_and_round_trip(self):
        t = tk()
        for s in ["héllo  world\n\n\n", "\U0001f600 x", "", " ", "\t\r\n"]:
            self.assertEqual(t.decode(t.encode(s)), s)
        self.assertEqual(self.pieces(t, "é"), ["<0xC3>", "<0xA9>"])

    def test_special_tokens(self):
        t = tk()
        self.assertEqual(self.pieces(t, "<bos><|turn>hello<turn|>", special=True),
                         ["<bos>", "<|turn>", "hello", "<turn|>"])
        self.assertNotIn("<|turn>", self.pieces(t, "<|turn>hello"))     # (control: only with parse_special)

    def test_long_line_matches_the_quadratic_bpe(self):
        t = tk()
        word = ("hello world " * 300).replace(" ", S)
        self.assertEqual(t._bpe_spm(word), t._bpe(word))

    def test_directory_round_trip(self):
        t = tk()
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "tokenizer"
            out.mkdir()
            (out / "vocab.json").write_text(json.dumps(t.ids, ensure_ascii=False), encoding="utf-8")
            (out / "merges.json").write_text(json.dumps(vocab()[1], ensure_ascii=False), encoding="utf-8")
            (out / "token_type.json").write_text(json.dumps(t.token_types))
            (out / "tokenizer.json").write_text(json.dumps({"model": "gemma4", "pre": "gemma4"}))
            back = ST.Tokenizer.from_dir(out)
            s = "hello world\n\nhello é"
            self.assertEqual(back.encode(s), t.encode(s))
            self.assertEqual(back.decode(back.encode(s)), s)


if __name__ == "__main__":
    unittest.main()
