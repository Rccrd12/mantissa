"""tools/strata_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

try:
    import regex
except ImportError:          # (--add-model's first look runs before the setup installs the Python packages: what it
    regex = None             #  needs here, KNOWN_PRE and pre_patterns, needs none; a Tokenizer imports it then)

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}


def _vocab_fingerprint(tokens, ids) -> str:
    """A digest of the token table and its reverse map as they stand: the same on every call while they are
    untouched, something else once memory corruption has scribbled either (see Tokenizer.corruption_note)."""
    h = hashlib.sha1()
    for t in tokens:
        h.update(t.encode("utf-8", "surrogatepass"))
        h.update(b"\0")
    h.update(str(len(ids)).encode())
    return h.hexdigest()[:16]

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# GPT-4o's (o200k) split, Inkling 2's: its tokenizer.json's one Split (invert, "Removed") with this regex and no
# normalizer - before the byte-level map.
O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The other byte-level BPE splits of the mixture-of-experts models the MoE engine runs (src/gemma4: qwen3moe, deepseek2
# and others it composes), each transcribed from llama.cpp's src/llama-vocab.cpp for the `pre` its GGUFs carry, and
# each the model's own tokenizer.json regex (an HF Split, "Isolated"):
#   qwen2 (Qwen3's MoE models, and the names llama.cpp reads the same: deepseek-r1-qwen) - LLAMA_VOCAB_PRE_TYPE_QWEN2:
#     QWEN35_PATTERN's shape without \p{M}, as Qwen2/Qwen3's tokenizer.json writes it
#   glm4, glm5 (GLM-4.5-Air, GLM-4.7-Flash) - LLAMA_VOCAB_PRE_TYPE_CHATGLM4 with ignore_merges: numbers in runs of 3
#   deepseek-v3 (DeepSeek-V3/R1 and their distillations into deepseek2) - LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM: three
#     regexes in turn, each cutting the pieces the one before left (numbers of 3, then CJK runs, then words), as
#     llama.cpp's unicode_regex_split and the tokenizer.json's Sequence of Splits do
QWEN2_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
GLM4_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"
    r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
)
# flint (Flint 1.1) - LLAMA_VOCAB_PRE_TYPE_FLINT: like deepseek-v3, three regexes in turn (numbers of 3, CJK runs, then
#   words split at case changes, punctuation runs, newlines and spaces); no ignore_merges, clean_spaces off (the decode
#   is the bytes as they are, which is what decode() does).  <|user|> and <|observation|> end its turns: the server's
#   stop_ids hold them already
FLINT_PATTERNS = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"| ?[\p{P}\p{S}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
)
# tekken-num3 (Mistral 5 Nano, NemoChonk) - LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 with ignore_merges: words split at case
#   changes, numbers in right-aligned groups of 3, punctuation runs taking a trailing "/" or newlines.  This is the
#   regex llama.cpp's comment quotes from the model's tokenizer.json; llama.cpp itself runs an adaptation of it
#   (\p{Lu}... written as lookaheads) for its own regex engine
TEKKEN_NUM3_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
# tekken (Mistral's, and NVIDIA's Nemotron 3) - LLAMA_VOCAB_PRE_TYPE_TEKKEN with ignore_merges: the same split with every
#   digit on its own, as the models' tokenizer.json writes it (an HF Split, "Isolated")
TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
TEKKEN = ("tekken-num3", "tekken")
QWEN2 = ("qwen2", "deepseek-r1-qwen")
GLM4 = ("glm4", "glm5")
DEEPSEEK3 = ("deepseek-v3",)
FLINT = ("flint",)

# Inkling 2's pre-tokenizer under the names its GGUFs carry: "gpt-4o" (the conversion as unsloth's UD-Q4_K_XL was
# made), "inkling" (as their UD-Q3_K_XL was, later) and "inkling2" (llama.cpp master's: Inkling-2-Mini's files) - the
# same split, the same vocabulary and merges
O200K = ("gpt-4o", "inkling", "inkling2")

# Gemma 4's (tokenizer.ggml.model "gemma4"): SentencePiece-style BPE, not byte-level.  Transcribed from llama.cpp's
# src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_GEMMA4): every space becomes U+2581 (escape_whitespaces), the text is cut
# only into lines and runs of newlines (this pattern), and the merges run over a whole line's UTF-8 CHARACTERS - no
# word split, so a merge can cross a U+2581.  A run of newlines that is itself a token is that token.  A piece the
# merges leave outside the vocabulary goes out as its bytes, <0xXX> tokens (byte fallback).  BOS is always added.
GEMMA4_PATTERN = r"[^\n]+|[\n]+"
SPACE = "\u2581"
SPM = ("gemma4",)


KNOWN_PRE = ("qwen35", "qwen4") + O200K + SPM + QWEN2 + GLM4 + DEEPSEEK3 + FLINT + TEKKEN


def pre_patterns(pre: str) -> tuple:
    """The regexes a `pre` splits text with, in the order they run."""
    if pre in O200K:
        return (O200K_PATTERN,)
    if pre in SPM:
        return (GEMMA4_PATTERN,)
    if pre in QWEN2:
        return (QWEN2_PATTERN,)
    if pre in GLM4:
        return (GLM4_PATTERN,)
    if pre in DEEPSEEK3:
        return DEEPSEEK3_PATTERNS
    if pre in FLINT:
        return FLINT_PATTERNS
    if pre in TEKKEN:
        return (TEKKEN_PATTERN if pre == "tekken" else TEKKEN_NUM3_PATTERN,)
    return (QWEN35_PATTERN,)


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None):
        self.tokens = tokens
        self.pre = pre
        # Each supported scheme names a transcription of the vendored llama.cpp reference; an
        # unknown scheme is REFUSED rather than silently tokenized with the wrong splits.
        if pre not in KNOWN_PRE:
            raise ValueError("the %r pre-tokenizer is not transcribed; known: %s" % (pre, ", ".join(KNOWN_PRE)))
        self.spm = pre in SPM
        # ignore_merges: an exact vocab hit emits the whole pre-token piece (no merges applied); only the leftovers go
        # through BPE.  `qwen4` (Qwen4 35B-A3B): llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35 splits WITH ignore_merges
        # (src/llama-vocab.cpp, tokenizer_pre == "qwen4").  `gpt-4o` (Inkling 2's: its tokenizer.json's one Split with
        # GPT-4o's o200k regex - O200K_PATTERN - and no normalizer, its BPE with ignore_merges; also named "inkling":
        # O200K) the same
        self.ignore_merges = pre in ("qwen4",) + O200K + GLM4 + TEKKEN
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        self._loaded_fingerprint = _vocab_fingerprint(self.tokens, self.ids)
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges if self.spm else ()):
            # (llama.cpp's load_bpe_ranks: split at the first space after the first character; its merges are not
            # checked against the vocabulary - a merged piece outside it goes out as bytes)
            cut = m.find(" ", 1) if m else -1
            self.ranks.setdefault((m[:cut], m[cut + 1:]) if cut > 0 else (m, ""), i)
        for i, m in enumerate(() if self.spm else merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        pats = pre_patterns(pre)
        global regex
        if regex is None:
            import regex
        self._re = regex.compile(pats[0])
        # (deepseek-v3: the regexes after the first, each cutting the pieces the one before made)
        self._then = [regex.compile(p) for p in pats[1:]]

        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    def corruption_note(self) -> str:
        """An empty string when the token tables still match what __init__ loaded, else the words an error should carry.  The
        tables are never written after load, so a difference is memory corruption in this process, not a bad file -
        2026-11-16: a server's in-memory table grew NUL bytes and lost entries after days of uptime (the same files
        encode fine in a fresh process), and the bare KeyErrors it raised read like a broken vocabulary.  The fix is
        a restart, so say that rather than leave callers to suspect the model files."""
        if _vocab_fingerprint(self.tokens, self.ids) == self._loaded_fingerprint:
            return ""
        return ("; the token table changed in memory after load (heap corruption in this process) - "
                "restart the process")

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_dir(cls, path) -> "Tokenizer":
        """A pack's tokenizer/ directory (extract() below), with the pre-tokenizer its tokenizer.json names: built
        without it, a pack would be split the qwen35 way whatever its model's split is (#27: numbers came back garbled
        in long prompts).  No tokenizer.json (never written by extract): qwen35."""
        t = pathlib.Path(path)
        vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        meta = json.loads((t / "tokenizer.json").read_text(encoding="utf-8")) if (t / "tokenizer.json").exists() else {}
        types = json.loads((t / "token_type.json").read_text()) if (t / "token_type.json").exists() else None
        merges = json.loads((t / "merges.json").read_text(encoding="utf-8")) if (t / "merges.json").exists() else \
            (t / "merges.txt").read_text(encoding="utf-8").split("\n")
        tk = cls(tokens, merges, types,
                 meta.get("pre", "qwen35"), meta.get("special_ids") or None)
        # "aliases" {id: text}: the text an output token stands for in what the server reads (token_bytes); prompts
        # still encode the tokens by their own text
        tk.aliases = {int(k): v for k, v in (meta.get("aliases") or {}).items()}
        return tk

    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from gguf_reader import GGUFFile
        md = GGUFFile(pathlib.Path(path)).metadata
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model not in ("gpt2", "gemma4"):
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2') or Gemma 4's ('gemma4'), got %r"
                             % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   # (llama.cpp: model gemma4 is pre gemma4 whatever tokenizer.ggml.pre says)
                   "gemma4" if model == "gemma4" else md.get("tokenizer.ggml.pre", "qwen35"), special)

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.
        """
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _bpe_spm(self, word: str) -> list[str]:
        """_bpe for a whole line (Gemma 4: thousands of characters, where _bpe's rescan is quadratic per merge): the
        same order - the lowest rank first, the leftmost of equal ranks - kept in a heap over a linked list, as
        llama.cpp's llm_tokenizer_bpe_session does."""
        import heapq
        sym = list(word)
        n = len(sym)
        if n < 2:
            return sym
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((sym[i], sym[i + 1]))
            if r is not None:
                heap.append((r, i, sym[i] + sym[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, joined = heapq.heappop(heap)
            j = nxt[i] if sym[i] is not None else -1
            if j < 0 or sym[i] + sym[j] != joined:
                continue                                  # (stale: one side merged since)
            sym[i] = joined
            sym[j] = None
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prv[nxt[j]] = i
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((sym[p], sym[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, sym[p] + sym[i]))
            q = nxt[i]
            if q >= 0:
                r2 = ranks.get((sym[i], sym[q]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, sym[i] + sym[q]))
        return [t for t in sym if t is not None]

    def _encode_spm_piece(self, piece: str) -> tuple:
        """One line, or one run of newlines, the Gemma 4 way (see GEMMA4_PATTERN)."""
        if piece.strip("\n") == "" and piece in self.ids:
            return (self.ids[piece],)
        got = []
        for tok in self._bpe_spm(piece.replace(" ", SPACE)):
            i = self.ids.get(tok)
            if i is not None:
                got.append(i)
                continue
            for b in tok.encode("utf-8"):
                i = self.ids.get("<0x%02X>" % b)
                if i is None:
                    raise KeyError("byte 0x%02X has no <0x%02X> token%s" % (b, b, self.corruption_note()))
                got.append(i)
        return tuple(got)

    def _split(self, text: str) -> list[str]:
        """The pre-tokenizer's pieces: one regex's matches (every split but deepseek-v3's matches every character), or
        several in turn - each regex's matches and the text between them both pieces, as llama.cpp's
        unicode_regex_split keeps them."""
        if not self._then:
            return self._re.findall(text)
        pieces = [text]
        for rx in [self._re] + self._then:
            out = []
            for p in pieces:
                pos = 0
                for m in rx.finditer(p):
                    if m.start() > pos:
                        out.append(p[pos:m.start()])
                    if m.end() > m.start():
                        out.append(m.group(0))
                    pos = m.end()
                if pos < len(p):
                    out.append(p[pos:])
            pieces = out
        return pieces

    def _encode_plain(self, text: str) -> list[int]:
        # a piece always encodes to the same ids, so they are remembered (a prompt repeats most of its words, and an
        # agent re-sends the whole conversation every turn); the memo is dropped whole when it grows past ~300K pieces
        memo = self.__dict__.setdefault("_piece_memo", {})
        if len(memo) > 300_000:
            memo.clear()
        out: list[int] = []
        for piece in self._split(text):
            hit = memo.get(piece)
            if hit is not None:
                out.extend(hit)
                continue
            if self.spm:
                ids = self._encode_spm_piece(piece)
                memo[piece] = ids
                out.extend(ids)
                continue
            # The vocab is stored in the BYTE-LEVEL alphabet, so the ignore_merges whole-vocab
            # lookup (llama-vocab.cpp L633-637: an exact hit is emitted whole, only leftovers
            # reach BPE) must run on the byte-MAPPED piece - for ASCII the mapping is the
            # identity and the raw lookup agrees, for everything else it does not (x=Δy²: the
            # mapped piece 'Â²' is one token, the raw piece '²' is not in the vocab at all).
            mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
            if self.ignore_merges and mapped in self.ids:
                ids = (self.ids[mapped],)
            else:
                got = []
                for tok in self._bpe(mapped):
                    i = self.ids.get(tok)
                    if i is None:
                        raise KeyError("BPE produced a token outside the vocabulary: %r%s"
                                       % (tok, self.corruption_note()))
                    got.append(i)
                ids = tuple(got)
            memo[piece] = ids
            out.extend(ids)
        return out

    def _encode_segment(self, text: str) -> list[int]:
        """_encode_plain, remembering long segments (the text between two special tokens: a message, a tool result):
        BPE never merges across a special token, so a re-sent conversation's earlier messages encode to the same ids
        and come from here (LRU, up to ~1M tokens)."""
        if len(text) < 2048:
            return self._encode_plain(text)
        cache = self.__dict__.get("_seg_cache")
        if cache is None:
            import collections
            import threading
            cache = self.__dict__["_seg_cache"] = collections.OrderedDict()
            self.__dict__["_seg_lock"] = threading.Lock()
            self.__dict__["_seg_tokens"] = 0
        lock = self.__dict__["_seg_lock"]
        with lock:
            hit = cache.get(text)
            if hit is not None:
                cache.move_to_end(text)
                return list(hit)
        ids = self._encode_plain(text)
        with lock:
            if text not in cache:
                cache[text] = tuple(ids)
                self.__dict__["_seg_tokens"] += len(ids)
                while self.__dict__["_seg_tokens"] > 1_000_000 and len(cache) > 1:
                    _, old = cache.popitem(last=False)
                    self.__dict__["_seg_tokens"] -= len(old)
        return ids

    def _encode_matching(self, text: str, pat, plain=()) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        KEEP IN STEP: serve/server.py's PromptMemo._encode (MANTISSA_PROMPT_MEMO) runs a copy of this loop over a prompt's
        tail, using `_special_re`, `special_tokens` and `_encode_segment`; a change here must be made there too
        (serve/test_prompt_memo.py checks that both give the same ids).

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.  A match that starts
        inside one of the `plain` (start, end) spans is not a token: it is left to the text around it.
        """
        if pat is None:
            return self._encode_segment(text)
        out: list[int] = []
        pos = 0
        spans = iter(sorted(plain))
        upcoming = next(spans, None)
        plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            while upcoming is not None and upcoming[0] <= start:   # matches come in text order: each span once
                plain_end = max(plain_end, upcoming[1])
                upcoming = next(spans, None)
            if start < plain_end:
                continue
            if start > pos:
                out.extend(self._encode_segment(text[pos:start]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_segment(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        `plain`: (start, end) spans of `text` that are ordinary text even where they spell a literal - a `</think>`
        or `<|user|>` quoted inside a message - and are tokenized with the text around them.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self.__dict__.setdefault("_bytes_cache", {})
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)%s"
                                 % (i, len(self.tokens), self.corruption_note()))
            alias = self.__dict__.get("aliases", {}).get(i)
            if alias is not None:
                b = cache[i] = alias.encode("utf-8")
                return b
            if self.token_types and self.token_types[i] in (3, 4):
                # a control / user-defined token is its text as is (llama.cpp's token_to_piece): not through the byte
                # alphabet, which is the identity for ASCII only
                b = cache[i] = self.tokens[i].encode("utf-8")
                return b
            if self.spm:
                t = self.tokens[i]
                if self.token_types and self.token_types[i] == 6 and len(t) == 6 and t.startswith("<0x"):
                    b = cache[i] = bytes([int(t[3:5], 16)])     # (a byte-fallback token)
                else:
                    b = cache[i] = t.replace(SPACE, " ").encode("utf-8")
                return b
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    raise KeyError("token %d contains a character outside the byte alphabet: %r%s"
                                   % (i, ch, self.corruption_note()))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def extract(gguf_path, out_dir, chat_template=None) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it.
    `chat_template`: a template file to write in place of the GGUF's (Inkling 2: thinkingmachines' own,
    tools/ik2/chat_template.jinja - the conversion's differs)."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_gguf(gguf_path)
    cfg = {
        "model": "gemma4" if tk.spm else "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": tk.spm,      # (Gemma 4: its chat template writes <bos> itself)
        # The pattern is SHIPPED, not recomputed by the reader: it is transcribed from llama.cpp for the
        # declared `pre` type, and a C++ port that re-derived it would be free to get `\p{M}` wrong again.
        "ignore_merges": tk.ignore_merges,
        "pre_pattern": pre_patterns(tk.pre)[0] if len(pre_patterns(tk.pre)) == 1 else list(pre_patterns(tk.pre)),
        "pre_pattern_source": ("GPT-4o's o200k Split, as the model's tokenizer.json gives it" if tk.pre in O200K else
                               ".ref/llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN2)" if tk.pre in QWEN2 else
                               ".ref/llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_CHATGLM4 with ignore_merges)"
                               if tk.pre in GLM4 else
                               ".ref/llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM, its regexes in "
                               "turn)" if tk.pre in DEEPSEEK3 else
                               ".ref/llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_FLINT, its regexes in turn)"
                               if tk.pre in FLINT else
                               ".ref/llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_%s, the tokenizer.json "
                               "regex its comment quotes)" % tk.pre.upper().replace("-", "_") if tk.pre in TEKKEN else
                               ".ref/llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_GEMMA4)" if tk.spm else
                               ".ref/llama.cpp src/llama-vocab.cpp (qwen4: LLAMA_VOCAB_PRE_TYPE_QWEN35 with "
                               "ignore_merges)" if tk.pre == "qwen4" else
                               ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"),
    }
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    merges = ["%s %s" % k for k, _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])]
    if tk.spm:
        # (a JSON list: Gemma 4's merges include runs of newlines, which a line per merge cannot hold)
        (out / "merges.json").write_text(json.dumps(merges, ensure_ascii=False), encoding="utf-8")
    else:
        (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    # the model's own chat template: fine-tunes change it
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    tpl = pathlib.Path(chat_template).read_text(encoding="utf-8") if chat_template else \
        GGUFFile(pathlib.Path(gguf_path)).metadata.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    ap.add_argument("--chat-template", help="a chat template file to write in place of the GGUF's")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out, args.chat_template)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
