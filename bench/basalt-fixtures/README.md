# basalt-bench's decode prompts

`conv.ids`, `struct.ids` and `prose.ids` are the three decode prompts of [Basalt](https://github.com/jesdga95/basalt)'s
`basalt-bench`, copied unchanged from its `data/bench/` at commit 94498041 (MIT License, Copyright (c) 2026 Jesús Gulfo).
They are token ids, already templated: Qwen3's chat template with thinking off (`<think>\n\n</think>\n\n`), no
system turn, which is what `basalt-bench` sends to Qwen4-35B-A3B too.

| Fixture | Prompt | Tokens | Sampling |
|---|---|---:|---|
| `conv` | "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words." | 1,200 | temperature 0.6, top-p 0.95, top-k 20 |
| `struct` | a JSON-array prompt | up to 8,192 | greedy |
| `prose` | "Write an essay on the Odyssey." | 1,200 | temperature 0.6, top-p 0.95, top-k 20 |

`tools/dflash2_bench.py --prompts bconv,bstruct,bprose` runs them on Mantissa with the same lengths and sampling, so
its tok/s compare with `basalt-bench`'s "Conversation", "Structured output" and "Prose" on the same PC.
