# Qwen4-35B-A3B reference template

`chat_template.jinja` is the `tokenizer.chat_template` of unsloth's
[Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (revision
`85a51187d937d87d799be9a10fa30732ee31432c`, UD-Q4_K_S shard 1), with LF line endings. It is the template the pack's
tokenizer folder holds for that model and the one the server renders: reasoning_effort xhigh / high / low / off, a
system line that always names the effort, `<think>` opened by the generation prompt, and transformers'
`{% generation %}` blocks.

Copyright (c) Alibaba Cloud (Qwen). Distributed under the Apache License 2.0.
