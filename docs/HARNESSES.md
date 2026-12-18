# Coding agents on Mantissa

Mantissa speaks the three APIs coding agents use: Chat Completions (`/v1/chat/completions`), Anthropic's Messages
(`/v1/messages`) and Responses (`/v1/responses`). An agent that lets you set its server's address runs on your own
model, tool calls included. Back to the [docs](README.md).

The agents below were run against Mantissa through a whole agent turn (the model calls tools, two at once, the agent
runs them and sends the results back, the model answers), and `serve/test_harnesses.py` replays their requests on every
push:

| Agent | Version tried | API |
| :- | :- | :- |
| Claude Code | 2.1.346 | `/v1/messages` |
| OpenCode | 1.19.6 | `/v1/chat/completions` |
| Codex CLI | 0.177.4 | `/v1/responses` |
| Qwen Code | 0.29.10 | `/v1/chat/completions` |

The examples use `http://127.0.0.1:8080`, the address Mantissa starts on. Put yours if you changed the port, or use the
address from Settings › Use on other devices from another computer. Without an API key in Mantissa, any key works; with
one, give that key. The model's name is the one `GET /v1/models` lists (`qwen4-35b-a3b` for Qwen4-35B-A3B).

## Claude Code

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=your-key-or-any-text
export ANTHROPIC_MODEL=qwen4-35b-a3b
export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b     # its background tasks, on the same model
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072           # Mantissa's context size: compact before it is full
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

- **Set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the context size Mantissa runs at** (the dashboard's Context size). Claude
  Code doesn't know your model, so it assumes a window far larger and compacts the conversation only when Mantissa
  refuses a prompt as too long. It does compact then, but late: the summary request itself may not fit.
- `/context` counts with Mantissa's tokenizer (`/v1/messages/count_tokens`).
- Thinking follows Claude Code's effort (`/effort`, `CLAUDE_CODE_EFFORT_LEVEL`), from low to max.
- Claude Code's web search and web fetch run on Anthropic's servers: they don't work on a local model.

## OpenCode

`opencode.json` in your project, or `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "mantissa": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Mantissa",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "your-key-or-any-text" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4-35B-A3B", "tool_call": true, "reasoning": true,
                           "limit": { "context": 131072, "output": 32000 } }
      }
    }
  },
  "model": "mantissa/qwen4-35b-a3b"
}
```

Put Mantissa's context size in `limit.context`: OpenCode compacts at it.

## Codex CLI

`~/.codex/config.toml`:

```toml
model = "qwen4-35b-a3b"
model_provider = "mantissa"
model_context_window = 131072

[model_providers.mantissa]
name = "Mantissa"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
env_key = "MANTISSA_API_KEY"
```

Then `export MANTISSA_API_KEY=your-key-or-any-text` and `codex`. Codex warns that it has no metadata for the model;
it works anyway. Its hosted web search doesn't run on a local model. The [Responses API](RESPONSES.md) page says what
Mantissa supports of it.

## Qwen Code

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=your-key-or-any-text
export OPENAI_MODEL=qwen4-35b-a3b
qwen --auth-type openai
```

## Other agents

Any agent with an "OpenAI-compatible" provider (Cline, Roo Code, Continue, Kilo Code, Aider, Zed) takes the base URL
`http://127.0.0.1:8080/v1`, a key and the model's name. What Mantissa does for all of them:

- **Tool calls** stream as they are written, several in one answer when the model writes several.
  `parallel_tool_calls: false` (Anthropic: `tool_choice.disable_parallel_tool_use`) ends the answer at the first one,
  and `tool_choice` `"required"` or a named tool makes the answer start with a call.
- **Arguments follow the tool's schema**: a parameter that takes a string (also `["string", "null"]`, an `anyOf` of a
  string and null as Pydantic and MCP servers write it, or an enum of strings) gets the text as the model wrote it,
  `"42"` included; numbers, booleans, objects and arrays are decoded.
- **A prompt over the context is refused, never cut**: a 400 that Chat Completions clients read as
  `context_length_exceeded` and Claude Code as "prompt is too long". Both compact the conversation and try again.
- **A long system prompt and a changing tool list cost little**: the prompt Mantissa read last is kept, and tools that
  come back in another order are put back in their first order, so only what changed is read again.

## What still needs a real model

The tests above use a scripted model. On a real one, what matters is how well it picks tools and writes their
arguments in each agent's prompt, and how fast it reads those prompts (Claude Code's is about 15K tokens before the
first message). Report what you see with the agent's name and version
([CONTRIBUTING.md](../CONTRIBUTING.md#a-bug)).
