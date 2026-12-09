# Mantissa: guide for AI coding agents

How to build, test and contribute is in [CONTRIBUTING.md](CONTRIBUTING.md); the app's settings are in
[docs/SETTINGS.md](docs/SETTINGS.md). The web app is `serve/web/` (Preact without a build step, its text in English).

## Writing the app's text

Every description in the app follows these rules: settings, page intros, notes under a group, tooltips, toasts, warnings
and empty states, today's and every new one.

1. **One sentence.** A row's line under its name stays under 10-12 words; a page's intro is one sentence. Two only when
   the second says something the user must know.
2. **What it does, not how it works.** Experts, caches and VRAM only where they matter (Models, Monitor), and briefly.
3. **No parentheses, no chains of colons, no "e.g.".** An example goes in the placeholder.
4. **Don't repeat what the screen already says:** the label, the value, the coral dot, the model's name.
5. **Warnings: the consequence first, then what to do.** A true warning is shortened, never dropped ("it may not start"
   stays).
6. **Toasts: the title is often enough.** A body only when it adds what the title doesn't say.
7. **Technical detail goes in the tooltip** (or in the docs), not in the text always on screen. Step-by-step guides
   stay, without asides in parentheses.
8. **Plain words:** "apps", not "API clients"; "per chat", not "a chat changes its own".
9. **One tone:** lines under a name are sentences with a full stop; a slider's hint stays a short lowercase fragment
   with none ("0 is off").

For example, "How Qwen4 35B A3B writes new answers. Each model keeps its own." is "How Qwen4 35B A3B answers. Each
model has its own."; "Penalties: none by default (no model has any as a standard). Set one to discourage repeats." is
"Penalties are off by default. Raise one to curb repetition."

Text the model reads (system prompts, chat templates) is not a description: these rules don't apply to it.
