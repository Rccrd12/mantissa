# How the README's GIF is recorded

The take in `docs/media/mantissa-demo.gif` was made this way, on the laptop the README measures: commit `9699031` (2026-12-09, main b67bdb1, Drafting Auto, 110.7 tok/s), and again on 2026-12-12 with main 86d36706 and DFlash 2, the setup's default: 114 tok/s on the page while writing, 118-128 tok/s for the same prompt through the API without the browser (temperature 1.0 and 0, 3 answers each, 69-74% of the drafts kept); the CPU package under 60 C at the start and 66 C (median) during the take. A first try that day with the capture at full priority and no warm-up showed 37-40 tok/s cold and 76-83 warm.

**Server.** `serve/server.py` with the app's Python and the engine built from the same commit, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, a 64K context, NVFP4 KV, the app's drafting setting. The page's own sampling: temperature 1.0, top_p 0.95, top_k 20, Thinking Off chosen in the page before recording. One answer to the same prompt through the API just before the take warms the server; both speeds are read from `/metrics` and the server's log, not from the page.

**Prompt.** `Write a Python script that reads expenses.csv and prints the total spent per category, with type hints and unit tests.`

**Capture** (`record.js`). Edge headless on the same laptop through `playwright-core` (`channel: 'msedge'`), a CDP screencast in PNG. Viewport 1280x800 at `deviceScaleFactor: 1.5` plus `--force-device-scale-factor=1.5` for 1920x1200 frames, `--lang=en-US`. `everyNthFrame: 4` (about 14 fps) with node and Edge at BelowNormal priority: at the full frame rate the capture took the CPU the engine needs and the answer fell to 58 tok/s. `--write-s 11 --monitor-s 8`. Before recording, the GPU at 0 MiB and no other VM running.

**Typing.** `record.js` types at a person's pace, about 9 s. The screencast keeps one frame every four characters, so `synth_typing.py` (with `typing_metrics.py`) draws the characters in between from the next real frame: it covers the extra characters with the background (42,43,48) and moves the caret. Character positions come from the same page rendered with a mock engine (`typemock.js`, which writes `mock/lines.json` and `mock/p118.png`). The line bands (y 482–519 and 519–556) and the textarea (x 620–1745) hold for the start page's composer at 1920x1200, and the prompt is written in `synth_typing.py`: with another prompt or layout, run `typemock.js` again and check the bands.

**Assembly.** `python3 synth_typing.py FRAMES mock OUT`, then `python3 concat.py OUT` (the ffmpeg concat list with each frame's real duration from `frames.json`), then

    ffmpeg -f concat -safe 0 -i list.txt -vf "split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" -fps_mode vfr out.gif

Variable frame rate, real times, no `fps=12.5`.
