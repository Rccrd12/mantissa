# How the README's GIF is recorded

The take in `docs/media/mantissa-demo.gif` (2026-12-18, Mantissa 2.1.0, take 7 of that day) was recorded with
`record-agent.js` on the laptop the README measures, against the app as Riccardo runs it (port 8080), Qwen4-35B-A3B
GSQ-RCO IQ3_XXS, the app's default settings, Thinking Off, the chat's permissions Ask. The engine was idle before the
take and no other chat ran during it; node and Edge at BelowNormal priority.

**Prompt.** `Make expenses.csv with a month of sample expenses and a Python script that writes chart.html: a dark SVG
chart with a tall vertical bar per category filling the window, data as JSON. Run it.` The model planned, wrote the two
files (2,382 tokens at 101 tok/s), ran the script in the sandbox with no card (an offline command in Ask), checked it,
and the page opened by itself in the Preview; the page showed 94 tok/s for the whole answer, 66% of the drafts kept.

**What went wrong before it.** A scene with `pip install matplotlib` hit a sandbox bug (pip couldn't read the wheel it
had downloaded) and is not usable until that is fixed; it would also show the only Allow card a command in Ask gets. The
model also wrote a page that fetched its data from the wrong folder, one with Python tuples in its JavaScript, and one
with bars a few pixels wide: the prompt asks for JSON and tall bars for that reason.

**Capture** (`record-agent.js`). As below, a CDP screencast at 1920x1200, but every frame is kept while the prompt is
typed (each keystroke waits for its frame, nothing else runs then), so `synth_typing.py` isn't needed; once the prompt is
sent the screencast keeps one frame in four. The script waits for the answer, clicks Allow on any command card, and
holds the Preview for 7 s (it opens the page the script made when the Preview didn't open by itself).

**Assembly.** `python3 concat.py OUT`, then the ffmpeg line at the end of this file.

## The take before 2.1 (`record.js`, 2026-12-09 and 12)

The README's earlier take was made this way, on the laptop the README measures: commit `9699031` (2026-12-09, main b67bdb1, Drafting Auto, 110.7 tok/s), and again on 2026-12-12 with main 86d36706 and DFlash 2, the setup's default: 114 tok/s on the page while writing, 118-128 tok/s for the same prompt through the API without the browser (temperature 1.0 and 0, 3 answers each, 69-74% of the drafts kept); the CPU package under 60 C at the start and 66 C (median) during the take. A first try that day with the capture at full priority and no warm-up showed 37-40 tok/s cold and 76-83 warm.

**Server.** `serve/server.py` with the app's Python and the engine built from the same commit, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, a 64K context, NVFP4 KV, the app's drafting setting. The page's own sampling: temperature 1.0, top_p 0.95, top_k 20, Thinking Off chosen in the page before recording. One answer to the same prompt through the API just before the take warms the server; both speeds are read from `/metrics` and the server's log, not from the page.

**Prompt.** `Write a Python script that reads expenses.csv and prints the total spent per category, with type hints and unit tests.`

**Capture** (`record.js`). Edge headless on the same laptop through `playwright-core` (`channel: 'msedge'`), a CDP screencast in PNG. Viewport 1280x800 at `deviceScaleFactor: 1.5` plus `--force-device-scale-factor=1.5` for 1920x1200 frames, `--lang=en-US`. `everyNthFrame: 4` (about 14 fps) with node and Edge at BelowNormal priority: at the full frame rate the capture took the CPU the engine needs and the answer fell to 58 tok/s. `--write-s 11 --monitor-s 8`. Before recording, the GPU at 0 MiB and no other VM running.

**Typing.** `record.js` types at a person's pace, about 9 s. The screencast keeps one frame every four characters, so `synth_typing.py` (with `typing_metrics.py`) draws the characters in between from the next real frame: it covers the extra characters with the background (42,43,48) and moves the caret. Character positions come from the same page rendered with a mock engine (`typemock.js`, which writes `mock/lines.json` and `mock/p118.png`). The line bands (y 482–519 and 519–556) and the textarea (x 620–1745) hold for the start page's composer at 1920x1200, and the prompt is written in `synth_typing.py`: with another prompt or layout, run `typemock.js` again and check the bands.

**Assembly.** `python3 synth_typing.py FRAMES mock OUT`, then `python3 concat.py OUT` (the ffmpeg concat list with each frame's real duration from `frames.json`), then

    ffmpeg -f concat -safe 0 -i list.txt -vf "split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" -fps_mode vfr out.gif

Variable frame rate, real times, no `fps=12.5`.
