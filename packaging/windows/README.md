# Windows releases

`.github/workflows/windows-release.yml` builds two things on GitHub's Windows runners, with NVIDIA's redistributable
CUDA (`fetch_cuda.py`: nvcc, the runtime and cuBLAS from NVIDIA's archives, no installer, SHA-256 checked).

## Mantissa for Windows: Mantissa-Setup.exe

The app a new user installs: Qwen4-35B-A3B's engine and the image encoder compiled, the setup, the server and the
web page, and a Python of its own. A PC needs only the NVIDIA driver (580 or newer).

* The workflow's `engine` job compiles `mantissa.exe` with `STRATA_PORTABLE=ON` (ggml's CPU code for any AVX2 CPU, the
  AVX-512 kernels picked at run time, the MSVC runtime linked in) for sm_75, 80, 86, 89 and 120 (PTX of 120 for newer
  cards); the `vision` job compiles `mantissa-vision.exe` (llama.cpp's mtmd with ggml-cuda, `tools/vision`) for the same.
* `package_app.py`: the folder `dist/Mantissa`, laid out as a source checkout so `mantissa.py` runs from it unchanged -
  `build/` (the engine, cuBLAS, the CUDA runtime, `MANTISSA-BUILD.json` saying `"prebuilt"`), `build-vision/`,
  `python/` (the embeddable CPython 3.12 with the setup's packages and Textual), `serve/`, `tools/`, `docs/`,
  llama.cpp's `gguf-py`, `START-MANTISSA.bat` (from `START-MANTISSA-APP.bat`), `mantissa_app.py`, `mantissa_window.py`,
  `mantissa.ico` - and the same folder as `Mantissa-Windows-portable.zip` (an artifact of the workflow's run, not in
  the release).  `python/` also has pywebview and pythonnet for the window (pinned in `WINDOW_PACKAGES`; pywebview's
  `proxy_tools` is published only as source, so it is made into a wheel there).
* With `"prebuilt"` in `build/MANTISSA-BUILD.json`, `mantissa.py` (`prebuilt()`) asks for no CUDA toolkit, compiler or
  CMake: it checks that the GPU is one the engine was compiled for and the driver, and never compiles. The rest of the
  setup is the source's own: the context, the model found on the PC or downloaded after asking, the pack, the config,
  Mantissa's window opened when the model is ready.
* `mantissa_app.py`: what the Start menu's "Mantissa" runs. A second start while Mantissa runs only brings its window
  to the front (or opens the page). It sets `MANTISSA_WINDOW` for the server (`--browser`: not) and
  `MANTISSA_START_UNLOADED=1` (unless set): `mantissa.py` starts the most recently used model's server with
  `--start-unloaded` - no engine running, the page opened at once on `#models`, where the model and its engine
  settings are chosen; Load (`/models/load`) or the first request loads it (`Service.standby`: the vision encoder
  with it). A switch from the Models page loads the model chosen; new settings or a new address keep it unloaded
  (the switch note's `unloaded`). The first start after the setup loads the model it set up.
* `mantissa_window.py`: Mantissa's own window. With `MANTISSA_WINDOW`, the server's `--open` (`open_page`,
  serve/server.py) calls its `show()` when the model is ready instead of opening the browser: it starts the window
  with `pythonw.exe` (Microsoft Edge WebView2 through pywebview: the WebView2 Runtime is part of Windows 10 and 11),
  minimizes the console, and stops the server when the person closes the window. A server started again (a model
  switch, new engine settings) finds the window open (`.mantissa-window.json`) and watches it in turn; the window
  shows the console again while no server runs. The page's storage (its settings, the chats) is the folder's
  `webview\`, kept by updates. No WebView2 or a window that fails to start: the page opens in the browser. The
  window's place and size come back; links to other sites open in the browser; downloads ask where to save; the
  right-click menu has the editing commands only. `--self-test` (the workflow's smoke test) shows a page in it on the
  runner and checks it.
* Updates: the page shows a note in the bottom right corner when a release is out (`announceUpdate`, serve/web/server.js).
  Its Update has the server download the release's `Mantissa-Setup.exe` and check it against its `.sha256`
  (`serve/update.py`, `_update_app`), note it in `.mantissa-update.json` and end; `mantissa_app.py` then starts a
  PowerShell with no window that waits for every program of the folder to end, runs the installer with `/VERYSILENT`
  and starts `START-MANTISSA.bat --after-update` (Mantissa's window, which ended with the version before, opens
  again). The release's tag must match `VERSION` (the workflow checks).
* `mantissa.iss`: `Mantissa-Setup.exe` (Inno Setup 6, per-user, no admin) into `%LOCALAPPDATA%\Programs\Mantissa`:
  the Start menu entries (Mantissa, set up again, check this PC, speed test), an optional desktop shortcut, a warning
  when no NVIDIA GPU answers. "Mantissa" and the desktop shortcut carry the window's AppUserModelID
  (`Rccrd12.Mantissa`): the window's taskbar button is theirs, with Mantissa's icon, and pinning it pins them. An update installs over the last one and keeps the configs and the models
  (`Mantissa-data\models` beside the folder); uninstalling asks before deleting the models.
* The installer and the programs are not code-signed (SmartScreen warns once). Signing needs a certificate: the
  workflow would sign `Mantissa-Setup.exe` and the programs in it before the release step.

## Inkling 2 Mini: the prebuilt mantissa-ik2 zip

`.github/workflows/windows-release.yml` builds `mantissa-ik2.exe` on a GitHub Windows runner and packs it with what it
needs, so a tester with an NVIDIA RTX 30 / 40 / 50 (or A100 / L4) and driver 580+ only extracts a zip and
double-clicks `START-MANTISSA-IK2.bat`.

* `fetch_cuda.py`: nvcc, the runtime and cuBLAS from NVIDIA's redistributable archives (no installer), SHA-256 checked.
* `package.py`: the zip - `bin/` (the exe, `cublas64_*.dll`, `cublasLt64_*.dll`; cudart is static), `python/` (the
  embeddable CPython 3.12 with the server's packages), `serve/`, `tools/`, `mantissa.py`, `setup.py`, the starter.
* `mantissa_start.py` + `START-MANTISSA-IK2.bat`: the starter. Checks the GPU (compute 8.0+), the driver (580+), RAM and
  disk; asks before downloading `Inkling-2-Mini-UD-Q4_K_XL.gguf` into `models\`; writes the tokenizer; starts
  `serve/server.py` on `http://127.0.0.1:18000/v1` with the model and the context only (plug and play picks the rest).
  `--model <path>` uses a GGUF already on the PC.
* `mantissa-ik2.iss`: the same folder as a per-user installer (Inno Setup 6, no admin): `%LOCALAPPDATA%\Programs\Inkling 2 Mini`,
  a Start menu entry that runs the starter, an optional desktop shortcut; uninstalling removes the downloaded model too.

## A release

Push a tag `v*` (for example `v1.2.0`: the dashboard's update check reads plain `vX.Y.Z` tags). The workflow builds both, and makes a **draft** release
with `Mantissa-Setup.exe` and its `.sha256` alone (the portable zip and Inkling's zip and installer stay the run's
artifacts); read it and press Publish. Or, without pushing a tag: "Run workflow" on the Actions page with `release_tag` set does the
same (the tag is made at that commit when the draft is published). A pull request that changes these files, or "Run
workflow" with `release_tag` empty, builds the same files as an artifact only.
