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
  llama.cpp's `gguf-py`, `Mantissa.exe` (the app's window, `--app`), `START-MANTISSA.bat` (from
  `START-MANTISSA-APP.bat`), `mantissa_app.py`, `mantissa.ico` - and the same folder as `Mantissa-Windows-portable.zip`
  (an artifact of the workflow's run, not in the release).
* `sandbox/`: `mantissa-sandbox.exe`, the Windows sandbox for the commands a model will run (taken from Lumo's
  `sandbox.rs`): one command with cmd.exe in an AppContainer, the chat's folder only, no internet unless the request
  allows it, none of the server's variables but where Windows and the programs are, a time, memory and process limit,
  and a job that ends everything it started. `serve/sandbox.py` asks it (`check`, `run` with a JSON request on stdin);
  `package_app.py --sandbox` puts it in `build/`. `.github/workflows/sandbox.yml` runs its tests and `smoke.py`, which
  checks on a real Windows what a command can't do.
* With `"prebuilt"` in `build/MANTISSA-BUILD.json`, `mantissa.py` (`prebuilt()`) asks for no CUDA toolkit, compiler or
  CMake: it checks that the GPU is one the engine was compiled for and the driver, and never compiles. The rest of the
  setup is the source's own: the context, the model found on the PC or downloaded after asking, the pack, the config.
* `app/`: `Mantissa.exe`, the app's window - Tauri 2 on Microsoft Edge WebView2 (the WebView2 Runtime is part of
  Windows 10 and 11); the workflow builds it with `cargo build --release --locked`. The Start menu's
  "Mantissa" runs it. Its window opens at once on its own page (`app/splash/`, embedded in the exe) and it runs
  `START-MANTISSA.bat` with no window (`CREATE_NO_WINDOW`: a console nobody sees, which Python, the engine, pip and
  curl share, so none of them opens one; its output in `mantissa-output.log`, the start before's in
  `mantissa-output.prev.log`), with `MANTISSA_APP=1`, `MANTISSA_APP_TOKEN` (a secret of this start),
  `MANTISSA_APP_READY` (`.mantissa-app-ready.json`) and `MANTISSA_OPEN=0`. The server writes its address to that note
  once it listens (`app_note`, serve/server.py) and `{"state": "restarting"}` while it starts again (a model switch,
  new settings, an update); the window then shows its page, again only when the address changes (the page reloads
  itself after a restart). The first start's setup runs in the window: `mantissa.py` serves its page
  (`tools/setup_web.py`, `tools/setup_page/`: the steps, every choice on one card with Install - `mantissa.py`'s
  `window_choices` - what runs now with its progress, each step's checks; the commands, licenses and output only in `mantissa-setup.log`) on 127.0.0.1 and writes its address to the note with `{"state": "setup"}`;
  once the setup is done the page says the model loads until the server's page replaces it. A failure stays on the
  setup's page with Try again (exit 77: the app starts the setup again) and the log. Mantissa stopping with an error
  any other time (`setup.fail` leaves `{"state": "failed"}` in the note, or an exit code) puts the splash back with
  why, the end of `mantissa-output.log`, Try again and Open the log. Closing the window sends `POST /api/app/quit`
  with the secret (only from this PC; the server - or the setup - stops as on Ctrl+C) and the app ends with Mantissa;
  while the model loads before the server listens Mantissa is ended at once (`taskkill /T`). With Settings > Connect
  your tools' Keep running in the background on (`.mantissa-app-options.json`, `{"background": true}`, written by the
  server's `POST /api/app/background`) closing the window once the server's page shows only hides it: Mantissa keeps
  serving phones and apps, and an icon by the clock (Tauri's `tray-icon`) opens the window again or quits Mantissa.
  Start with Windows (`POST /api/app/autostart`) writes `"<Mantissa.exe>" --background` to HKCU's Run key (removed on
  uninstall): the window starts hidden, with that icon. Mantissa.exe tells the server it can hide
  (`MANTISSA_APP_BACKGROUND=1`, and where it is in `MANTISSA_APP_EXE`); an older one leaves the switch off. A second start brings the window to the front (tauri-plugin-single-instance; while it
  stops, Mantissa starts again after). Links to other sites open in the browser; the window's title is the page's;
  its place and size come back (`.mantissa-window.json`); the page's notifications (Settings > Chat defaults > Tell me when
  an answer is ready) are allowed in WebView2's profile at every start, over a Block saved before, since the window has no
  address bar to undo one from; the page's storage (its settings, the chats) is WebView2's
  in `%LOCALAPPDATA%\com.rccrd12.mantissa`, removed on uninstall. `Mantissa.exe --self-test <url>` (the workflow)
  shows a page, checks its storage and that its notifications are allowed; the workflow also runs the app end to end with the server's mock engine. Built in a checkout it runs the checkout's
  `START-MANTISSA.bat` (it looks in the folders above it). `Mantissa.exe --start <script>` runs that script in place of `START-MANTISSA.bat` (a checkout's `START-UI-DEV.bat`: the app with
  the mock engine; `--start START-UI-DEV.bat --setup` first shows the setup's page with a made-up setup). Other arguments go to `START-MANTISSA.bat` (`Mantissa.exe --setup` starts with the
  setup). Its version
  (`app/Cargo.toml`, `app/tauri.conf.json`) is `VERSION`'s (serve/test_app.py checks it).
* `mantissa_app.py`: what `START-MANTISSA.bat` runs. A second start while Mantissa runs exits 78 for `Mantissa.exe`
  (it starts once the other has ended), or opens the page in the browser when run by hand. It sets
  `MANTISSA_START_UNLOADED=1` (unless set): `mantissa.py` starts the most recently used model's server with
  `--start-unloaded` - no engine running, the page shown at once on `#models`, where the model and its engine
  settings are chosen; Load (`/models/load`) or the first request loads it (`Service.standby`: the vision encoder
  with it). A switch from the Models page loads the model chosen; new settings or a new address keep it unloaded
  (the switch note's `unloaded`). The first start after the setup loads the model it set up. Run by hand
  (`START-MANTISSA.bat`), the page opens in the browser as before. `START-MANTISSA.bat` waits for a key after a
  failure, but not after 75 (an update) or 78.
* Updates: the page shows a card in its top right corner when a release is out (`announceUpdate`, serve/web/update-card.js).
  Its Update has the server download the release's `Mantissa-Setup.exe` and check it against its `.sha256`
  (`serve/update.py`, `_update_app`), note it in `.mantissa-update.json` and end; `mantissa_app.py` then starts a
  PowerShell with no window that waits for every program of the folder to end, runs the installer with `/VERYSILENT`
  and opens `Mantissa.exe` again (which ended too: `mantissa_app.py` exits 75 for it; run by hand,
  `START-MANTISSA.bat --after-update`). The release's tag must match `VERSION` (the workflow checks).
* `mantissa.iss`: `Mantissa-Setup.exe` (Inno Setup 6, per-user, no admin) into `%LOCALAPPDATA%\Programs\Mantissa`:
  one Start menu entry, Mantissa (setting up again and opening its folder are in its window, Settings > About: the
  server's `/api/app/setup` and `/api/app/folder`; the uninstall is in Windows' Settings > Apps; an update removes the
  Start menu folder of the releases before 2.0.0), an optional desktop shortcut, a warning when no NVIDIA GPU answers.
  Both run `Mantissa.exe` and carry its AppUserModelID (`Rccrd12.Mantissa`): the window's taskbar button is
  theirs, with Mantissa's icon, and pinning it pins them. An update installs over the last one and keeps the configs and the models
  (`Mantissa-data\models` beside the folder); uninstalling asks before deleting the models.
* The installer and the programs are not code-signed (SmartScreen warns once). Signing needs a certificate: the
  workflow would sign `Mantissa-Setup.exe` and the programs in it before the release step.

## Without the window: Mantissa-Server-Windows.zip

The app's folder for a terminal or another program ([docs/WINDOWS.md](../../docs/WINDOWS.md#from-a-terminal-without-the-window)),
made from `dist/Mantissa` by `package_app.py --server-zip`.

* **What differs:** no `Mantissa.exe`, `mantissa_app.py` or `mantissa.ico`; `START-MANTISSA.bat` is
  `START-MANTISSA-SERVER.bat`, which runs `mantissa.py` with the options given, waits for no key and passes its exit code
  on; a `README-WINDOWS.txt` of its own.
* **`"package": "server"`** in `build/MANTISSA-BUILD.json`: a start opens no browser and the messages name the command to
  set up again (`mantissa.py`'s `server_zip()`), and the page gives the steps to update by hand (`serve/update.py`): the
  installer would put the app in its place.
* **`smoke_server.py <folder>`** (the workflow, on the zip extracted into a folder with a space in its name): the engine
  starts with nothing but the folder, `--help` and `--check` end by themselves with their input left open, and a stand-in
  model answers on `/v1`, whole and streamed, then ends with the program that started it.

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
with `Mantissa-Setup.exe`, `Mantissa-Server-Windows.zip` and their `.sha256` alone (the portable zip and Inkling's zip and installer stay the run's
artifacts); read it and press Publish. Or, without pushing a tag: "Run workflow" on the Actions page with `release_tag` set does the
same (the tag is made at that commit when the draft is published). A pull request that changes these files, or "Run
workflow" with `release_tag` empty, builds the same files as an artifact only.
