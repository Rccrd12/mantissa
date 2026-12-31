# Mantissa on Windows

Back to the [README](../README.md).

## The app: Mantissa-Setup.exe

The quickest way: **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** from the latest release. It installs Mantissa for your user (into
`%LOCALAPPDATA%\Programs\Mantissa`, no admin) with the engines and the image encoder already compiled for
the RTX 20, 30, 40 and 50 series, and a Python of its own: no CUDA toolkit, Visual Studio, Python or Git to install.
It needs the NVIDIA driver 580 or newer, 4 GB of VRAM or more (6 GB for Qwen4-35B-A3B, 8 GB recommended) and 16 GB of RAM or more (32 GB recommended).

* **Mantissa** in the Start menu runs the same setup and dashboard as `START-MANTISSA.bat` from the source, minus the
  build: the first start checks the PC, asks for the context length, finds the model on the PC or downloads it after
  asking, builds its index, then shows the page in Mantissa's own window (`Mantissa.exe`, built with Tauri on
  Microsoft Edge WebView2, part of Windows 10 and 11), with its icon in the taskbar. The window opens at once; the
  console beside it, minimized, has the engine's log (the first start's setup runs in it, in front).
  Later starts open the window at once with no model loaded, on the Models page: pick the model and its engine
  settings there and press **Load** (or just write: the first message loads it). Nothing uses the GPU until then. Starting it while it's already running brings the window to the front.
  Closing the window stops Mantissa. The page is still a web page: a browser at `http://127.0.0.1:8080/`, or your
  phone, opens it as before, and `START-MANTISSA.bat` run by hand starts Mantissa with the page in the browser
  instead of the window. The window keeps its own settings and chats, so chats written in a browser before stay in
  that browser.
* **Mantissa** is the only entry in the Start menu. In its window, Settings > About > This PC has **Set up again**
  (the model closes and the setup runs in the window: this PC checked again, the model and its context chosen again)
  and **Open folder** (Mantissa's folder in File Explorer). Uninstall it from Windows' Settings > Apps. The speed test
  (`--bench`) and the PC check alone (`--check`) are `START-MANTISSA.bat --bench` and `--check` in a terminal, in
  Mantissa's folder.
* The models go into `Mantissa-data\models` beside the install folder (pick another drive on the installer's folder
  page). A newer `Mantissa-Setup.exe` installs over the old one and keeps them, and the configs; uninstalling asks
  before deleting them.
* **Updates happen in the app.** When a new version is out, a card in the page's top right corner says what changed;
  **Update** downloads it while you keep chatting, then Mantissa closes, installs it silently (no installer
  window, no admin) and opens again by itself, in its window.
* The installer isn't code-signed yet: SmartScreen may show "Windows protected your PC" (**More info**, then
  **Run anyway**).

How it's built: `.github/workflows/windows-release.yml` and [packaging/windows](../packaging/windows/README.md).

## From a terminal, without the window

`Mantissa-Server-Windows.zip`, in the [releases](https://github.com/Rccrd12/mantissa/releases) after 2.2.1, has the same
compiled engines and server without the app's window: for Open WebUI and other clients, scripts, or a launcher of your
own. It needs what the app needs and nothing else to install.

1. Extract the whole zip into a folder that stays there, on an SSD: the setup writes the folder's full path in its
   settings.
2. In a terminal opened in that folder:

   ```powershell
   .\START-MANTISSA.bat --check    # only checks this PC
   .\START-MANTISSA.bat            # the first time it sets up, asking before the download; later it just starts
   ```

   It takes the [options](SETUP.md#options) of `./mantissa.sh`. It opens no browser (`MANTISSA_OPEN=1` does), never waits
   for a key and ends with an exit code. To set up without questions, with the recommended model:
   `.\START-MANTISSA.bat --yes --download-model --no-start`.
3. Clients reach it at `http://127.0.0.1:8080/v1` (OpenAI) or `/v1/messages` (Anthropic). The page with the chat, the
   monitor and the models is still at `http://127.0.0.1:8080/`.

- **Open WebUI:** in its admin settings, under Connections, add an OpenAI-compatible connection to
  `http://127.0.0.1:8080/v1`, or `http://host.docker.internal:8080/v1` when Open WebUI runs in Docker. Installed with pip,
  Open WebUI uses port 8080 too: start one of the two on another port with `--port`.
- **A launcher of your own:** run Python directly, with full paths. Ending that process ends the server and the engine too,
  while ending `START-MANTISSA.bat`'s `cmd.exe` alone leaves them running.

  ```powershell
  python\python.exe mantissa.py --config mantissa-qwen4-35b.json --plain --yes --port 8080
  ```

  `mantissa-<model>.json` is the file the setup wrote for that model.
- **Updating:** stop Mantissa and extract the new zip over the folder. The models, in `Mantissa-data\models` beside it, and
  the settings stay.

## From the source

The same installer sets Mantissa up natively on Windows 10/11 (64-bit), and the engine and the image encoder
compile there with Visual Studio 2022 and CUDA 12.8 (CUDA 13 works for RTX 20 and newer). Qwen4-35B-A3B and
Inkling 2 Mini are run every day on Windows 11 with an 8 GB RTX 5070 Laptop. Tell us how it runs on yours.

1. Install once:
   - The NVIDIA driver and [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive).
     CUDA 13 also works for RTX 20 and newer; V100 needs CUDA 12.x. The CUDA version shown by `nvidia-smi` is the
     driver's capability, not proof that the toolkit (`nvcc`) is installed.
   - [Visual Studio **2022** Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe), with
     **Desktop development with C++**, **MSVC v143 - VS 2022 C++ x64/x86 build tools** and a **Windows 10 or 11 SDK**.
     The full Visual Studio IDE is optional. **VS 2026 Build Tools work too with CUDA 13.2 or newer** - which
     Visual Studio a CUDA release supports is in its installation guide ([13.2 onward list VS 2026's MSVC 195x](
     https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html), 13.1 and every 12.x stop
     at VS 2022); with a CUDA 12.x toolkit, 2026 alone does not satisfy the installer's check;
     2022 can be installed alongside it.
   - **64-bit Python 3.10+**, for example `winget install -e --id Python.Python.3.12 --scope user`.
   - [Git for Windows](https://git-scm.com/download/win) to clone and update the repository, or download and extract
     its source zip instead.
2. Open a **new PowerShell or Command Prompt** after installing the prerequisites. Clone the repository (or open
   the extracted folder), then check the PC:

   ```powershell
   git clone https://github.com/Rccrd12/mantissa.git
   cd mantissa
   .\START-MANTISSA.bat --check
   ```

   `--check` reports the GPUs, toolkit, compiler, RAM and page file without downloading the model or building the
   engine. Mantissa finds Visual Studio's compiler environment itself; a Developer Command Prompt is not needed.
3. Start the setup, putting the model on an NVMe SSD with enough [free space](MODELS.md#qwen4-35b-a3b) for the model (27.1 GB on a GPU under 10 GB, up to 38.5 GB for the largest quant).
   Change the drive and folder to suit your PC:

   ```powershell
   .\START-MANTISSA.bat --setup --models-dir "D:\Mantissa-models"
   ```

   Choose the model and context when asked. The launcher creates its own `.venv`; setup installs its Python
   packages, CMake and Ninja there, builds the engine, and asks before downloading the model. Later, run
   `.\START-MANTISSA.bat` (or double-click it) to start the installed model, then open `http://127.0.0.1:8080`.
   All `./mantissa.sh` options also work here; PowerShell needs the leading `.\`. Add `--plain` for plain-text setup.

- **Check the page-file size, even with "System managed" enabled.** Windows' GPU allocations and Mantissa's pinned
  RAM tier consume commit capacity (RAM + page file). A small page file can keep the RAM tier below the free RAM
  available, leaving more experts on the SSD. `--check` recommends roughly the selected GPUs' total VRAM plus
  9 GB of page-file capacity (about 57 GB for a 48 GB card). If it warns, set a custom size at least as large as it
  recommends, with enough free disk space: System > About > Advanced system settings > Performance > Settings >
  Advanced > Virtual memory. Restart Windows after changing it. "System managed" can remain too small on a
  large-RAM PC.
- **A GPU filled to the brim pages instead of failing.** Windows' driver moves GPU memory to system RAM when the card
  runs out, and decode then falls to a few tokens per second. The expert pool checks the free VRAM again once it is
  written (`--expert-cache auto`, the default), and the engine log says at start how much is free on each GPU
  (`LOW` below 256 MiB). If it warns, or
  answers slow down after the first one, add `"--vram-reserve-mib", "1500"` (say) to the config's `"args"`, or set up
  again with `--vram-reserve-mib 1500` ([Qwen4's settings](SETTINGS.md#qwen4-35b-a3b)).
- With several CUDA toolkits installed, setup chooses the newest compatible one. To select one explicitly, add
  `--nvcc "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"` to the setup command.
- After setup, `.\START-MANTISSA.bat --calibrate --no-start` measures whether the MTP drafter makes answers faster on
  your PC (stop a running server first). See [Tuning](SETTINGS.md) for the other settings, and `--bench` / `--report`
  ([SETUP.md](SETUP.md#options)) when something goes wrong.
- Not WSL2: WSL2's GPU driver pins only about 1 GB of RAM, and Mantissa pins tens of GB. Run
  `START-MANTISSA.bat` in Windows itself.
- A Tesla V100 runs Qwen4 too, built with CUDA 12.x; Inkling needs an RTX 30 / A100 or newer.
