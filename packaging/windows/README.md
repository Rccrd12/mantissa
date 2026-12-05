# The prebuilt Windows zip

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

Push a tag `v*` (for example `v1.1.70-win1`). The workflow builds the zip and the `-setup.exe` and makes a **draft** release
with them and their `.sha256`; read it and press Publish. Or, without pushing a tag: "Run workflow" on the Actions page with `release_tag` set does the
same (the tag is made at that commit when the draft is published). A pull request that changes these files, or "Run
workflow" with `release_tag` empty, builds the same files as an artifact only.
