# Contributing

Reports and pull requests are welcome. These are what helps most.

## A speed report or a new machine

Open an issue with:

- **`./mantissa.sh --bench`** (the server stopped) **then `./mantissa.sh --report`**, and attach `mantissa-report.txt`. Windows:
  `START-MANTISSA.bat --bench` / `--report`. The report includes the bench results.
- **A build from source without the installer** is fine too. Send the same things by hand:
  - the exact engine command and environment;
  - GPUs (model, VRAM, PCIe generation and width as `nvidia-smi` shows them), CPU, RAM, disk;
  - model, its quant (the exact file, e.g. GSQ-RCO IQ3_XXS) and context length;
  - the engine log's start lines (what it chose for the expert cache, the CPU lane and the KV cache).

  Measure the way `--bench` does: three questions of 256 tokens, greedy, thinking off, one short warm-up first;
  prefill (reading the prompt) at 2048 and 8192 tokens. For Inkling 2 Mini, the method of
  [docs/INKLING2-MINI.md](docs/INKLING2-MINI.md) gives numbers comparable with the README's.
- **Several conversations at once** (agents): `--bench` measures one request at a time. Add runs of
  `tools/agent_bench.py` against your running server ([docs/AGENT_BENCH.md](docs/AGENT_BENCH.md)): a scripted agent
  workload, the same requests every run, with per-request decode, read speeds and latencies.

Name your version (`VERSION`, or the commit). Say what you measured and what you didn't.

Every tok/s figure names its quant beside it: in the sentence, the table's header or row, the chart's title or row
("Qwen4-35B-A3B GSQ-RCO IQ3_XXS: 70 tok/s"). Two speeds on different quants are not comparable, and a speed without its
quant says nothing.

## A bug

Run `./mantissa.sh --report` right after the failure and attach `mantissa-report.txt`. If the engine stopped, add the end
of its log (the `.log` next to your config).

## A pull request

- **Base it on `main`** and keep it to one topic.
- **Measure before and after** on your hardware, same harness, and put the numbers in the description. If the output
  changes (it can: which expert runs on the CPU or the GPU changes the last bits), say so.
- **New settings** are off or at today's behaviour by default unless measured better, with a row in
  [docs/SETTINGS.md](docs/SETTINGS.md).
- **Text in the app** (a setting's description, a tooltip, a toast) is short and plain: the rules are in
  [CLAUDE.md](CLAUDE.md), under Writing the app's text.
- **NVIDIA (CUDA) only.** The engines target NVIDIA GPUs: Qwen4 from Volta, Inkling from Ampere.
- **Every push and pull request runs the checks** (GitHub Actions, `.github/workflows/tests.yml`), with no GPU needed:
  the server tests, and the installer and tools tests. A pull request is merged only when they pass.
- **Before merging, we build the engines** and check on a GPU that both models give the same tokens as before (greedy)
  and decode and read prompts at least as fast.
- **Trying the work in progress on Windows:** the branch `test` is main with every open pull request merged in
  (`.github/workflows/test-branch.yml`). In an installed Mantissa for Windows, `tools/sync_test_branch.py` takes its
  page, server and setup files, and `--revert` puts the release's back. A change to the engine needs a build:
  windows-release's "Run workflow" with `prs` set to `all` or to the pull requests' numbers.
- **Areas where help is welcome:**
  - decode speed on 8 to 16 GB cards;
  - Windows with NVIDIA GPUs;
  - speed reports from cards we have not measured;
  - docs.

Every merged change ships in a release (`CHANGELOG.md`), with credit.
