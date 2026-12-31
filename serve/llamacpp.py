"""Mantissa's second engine, llama.cpp: its llama-server run beside this server, on this PC's loopback only.

Mantissa's own engines take token ids on a pipe and send token ids back; llama.cpp's server takes a chat and sends the
answer's parts (reasoning, text, tool calls), its own chat template and tool-call reader for every model it runs.  So
here is the engine (LlamaEngine: start, load, stop, and one streamed chat), and stand-ins for the tokenizer and the
template that ask it; Service's part - the queue, the figures, the events - is server.py's LlamaService.  Which release
runs is tools/llamacpp.py's."""
import base64
import http.client
import json
import math
import os
import queue
import re
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import cpu_limit  # noqa: E402  (tools/) the CPUs a container leaves this process

FIT_TARGET_MIB = 256      # the VRAM left free beside the image encoder's own, or a drafter's (LlamaEngine.command)
CACHE_RAM_MIB = 2048                    # the RAM kept for earlier chats' prompts, so going back to one is not read again
CPU_WEIGHTS = "--cpu-weights"           # Mantissa's own flag: every layer on the GPU but this many MiB of weights (on_cpu)
TUNED = (CPU_WEIGHTS, "--fit-target", "--ubatch-size")   # what a tuning sets that takes VRAM (LlamaEngine.restart)
DRAFTER, DRAFT_UBATCH = "--spec-draft-model", "--spec-draft-n-ubatch"
DRAFTING = ("--spec-type", "--spec-draft-n-max", DRAFTER)
DRAFT_UBATCH_TOKENS = 64                # the prompt's tokens a DFlash drafter reads at once
BATCH_TOKENS = 512                      # ... and the model's layers kept for it to read (llama.cpp's own: 2048)
# the types a CPU computes at the most bytes a second: no codebook to look up
QUICK_ON_CPU = {"Q2_0", "Q2_K", "Q3_K", "IQ4_XS", "Q4_K", "Q4_0", "Q5_K", "Q6_K", "Q8_0"}
OVERFLOW = "exceed_context_size_error"


class Refused(ValueError):
    """llama.cpp's answer to a request it does not take: its words, its error type and status."""

    def __init__(self, message: str, kind: str = "", status: int = 400, tokens: int | None = None):
        super().__init__(message)
        self.kind, self.status, self.tokens = kind, status, tokens


class Gone(RuntimeError):
    """llama.cpp ended, or stopped answering, in the middle of a request."""


def refusal(status: int, body) -> Refused:
    if isinstance(body, bytes):
        try:
            body = json.loads(body.decode("utf-8", "replace"))
        except ValueError:
            body = {}
    err = body.get("error") if isinstance(body, dict) else None
    err = err if isinstance(err, dict) else {"message": str(err or f"llama.cpp answered {status}")}
    n = err.get("n_prompt_tokens")
    return Refused(str(err.get("message") or f"llama.cpp answered {status}"), str(err.get("type") or ""),
                   int(err.get("code") or status) if str(err.get("code") or status).isdigit() else status,
                   n if isinstance(n, int) else None)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def flag(args: list, name: str) -> str | None:
    return str(args[args.index(name) + 1]) if name in args[:-1] else None


def on_cpu(model: str, mib: int) -> str | None:
    """llama.cpp's --override-tensor for a dense model that is larger than the VRAM: `mib` MiB of its weights computed by
    the CPU, all the rest by the GPU.  First the output head, then the feed-forward matrices, those a CPU is quickest at
    first: a layer moved whole takes its attention and its cache along, which the GPU computes much faster.  None: a
    model with experts, whose place llama.cpp chooses well itself, or a file that can't be read."""
    from gguf_inspect import shard_names
    from gguf_reader import GGUFFile
    found = []
    try:
        for shard in shard_names(str(model)):
            f = GGUFFile(Path(shard))
            ends = {t.offset: 0 for t in f.tensors}
            for a, b in zip(sorted(ends), [*sorted(ends)[1:], os.path.getsize(shard) - f.data_start]):
                ends[a] = b - a
            for t in f.tensors:
                if "_exps" in t.name:
                    return None
                m = re.fullmatch(r"(?:blk\.(\d+)\.(ffn_(?:gate|up|down))|output)\.weight", t.name)
                if m:
                    size = ends[t.offset]
                    found.append((bool(m[1]), t.type_name not in QUICK_ON_CPU, -size / t.elements, int(m[1] or 0), m[2], size))
    except (OSError, ValueError, KeyError, struct.error):
        return None
    left, layers, out = mib * 2**20, {}, []
    for layered, slow, _, layer, part, size in sorted(found):
        if left <= 0:
            break
        if layered:
            layers.setdefault(part, []).append(layer)
        elif slow:
            continue
        else:
            out.append(r"^output\.weight=CPU")
        left -= size
    if left > 0:                                        # (more than the feed-forward matrices: whole layers, then)
        return None
    return ",".join(out + [rf"blk\.({'|'.join(map(str, sorted(v)))})\.{p}\.weight=CPU" for p, v in sorted(layers.items())])


def draft_batch(args: list) -> int:
    """The tokens of a prompt handed to the model at once beside a DFlash drafter: what it reads at once, at least."""
    return max(BATCH_TOKENS, int(flag(args, "--ubatch-size") or 0))


def drafter_mib(args: list) -> int:
    """The MiB of VRAM a DFlash drafter takes: its weights, its cache and the model's layers it reads.  llama.cpp leaves it
    out when it fits the model to the VRAM ("failed to measure the memory of the extra model, fitting without it").
    0: no drafter, or one llama.cpp counts."""
    from gguf_reader import GGUFFile
    path = flag(args, DRAFTER)
    try:
        md, size = GGUFFile(Path(path)).metadata, os.path.getsize(path)
        if md.get("general.architecture") != "dflash":
            return 0
        layers, width, heads = (md[f"dflash.{k}"] for k in ("block_count", "embedding_length", "attention.head_count_kv"))
        cell = 2 * heads * (md["dflash.attention.key_length"] + md["dflash.attention.value_length"])
        cells = int(flag(args, "--max-context") or 0) or md["dflash.context_length"]
        near = min(cells, md.get("dflash.attention.sliding_window", 0) + int(flag(args, DRAFT_UBATCH) or DRAFT_UBATCH_TOKENS) + 255)
        slides = md.get("dflash.attention.sliding_window_pattern") or [False] * layers
        read = 4 * len(md["dflash.target_layers"]) * width * min(cells, int(flag(args, "--batch-size") or draft_batch(args)))
        return math.ceil((size + cell * sum(near if s else cells for s in slides) + read) / 2**20)
    except (OSError, TypeError, ValueError, KeyError, struct.error):
        return 0


class LlamaEngine:
    """One llama-server process with the model loaded.  The config's arguments are Mantissa's (--model,
    --max-context); any other goes to llama-server as it is."""
    kind = "llama.cpp"

    # what server.py sets, its own process bookkeeping: how a program is started, its log opened, its GPU memory awaited
    popen = staticmethod(subprocess.Popen)
    open_log = staticmethod(lambda path: open(path, "a", encoding="utf-8"))
    gpu_release = staticmethod(lambda pid: None)

    def __init__(self, exe: str, args: list, cwd: str | None = None, log: str | None = None, env: dict | None = None,
                 start: bool = True):
        self.spawn = (exe, [str(a) for a in args], cwd, log, env)
        self.model_path = flag(self.spawn[1], "--model") or ""
        self.log_path = log
        self.proc = None
        self.ended, self.end_reason = True, ""
        self.lenient = True                             # (False: a tuning measures the settings it gives, or none)
        ctx = flag(self.spawn[1], "--max-context") or ""
        self.max_context = int(ctx) if ctx.isdigit() else 0
        self.pictures = bool(flag(self.spawn[1], "--mmproj"))   # (the model's image encoder: llama.cpp runs it itself)
        self.multi, self.can_stop, self.can_pause = 0, True, False
        self.last, self.vram = {}, []
        self.progress = self.prefill_tok_s_mean = None
        self.load_s, self.t0 = None, time.time()
        self.chat_template, self.caps, self.props_loaded = "", {}, False
        self.port, self.key = 0, ""
        self.info = {"engine_kind": self.kind, "version": self._version(), "logit_bias": 1, "logprobs": 20}
        if start:
            self.restart()

    def _version(self) -> str | None:
        try:
            b = json.loads((Path(self.spawn[0]).parent / "BUILD.json").read_text(encoding="utf-8"))
            return b.get("version") or b.get("tag")
        except (OSError, ValueError, AttributeError):
            return None

    # -------------------------------------------------------------------------------------------- the process
    def command(self) -> list:
        """llama-server's command: the defaults are llama.cpp's own but one, the VRAM it keeps free (it fits the model's layers to the free VRAM and
        keeps the rest on the CPU), one chat at a time, no page of its own, nothing downloaded."""
        exe, args, *_ = self.spawn
        rest, i = [], 0
        while i < len(args):
            if args[i] in ("--model", "--max-context"):
                i += 2
                continue
            rest.append(args[i])
            i += 1
        if CPU_WEIGHTS in rest[:-1]:
            i = rest.index(CPU_WEIGHTS)
            place = on_cpu(self.model_path, int(rest[i + 1]))
            rest[i:i + 2] = ["--fit", "off", "--gpu-layers", "all", "--override-tensor", place] if place else []
        ctx = flag(args, "--max-context")
        # llama.cpp keeps 1 GiB of the VRAM free, and with an image encoder its largest use on top: with both, 5 of
        # Qwen3.5-9B's 33 layers stayed on the CPU of an 8 GB card that holds them all (30 tok/s for 58), and the least
        # free at any moment was 968 MiB. The encoder's part is margin enough: 256 MiB beside it.
        # A DFlash drafter is kept room for too: without it Qwen3.5-9B and its drafter ran out of memory at the first answer
        # on 8 GB. Its compute buffer has a row of the vocabulary for each token it reads at once, 500 MiB at llama.cpp's
        # 512; with 64 it shares the model's. The layers it reads are kept for a whole batch, 256 MiB at llama.cpp's 2048:
        # with 512 that model is whole on the GPU (154 tok/s for 100), and reads a prompt as fast.
        extra = drafter_mib(args)
        if extra and DRAFT_UBATCH not in rest:
            rest += [DRAFT_UBATCH, str(DRAFT_UBATCH_TOKENS)]
        if extra and "--batch-size" not in rest:
            rest += ["--batch-size", str(draft_batch(args))]
        if (extra or "--mmproj" in rest) and not {"--fit", "-fit", "-fitt"} & set(rest):
            i = rest.index("--fit-target") if "--fit-target" in rest else len(rest)
            keep = flag(rest, "--fit-target") or str(FIT_TARGET_MIB)
            rest[i:i + 2] = ["--fit-target", str(int(keep) + extra) if keep.isdigit() else keep]
        # (llama.cpp's own count is the computer's cores, in a container with fewer CPUs too)
        most = cpu_limit.threads()
        if most and not {"--threads", "-t"} & set(rest):
            rest += ["--threads", str(most)]
        return [exe, "--model", self.model_path, *(["--ctx-size", ctx] if ctx else []), "--parallel", "1",
                "--host", "127.0.0.1", "--port", str(self.port), "--jinja", "--no-ui", "--offline",
                "--cache-ram", str(CACHE_RAM_MIB), *rest]

    def restart(self):
        """Start llama-server and wait until the model is loaded; RuntimeError, with its last words, when it ends first.
        An image encoder it cannot load does not keep the model from running: it starts without, text only.  Nor do the
        settings of a tuning (TUNED), measured with more VRAM free than now: out of memory, it starts without them.  Nor
        does a drafter that does not go with the model, or with this llama.cpp: it starts without drafting."""
        if self.proc is not None and self.proc.poll() not in (None, 0) and self._out_of_memory():
            self._untuned() or self._undrafted()
        try:
            self._start()
        except RuntimeError:
            if self._out_of_memory() and self._untuned() or self._undrafted():
                return self.restart()
            if not self.pictures or not re.search(r"mmproj|mtmd|clip|projector", self._log_tail(), re.I):
                raise
            print("[mantissa] images: llama.cpp could not load the image encoder - the model reads text only", flush=True)
            exe, args, *more = self.spawn
            i = args.index("--mmproj")
            self.spawn, self.pictures = (exe, args[:i] + args[i + 2:], *more), False
            self._start()

    def _out_of_memory(self) -> bool:
        return bool(re.search(r"out of memory|unable to allocate|failed to allocate", self._log_tail(), re.I))

    def _without(self, options: tuple, why: str) -> bool:
        """These options left out until Mantissa starts again; False: there were none."""
        exe, args, *more = self.spawn
        kept, i = list(args), 0
        while i < len(kept):
            if kept[i] in options:
                del kept[i:i + 2]
            else:
                i += 1
        if not self.lenient or kept == list(args):
            return False
        print(f"[mantissa] {why}", flush=True)
        self.spawn = (exe, kept, *more)
        return True

    def _untuned(self) -> bool:
        return self._without(TUNED, "less GPU memory is free than when this model was tuned: llama.cpp chooses for itself now")

    def _undrafted(self) -> bool:
        return self._without(DRAFTING, f"llama.cpp did not run with drafting ({self.last_error()}): it starts without")

    def _start(self):
        if self.proc is not None:
            self._end()
            self.gpu_release(self.proc.pid)
        exe, _, cwd, log, env = self.spawn
        self.t0 = time.time()
        self.port, self.key = free_port(), secrets.token_hex(24)
        env = dict(os.environ if env is None else env)
        # (the key in the environment: a command line can be read by every program of this PC)
        env["LLAMA_API_KEY"] = self.key
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join([str(Path(exe).parent), *([env[var]] if env.get(var) else [])])
        out = self.open_log(log) if log else subprocess.DEVNULL
        self.log_from = os.path.getsize(log) if log and os.path.exists(log) else 0
        try:
            self.proc = self.popen(self.command(), cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=out, env=env)
        except OSError as e:
            raise RuntimeError(f"llama.cpp did not start ({e})") from e
        finally:
            if log:
                out.close()
        self.ended = False
        while True:
            if self.proc.poll() is not None:
                self.ended = True
                raise RuntimeError(f"llama.cpp could not load the model: {self.last_error()}" + (f" (see {log})" if log else ""))
            try:
                if self._ask("GET", "/health", timeout=5)[0] == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass                                    # (not listening yet)
            time.sleep(0.2)
        props = self.ask("/props")
        gen = props.get("default_generation_settings") or {}
        self.max_context = int(gen.get("n_ctx") or self.max_context)
        self.chat_template = str(props.get("chat_template") or "")
        self.caps = props.get("chat_template_caps") or {}
        self.props_loaded = True
        self.pictures = bool((props.get("modalities") or {}).get("vision"))
        self.info["version"] = self._version()
        self.load_s = round(time.time() - self.t0, 1)
        if "no usable GPU found" in self._log_tail(200_000):
            print("[mantissa] llama.cpp found no GPU it can use: the model runs on the CPU", flush=True)

    def alive(self) -> bool:
        return not self.ended and self.proc is not None and self.proc.poll() is None

    def exit_code(self):
        return self.proc.poll() if self.proc is not None else None

    def set_context(self, n: int):
        """The next start's context."""
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    def _end(self):
        self.ended = True
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            self.proc.terminate()
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=15)
        except OSError:
            pass

    def close(self):
        self._end()

    def stop(self):
        """(main's shutdown: the chat in flight is cut by its cancel, and close() ends the process.)"""

    def _log_tail(self, n: int = 16384) -> str:
        """The end of this start's log."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(self.log_from, f.tell() - n))
                return f.read().decode("utf-8", "replace")
        except (OSError, TypeError, AttributeError, ValueError):
            return ""

    def start_log(self) -> str:
        """This start's log, whole."""
        return self._log_tail(16 << 20)

    def last_error(self) -> str:
        """Why it ended, in its log's own words: out of memory first, else the first error line of the last lines."""
        lines = [ln.strip() for ln in self._log_tail().splitlines() if ln.strip() and "this warning is normal" not in ln]
        for want in (r"out of memory|unable to allocate|failed to allocate|failed to fit", r"unknown model architecture",
                     r"\berror\b|failed|GGML_ASSERT|exception"):
            hit = next((ln for ln in lines if re.search(want, ln, re.I)), None)
            if hit:
                return re.sub(r"^(?:[\d.:]+\s+)?[EWI]\s+", "", hit)[:300]
        code = self.exit_code()
        return lines[-1][:300] if lines else f"it ended with exit code {code}"

    def death_note(self) -> str:
        return f"Its last words: {self.last_error()}."

    # -------------------------------------------------------------------------------------------- its HTTP
    def _headers(self) -> dict:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}

    def _ask(self, method: str, path: str, body=None, timeout: float = 600) -> tuple[int, bytes]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)   # (http.client: no proxy in between)
        try:
            c.request(method, path, json.dumps(body).encode() if body is not None else None, self._headers())
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def ask(self, path: str, body=None) -> dict:
        """One of its endpoints' answer, read whole; Refused, or Gone."""
        try:
            status, raw = self._ask("GET" if body is None else "POST", path, body)
        except (OSError, http.client.HTTPException) as e:
            raise Gone(f"llama.cpp stopped answering ({e})") from e
        if status != 200:
            raise refusal(status, raw)
        return json.loads(raw.decode("utf-8"))

    def chat(self, body: dict, cancel, beat: float = 0.5):
        """One streamed chat: its chunks as they come, None every `beat` seconds of silence.  Ends when the answer does
        or `cancel` is set (the connection closed: llama.cpp then stops writing); Refused or Gone as they happen."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=None)
        got: queue.Queue = queue.Queue()

        def read():
            try:
                r = c.getresponse()
                if r.status != 200:
                    got.put(refusal(r.status, r.read()))
                    return
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("data:"):
                        data = line[5:].strip()
                        if data == "[DONE]":
                            got.put(False)
                            return
                        d = json.loads(data)
                        got.put(refusal(500, d) if "error" in d else d)
                    elif line.startswith("error:"):     # (an error once the stream is on)
                        got.put(refusal(500, {"error": json.loads(line[6:])}))
                        return
                got.put(Gone("llama.cpp cut the answer off"))
            except Exception as e:  # noqa: BLE001 - the reader's end is the request's to report
                got.put(Gone(f"llama.cpp stopped answering ({type(e).__name__}: {e})"))
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), self._headers())
        except (OSError, http.client.HTTPException) as e:
            c.close()
            raise Gone(f"llama.cpp stopped answering ({e})") from e
        sock = c.sock                                   # (c lets go of it once the answer starts)
        threading.Thread(target=read, daemon=True, name="llama-chat").start()
        end = time.monotonic() + beat
        try:
            while cancel is None or not cancel.is_set():
                try:
                    x = got.get(timeout=0.05)
                except queue.Empty:
                    if time.monotonic() >= end:
                        end = time.monotonic() + beat
                        yield None
                    continue
                end = time.monotonic() + beat
                if x is False:
                    return
                if isinstance(x, Exception):
                    if isinstance(x, Gone) and self.proc.poll() is not None:
                        self.ended = True
                    raise x
                yield x
        finally:
            for bye in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close, c.close):
                try:
                    bye()
                except (OSError, AttributeError):
                    pass


class LlamaTok:
    """The model's tokenizer, through llama.cpp: it is in the GGUF, and only llama.cpp reads them all.  With no model
    loaded there is none: encode gives [] (Service looks for its special tokens at the start)."""
    special_ids: dict = {}
    special_tokens: dict = {}

    def __init__(self, engine: LlamaEngine):
        self.engine = engine

    def encode(self, text: str, parse_special: bool = False, plain=(), add_special: bool = False) -> list:
        if not text or not self.engine.alive():
            return []
        return self.engine.ask("/tokenize", {"content": text, "parse_special": bool(parse_special),
                                             "add_special": bool(add_special)})["tokens"]

    def decode(self, ids, errors: str = "replace") -> str:
        if not ids or not self.engine.alive():
            return ""
        return self.engine.ask("/detokenize", {"tokens": [int(i) for i in ids]})["content"]


def gguf_chat_template(model_path: str) -> str | None:
    """Read tokenizer.chat_template from the GGUF header (milliseconds, no tensor data read)."""
    if not model_path:
        return None
    p = Path(model_path)
    if not p.is_file():
        return None
    try:
        import sys
        tools = str(Path(__file__).resolve().parents[1] / "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        from gguf_reader import GGUFFile
        tpl = GGUFFile(p).metadata.get("tokenizer.chat_template")
        return tpl if isinstance(tpl, str) and tpl.strip() else None
    except Exception:  # noqa: BLE001 - not a GGUF v3 file (e.g. a test stub), or unreadable
        return None


class LlamaTemplate:
    """The model's chat template as the rest of the server asks about it: llama.cpp renders it, none of Mantissa's
    special cases (Qwen, Inkling, Gemma, Mistral) apply."""
    inkling = gemma4 = mistral = qwen = forced_thinking = keeps_thinking = qwen4_effort = False
    call_end = None

    def __init__(self, engine: LlamaEngine):
        self.engine = engine
        self._levels_cache: tuple | None = None

    @property
    def source(self) -> str:
        return self.engine.chat_template

    _LEVEL_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

    @property
    def thinking_levels(self) -> tuple[str, ...] | None:
        """The thinking levels llama.cpp's model acts on: probed from the GGUF header before load, then confirmed
        against /props (chat_template_caps and chat_template) once llama-server is running."""
        caps = self.engine.caps or {}
        key = (self.engine.props_loaded, getattr(self.engine, "model_path", ""), self.source,
               tuple(caps.get("reasoning_effort_levels") or ()),
               tuple(caps.get("reasoning_effort_rejected") or ()),
               bool(caps.get("supports_preserve_reasoning")))
        if self._levels_cache is not None and self._levels_cache[0] == key:
            return self._levels_cache[1]
        from serve.frontend import probe_jinja_thinking
        if not self.engine.props_loaded:
            tpl = gguf_chat_template(getattr(self.engine, "model_path", ""))
            result = probe_jinja_thinking(tpl) if tpl else None
            self._levels_cache = (key, result)
            return result
        raw = caps.get("reasoning_effort_levels") or ()
        if raw:
            mapped, extras = [], []
            for x in raw:
                w = "none" if str(x).lower() == "off" else str(x).lower()
                if w in self._LEVEL_ORDER:
                    if w not in mapped:
                        mapped.append(w)
                elif w and w not in extras:
                    extras.append(w)
            rejected = {str(x).lower() for x in (caps.get("reasoning_effort_rejected") or ())}
            if "none" not in mapped and "none" not in rejected and "off" not in rejected:
                mapped.append("none")
            ordered = [w for w in self._LEVEL_ORDER if w in mapped] + extras
            if ordered:
                result = tuple(ordered)
                self._levels_cache = (key, result)
                return result
        src = self.source or ""
        probed = probe_jinja_thinking(src) if src else ()
        if probed:
            result = probed
        elif caps.get("supports_preserve_reasoning"):
            result = ("none", "on")
        else:
            result = ()
        self._levels_cache = (key, result)
        return result


class LlamaPrompt(list):
    """A chat ready for llama.cpp: its token ids (what it takes of the context), and the request's own part of the body -
    with what that was made of, for the loop guard to go on from, the calls it blocks (loop_guard.tool_blocked) and, in
    a conversation that repeats itself, what the model said before (None: it does not)."""
    body: dict = {}
    messages: list = []
    tools: list | None = None
    kwargs: dict = {}
    blocked: dict = {}
    said_before: set | None = None


# ------------------------------------------------------------------------------------------------ a chat's body
def call_id(n: int) -> str:
    """A tool call's id made up here (the messages lost the client's): nine letters and digits, as Mistral's templates
    demand."""
    return f"call{n:05d}"


def text_of(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


def with_pictures(messages: list, load) -> list:
    """The messages with each picture as the data: URL llama.cpp reads; load(source) gives its bytes."""
    def part(p):
        if not isinstance(p, dict) or p.get("type") != "image":
            return p
        data = load(p["source"])
        kind = "png" if data[:4] == b"\x89PNG" else "gif" if data[:3] == b"GIF" else "bmp" if data[:2] == b"BM" else "jpeg"
        return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(data).decode()}}
    return [dict(m, content=[part(p) for p in m["content"]]) if isinstance(m.get("content"), list) else m for m in messages]


def content_of(content):
    """A message's content for llama.cpp: its text, or its parts when with_pictures() put pictures in it."""
    if isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
        return [p for p in content if isinstance(p, dict) and (p.get("type") == "image_url" or p.get("text"))]
    return text_of(content)


def openai_messages(messages: list) -> list:
    """The server's template messages in OpenAI's form: arguments as JSON text, every call and its result with an id."""
    out, n, waiting = [], 0, []
    for m in messages:
        o = {"role": m["role"], "content": content_of(m.get("content"))}
        if m.get("reasoning_content"):
            o["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            o["tool_calls"], waiting = [], []
            for c in m["tool_calls"]:
                fn, n = c.get("function", c), n + 1
                args = fn.get("arguments")
                o["tool_calls"].append({"id": call_id(n), "type": "function", "function": {
                    "name": fn.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)}})
                waiting.append((call_id(n), fn.get("name")))
        if m["role"] == "tool":
            cid, name = waiting.pop(0) if waiting else (call_id(n), None)
            o["tool_call_id"] = cid
            if name:
                o["name"] = name
        out.append(o)
    return out


def chat_body(messages: list, tools: list | None, kwargs: dict, caps: dict | None = None, go_on: str | None = None) -> dict:
    """The part of the body the prompt is made of: messages, tools, and the thinking as this model's template takes it.
    go_on: the last message is the answer so far, continued in its "reasoning_content" or its "content"."""
    body = {"messages": openai_messages(messages)}
    force = kwargs.get("_force_tool")
    if tools:
        body["tools"] = [{"type": "function", "function": {k: v for k, v in t.items() if k != "type"}} for t in tools]
        if force is not None:
            body["tool_choice"] = {"type": "function", "function": {"name": force}} if force else "required"
    extra = {k: v for k, v in kwargs.items() if not k.startswith("_") and k not in ("reasoning_effort", "effort_name")}
    levels = (caps or {}).get("reasoning_effort_levels") or ()   # (one the template does not know would be a 400)
    level = next((x for x in (kwargs.get("effort_name"), kwargs.get("reasoning_effort")) if x in levels), None)
    if level and kwargs.get("effort_name") != "auto" and force is None and extra.get("enable_thinking") is False \
            and kwargs.get("effort_name") == level:
        # e.g. "minimal" when this template explicitly supports it as a reasoning_effort level (not thinking off)
        extra.pop("enable_thinking", None)
    if (force is not None and tools) or kwargs.get("reasoning_effort") == "none":
        extra["enable_thinking"] = False
    elif kwargs.get("effort_name") == "on" and not levels:
        extra["enable_thinking"] = True
    if extra:
        body["chat_template_kwargs"] = extra
    if level and kwargs.get("effort_name") != "auto" and extra.get("enable_thinking") is not False:
        body["reasoning_effort"] = level
    if go_on:
        body["add_generation_prompt"], body["continue_final_message"] = False, go_on
    return body


SAMPLING = (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("min_p", "min_p"),
            ("presence_penalty", "presence_penalty"), ("frequency_penalty", "frequency_penalty"),
            ("repetition_penalty", "repeat_penalty"), ("penalty_last_n", "repeat_last_n"))


def sampling_body(sampling: dict, stops: list, top_logprobs: int | None) -> dict:
    """The rest of it: how the answer is written."""
    out = {there: sampling[here] for here, there in SAMPLING if sampling.get(here) is not None}
    if isinstance(sampling.get("seed"), int) and sampling["seed"] > 0:
        out["seed"] = sampling["seed"]
    if stops:
        out["stop"], out["verbose"] = stops, True       # (verbose: the last chunk says which one ended the answer)
    if top_logprobs is not None:
        out["logprobs"], out["top_logprobs"] = True, top_logprobs
    if sampling.get("logit_bias"):
        out["logit_bias"] = [[int(k), float(v)] for k, v in sampling["logit_bias"].items()]
    if sampling.get("ignore_eos") is True:
        out["ignore_eos"] = True
    rf = sampling.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
        out["response_format"] = rf
    if sampling.get("parallel_tool_calls") is False:
        out["parallel_tool_calls"] = False
    return out


def figures(chunk: dict) -> dict | None:
    """The engine's own clock for the answer, in the names the server keeps (StrataEngine.last)."""
    t = chunk.get("timings")
    if not isinstance(t, dict):
        return None
    out = {"prompt_tokens": int(t.get("cache_n") or 0) + int(t.get("prompt_n") or 0), "reused": int(t.get("cache_n") or 0),
           "prompt_ms": float(t.get("prompt_ms") or 0), "generated": int(t.get("predicted_n") or 0),
           "decode_ms": float(t.get("predicted_ms") or 0)}
    if t.get("draft_n"):
        out["drafts_offered"], out["drafts_accepted"] = int(t["draft_n"]), int(t.get("draft_n_accepted") or 0)
    return out
