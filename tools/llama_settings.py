"""llama.cpp's own settings on the Models page <-> its arguments in a config.

read() gives the settings of a config's arguments, write() the arguments of changed settings.  An option the page has no
field for is in "more", the text field: it goes to llama-server as it is written.

  reserve_mib    --fit-target       the VRAM kept free
  expert_mib     --moe-cache-mib    the VRAM for the experts in use (a mixture-of-experts model)
  cpu_threads    --threads
  prefill_chunk  --ubatch-size
  kv             --cache-type-k, --cache-type-v    "fp16", "q8_0" or "q4_0"
  draft          --spec-type                       "mtp" or "dflash" (what the model drafts with: the default), or "none"
"""
from __future__ import annotations

import re

import engine_choice as EC
import llamacpp

NUMBERS = {"reserve_mib": ("--fit-target", 0, 1048576, "VRAM kept free"),
           "expert_mib": ("--moe-cache-mib", 1, 1048576, "Expert cache"),
           "cpu_threads": ("--threads", 1, 512, "CPU threads"),
           "prefill_chunk": ("--ubatch-size", 16, 65536, "Prompt batch")}
KV = {"fp16": "f16", "q8_0": "q8_0", "q4_0": "q4_0"}
KV_FLAGS = ("--cache-type-k", "--cache-type-v")
KEYS = (*NUMBERS, "kv", "draft", "more")
PLACED = "--cpu-weights"                        # a tuning's (serve/llamacpp.py): kept, and not one of llama-server's
SHORT = {"-fitt": "--fit-target", "-t": "--threads", "-ub": "--ubatch-size", "-ctk": "--cache-type-k",
         "-ctv": "--cache-type-v", "-md": EC.DRAFTER, "--model-draft": EC.DRAFTER}
WHAT = "More llama.cpp options"
# what Mantissa sets itself, what would open llama-server to others or have it write files, and what makes it answer in
# another form than the one Mantissa reads
MANAGED = frozenset("""
-m --model -mu --model-url -dr --docker-repo -hf -hfr --hf-repo -hff --hf-file -hft --hf-token -c --ctx-size -np --parallel
-mm --mmproj -mmu --mmproj-url --offline --host --port --reuse-port --path --cors-origins --cors-methods --cors-headers
--cors-credentials --no-cors-credentials --api-prefix --api-key --api-key-file --ssl-key-file --ssl-cert-file --ui --webui
--no-ui --no-webui --ui-config --webui-config --ui-config-file --webui-config-file --ui-mcp-proxy --webui-mcp-proxy
--no-ui-mcp-proxy --no-webui-mcp-proxy --ui-mcp-proxy-allow-private-urls --ui-agent --tools --tools-runtime
--allow-unauthenticated-tools --mcp-servers-config --mcp-servers-json -ag --agent -no-ag --no-agent --connect
--connect-code --rpc --log-file --log-disable --log-prompts-dir --slot-save-path --media-path --media-allow-private-urls
-lcd --lookup-cache-dynamic --props --models-dir --models-preset --models-max --models-memory-margin --models-autoload
--no-models-autoload --service-sock --spec-draft-hf -hfd -hfrd --hf-repo-draft --sleep-idle-seconds --embedding --embeddings
--rerank --reranking --no-jinja --reasoning-format --skip-chat-parsing -h --help --usage --version -cl --cache-list
--completion-bash --list-devices --cpu-weights --max-context
""".split())
# the same by llama.cpp's variables, for the page's Environment
MANAGED_ENV = re.compile(r"^(?:LLAMA_API_KEY|HF_TOKEN|LLAMA_ARG_(?:MODEL|MODEL_URL|DOCKER_REPO|HF_\w+|MMPROJ_URL|HOST|PORT|"
                         r"REUSE_PORT|STATIC_PATH|CORS_\w+|API_\w+|SSL_\w+|UI\w*|WEBUI\w*|TOOLS\w*|\w*TOOLS|MCP_\w+|AGENT|"
                         r"CONNECT\w*|RPC|LOG_FILE|LOG_PROMPTS_DIR|SLOT_SAVE_PATH|MEDIA_\w+|MODELS_\w+|ENDPOINT_PROPS|"
                         r"SPEC_DRAFT_HF_REPO|EMBEDDINGS|RERANKING))$")
OPTION = re.compile(r"--?[A-Za-z][\w-]*")


def _long(args) -> list:
    return [SHORT.get(str(a), str(a)) for a in args or []]


def _whole(v):
    return int(v) if re.fullmatch(r"\d{1,9}", str(v or "")) else None


def read(args, drafts: str | None = None) -> dict:
    """The settings (KEYS) of a config's arguments; None: llama.cpp's own choice.  drafts: what the model drafts with
    (engine_choice.drafts_with)."""
    args = EC.without(_long(args), "--model", "--max-context", PLACED)
    out = {}
    for key, (name, *_) in NUMBERS.items():
        out[key] = _whole(EC.value(args, name))
        if out[key] is not None:
            args = EC.without(args, name)
    k, v = (EC.value(args, f) or "f16" for f in KV_FLAGS)
    out["kv"] = next((n for n, t in KV.items() if k == v == t), None)   # (None: a pair of its own, left in "more")
    if out["kv"]:
        args = EC.without(args, *KV_FLAGS)
    spec = EC.value(args, EC.SPEC)
    ours = spec in (None, EC.SPEC_OFF, *EC.SPEC_TYPES.values())         # (another one, written by hand, stays in "more")
    out["draft"] = drafts if drafts and ours and spec != EC.SPEC_OFF else "none"
    if ours:
        args = EC.without(args, EC.SPEC)
    if drafts and EC.value(args, EC.TOKENS) == str(EC.DRAFT_TOKENS[drafts]):
        args = EC.without(args, EC.TOKENS)
    out["more"] = EC.join_options(args)
    return out


def _checked(args: list) -> list:
    """The options typed on the page, or a ValueError: one Mantissa sets itself, or one this llama.cpp doesn't have."""
    if args and not OPTION.fullmatch(args[0]):
        raise ValueError(f"{WHAT}: {args[0][:40]} is not an option, they start with --")
    known = llamacpp.options()
    for a in args:
        if a in MANAGED:
            raise ValueError(f"{WHAT}: {a} can't be set here")
        if known and OPTION.fullmatch(a) and a not in known:
            raise ValueError(f"{WHAT}: this llama.cpp has no {a}")
    return args


def write(args, s: dict, before: dict, drafts: str | None, number) -> list:
    """The arguments with the settings `s`; `before`: what they were (read()).  An option typed in "more" counts over its
    field, unless the field is what changed.  drafts: as in read().  number(settings, key, low, high, name): the page's check of a number."""
    if all(s.get(k) == before.get(k) for k in KEYS):
        return [str(a) for a in args]
    try:
        more = EC.split_options(s.get("more"))
    except ValueError as e:
        raise ValueError(f"{WHAT}: {e}") from None
    more = _long(more if s.get("more") == before.get("more") else _checked(more))
    out = [str(a) for a in args]
    # (the weights a tuning placed by itself leave no room for a target set by hand)
    kept = [PLACED] if s.get("reserve_mib") == before.get("reserve_mib") else []
    out = [x for f in ("--model", "--max-context", *kept) if EC.value(out, f) is not None for x in (f, EC.value(out, f))]
    for key, (name, low, high, what) in NUMBERS.items():
        v = number(s, key, low, high, what)
        if v is not None and s.get(key) != before.get(key):
            more = EC.without(more, name)
        if v is not None and EC.value(more, name) is None:
            out += [name, str(v)]
    kv = s.get("kv")
    if kv is not None and kv not in KV:
        raise ValueError("KV cache: FP16, Q8_0 or Q4_0")
    if kv and kv != before.get("kv"):
        more = EC.without(more, *KV_FLAGS)
    if kv and kv != "fp16" and not any(EC.value(more, f) for f in KV_FLAGS):
        out += [x for f in KV_FLAGS for x in (f, KV[kv])]
    draft = s.get("draft") or "none"
    if draft not in ("none", drafts):
        raise ValueError("Drafting: llama.cpp can't draft with this model" if not drafts else f"Drafting: {drafts} or none")
    if draft != before.get("draft"):
        more = EC.without(more, EC.SPEC, EC.TOKENS, *([EC.DRAFTER] if draft == "none" else []))
    if draft == "none" and drafts and EC.value(more, EC.SPEC) is None:
        out += [EC.SPEC, EC.SPEC_OFF]
    return out + more
