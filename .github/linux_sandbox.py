#!/usr/bin/env python3
"""A stand-in for mantissa-sandbox.exe on a rented Linux machine, for .github/gpu-worknote.sh alone: it answers `check` and
`run` as the helper does (serve/sandbox.py), and runs the command as nobody, without network, in the chat's folder.  The
few cmd.exe commands a model uses are sh functions."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CMD = 'type() { cat "$@"; }; dir() { ls -l; }; del() { rm -f "$@"; }; copy() { cp "$@"; }; cls() { :; }; '
if sys.argv[1:] == ["check"]:
    print(json.dumps({"available": True}))
    sys.exit(0)
req = json.load(sys.stdin)
bin_ = Path("/usr/local/lib/mantissa-try-bin")
bin_.mkdir(parents=True, exist_ok=True)
for name in ("python", "py"):
    if not (bin_ / name).exists():
        (bin_ / name).symlink_to("/usr/bin/python3")
subprocess.run(["chown", "-R", "nobody", req["folder"], req["temp"]], check=False)
env = {"PATH": f"{bin_}:/usr/bin:/bin", "HOME": req["temp"], "TMPDIR": req["temp"], "LANG": "C.UTF-8", **req["env"]}
as_nobody = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs"]
net = ["unshare", "-n"] if subprocess.run(["unshare", "-n", "true"], capture_output=True).returncode == 0 else []
t0, out = time.monotonic(), {"code": None, "output": "", "timed_out": False}
try:
    r = subprocess.run(net + as_nobody + ["bash", "-c", CMD + req["command"]], cwd=req["folder"], env=env, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=min(120, req["timeout_s"]))
    out.update(code=r.returncode, output=r.stdout.decode("utf-8", "replace")[-req["max_output"]:])
except subprocess.TimeoutExpired as e:
    out.update(timed_out=True, output=(e.stdout or b"").decode("utf-8", "replace")[-req["max_output"]:])
out["ms"] = int((time.monotonic() - t0) * 1000)
print(json.dumps(out))
