"""tools/pick_path.py - this PC's own Open dialog for a model: one of its .gguf files, or the folder it is in.

The setup's page (tools/setup_web.py: Other model, and where a model is) and the Models page (serve/server.py POST
/api/models/pick) open it; the page can't, a browser gives no path.  Windows has one dialog for files and one for
folders, so this is the first with a name already typed: Open with nothing picked gives a file that isn't there, and
the folder open is the one chosen.  No third-party package: PowerShell's Windows Forms, zenity or kdialog elsewhere."""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
from pathlib import Path

HERE = "This folder"                                   # (the name typed in the dialog at first)
TITLE = "Choose a .gguf file, or open its folder and press Open"
PS = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Title = $env:MANTISSA_PICK_TITLE
$d.Filter = 'Models (*.gguf)|*.gguf|All files|*.*'
$d.CheckFileExists = $false
$d.ValidateNames = $false
$d.AddExtension = $false
$d.FileName = $env:MANTISSA_PICK_HERE
if ($env:MANTISSA_PICK_START) { $d.InitialDirectory = $env:MANTISSA_PICK_START }
$owner = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true; ShowInTaskbar = $false }
if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($d.FileName) }
"""


def start_folder(start: str) -> str:
    """The folder the dialog opens in: the path typed, or the nearest folder over it that is there; "" for none."""
    start = str(start or "").strip().strip('"')
    p = Path(os.path.expandvars(start)).expanduser() if start else None
    if p is None or not p.is_absolute():
        return ""
    while not p.is_dir() and p.parent != p:
        p = p.parent
    return str(p) if p.is_dir() else ""


def chosen(raw: str) -> str:
    """The dialog's answer as a path: the file picked, or its folder when no file was; "" when there is neither."""
    raw = str(raw or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    return str(p) if p.exists() else str(p.parent) if p.parent.is_dir() else ""


def can_pick() -> bool:
    return os.name == "nt" or bool(shutil.which("zenity") or shutil.which("kdialog"))


def model(start: str = "", title: str = TITLE) -> str:
    """A .gguf file or a folder picked by the user, in front of every window; "" when the dialog was closed or there is
    none here."""
    where = start_folder(start)
    if os.name == "nt":
        cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
               base64.b64encode(PS.encode("utf-16-le")).decode("ascii")]
        env = dict(os.environ, MANTISSA_PICK_START=where, MANTISSA_PICK_TITLE=title, MANTISSA_PICK_HERE=HERE)
    elif shutil.which("zenity"):
        cmd, env = ["zenity", "--file-selection", f"--title={title}", *([f"--filename={where}/"] if where else [])], None
    elif shutil.which("kdialog"):
        cmd, env = ["kdialog", "--getopenfilename", where or "."], None
    else:
        return ""
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=3600, env=env,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return chosen(r.stdout.decode("utf-8", "replace"))
