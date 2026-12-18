"""serve/ocr.py - a scanned page's text, for a model that reads no pictures (serve/pdf.py's fallback).

Nothing is installed for it: on Windows the system's own OCR (Windows.Media.Ocr, in every Windows 10 and 11, in the
languages of the user's profile) through Windows PowerShell; elsewhere tesseract when it is on PATH.  Neither there:
None, and the caller says what to do instead.

    read(pages, timeout_s=...) -> [text of each page] | None
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT_S = 60            # every page together: Windows' OCR reads a scanned page in well under a second

# Windows.Media.Ocr from Windows PowerShell 5.1 (PowerShell 7 has no WinRT types): each picture's path an argument,
# each page's text after a line of its own.  Exit 3: no OCR language in the user's profile.
_PS = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
  $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$t) {
  $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $null = $task.Wait(-1); $task.Result }
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) { exit 3 }
foreach ($p in $args) {
  $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($p)) ([Windows.Storage.StorageFile])
  $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
  try {
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    [Console]::Out.WriteLine('<<<mantissa-page>>>')
    foreach ($line in $result.Lines) { [Console]::Out.WriteLine($line.Text) }
  } finally { $stream.Dispose() }
}
"""
MARK = "<<<mantissa-page>>>"


def _powershell() -> str | None:
    """Windows PowerShell 5.1 (powershell.exe), never pwsh: only it projects the WinRT types."""
    if sys.platform != "win32":
        return None
    root = os.environ.get("SystemRoot", r"C:\Windows")
    exe = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(exe) if exe.is_file() else shutil.which("powershell")


def available() -> bool:
    return bool(_powershell() or shutil.which("tesseract"))


def _write(d: Path, pages: list[tuple[str, bytes]]) -> list[Path]:
    out = []
    for i, (mime, data) in enumerate(pages):
        p = d / f"page-{i + 1}.{'png' if mime == 'image/png' else 'jpg'}"
        p.write_bytes(data)
        out.append(p)
    return out


def _windows(ps: str, files: list[Path], timeout_s: float) -> list[str] | None:
    """The script as a file of its own (-File passes each path as one argument, spaces and all)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        script = files[0].with_name("ocr.ps1")
        script.write_text(_PS, encoding="utf-8-sig")
        r = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script),
                            *map(str, files)], capture_output=True, timeout=timeout_s, creationflags=flags)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    return [p.strip() for p in text.split(MARK + "\n")[1:]] if MARK in text else None


def _tesseract(exe: str, files: list[Path], timeout_s: float) -> list[str] | None:
    out = []
    for f in files:
        try:
            r = subprocess.run([exe, str(f), "stdout"], capture_output=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0:
            return None
        out.append(r.stdout.decode("utf-8", "replace").strip())
    return out


def read(pages: list[tuple[str, bytes]], timeout_s: float = TIMEOUT_S) -> list[str] | None:
    """Each page picture's text (JPEG or PNG bytes, with its MIME type), in order; None when no OCR ran here."""
    if not pages:
        return []
    ps, tess = _powershell(), shutil.which("tesseract")
    if not ps and not tess:
        return None
    with tempfile.TemporaryDirectory(prefix="mantissa-ocr-") as d:
        try:
            files = _write(Path(d), pages)
        except OSError:
            return None
        got = _windows(ps, files, timeout_s) if ps else None
        if got is None and tess:
            got = _tesseract(tess, files, timeout_s)
        return got
