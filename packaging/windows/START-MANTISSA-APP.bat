@echo off
rem Mantissa for Windows (Mantissa-Setup.exe installs this as START-MANTISSA.bat; the Start menu's "Mantissa" is
rem Mantissa.exe, which runs it with no window - its output in mantissa-output.log - and shows the setup and then the
rem page in its own window).
rem The first start checks the PC, finds the model on it or downloads it after asking, and builds its index; every
rem later start opens with no model loaded, and the Models page loads the one chosen.
rem Run by hand, the setup runs in this console and the page opens in the browser; closing this window stops Mantissa.
rem START-MANTISSA.bat --help lists the options (--setup, --check, --bench, --report, --port ...).
setlocal
title Mantissa
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo.
  echo  python\python.exe is missing: install Mantissa again with Mantissa-Setup.exe.
  echo.
  if not "%MANTISSA_APP%"=="1" pause
  exit /b 1
)
rem the engine's CUDA libraries (cuBLAS) are in build\: the engine and the vision encoder find them there
set "PATH=%~dp0build;%PATH%"
"python\python.exe" mantissa_app.py %*
set "rc=%errorlevel%"
rem 75: an update installs (Mantissa.exe opens it after); 78: another Mantissa runs (Mantissa.exe waits for it)
if "%rc%"=="75" exit /b 75
if "%rc%"=="78" exit /b 78
rem (Mantissa.exe: no console to read - its window says what went wrong)
if "%MANTISSA_APP%"=="1" exit /b %rc%
if not "%rc%"=="0" pause
exit /b %rc%
