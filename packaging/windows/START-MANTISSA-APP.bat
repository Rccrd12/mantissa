@echo off
rem Mantissa for Windows (Mantissa-Setup.exe installs this as START-MANTISSA.bat; the Start menu's "Mantissa" is
rem Mantissa.exe, which runs it in a console of its own and shows the page in its window).
rem The first start checks the PC, finds the model on it or downloads it after asking, and builds its index; every
rem later start opens with no model loaded, and the Models page loads the one chosen. Closing this window stops Mantissa.
rem Run by hand, the page opens in the browser.
rem START-MANTISSA.bat --help lists the options (--setup, --check, --bench, --report, --port ...).
setlocal
title Mantissa
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo.
  echo  python\python.exe is missing: install Mantissa again with Mantissa-Setup.exe.
  echo.
  pause
  exit /b 1
)
rem the engine's CUDA libraries (cuBLAS) are in build\: the engine and the vision encoder find them there
set "PATH=%~dp0build;%PATH%"
"python\python.exe" mantissa_app.py %*
set "rc=%errorlevel%"
rem 75: an update installs (Mantissa.exe opens it after); 78: another Mantissa runs (Mantissa.exe waits for it)
if "%rc%"=="75" exit /b 75
if "%rc%"=="78" exit /b 78
if not "%rc%"=="0" pause
exit /b %rc%
