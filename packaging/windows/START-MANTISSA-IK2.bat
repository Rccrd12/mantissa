@echo off
rem Inkling 2 Mini on this PC's NVIDIA GPU, from the prebuilt zip: checks the PC, downloads the model on the first
rem start (after asking), then serves http://127.0.0.1:18000/v1 (model "inkling-2-mini").
rem START-MANTISSA-IK2.bat --help lists the options (--model, --context, --port, --check).
setlocal
title Inkling 2 Mini (mantissa-ik2)
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo.
  echo  python\python.exe is missing: extract the whole zip into a folder and start again from there.
  echo.
  pause
  exit /b 1
)
"python\python.exe" mantissa_start.py %*
if errorlevel 1 pause
exit /b
