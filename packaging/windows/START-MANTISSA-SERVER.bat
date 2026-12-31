@echo off
rem Mantissa for Windows from a terminal: the engines and the server, already compiled, without the app's window
rem (Mantissa-Server-Windows.zip has this as START-MANTISSA.bat).
rem The first start checks the PC, finds the model on it or downloads it after asking, and builds its index; every
rem later start loads the model used last and serves it until Ctrl+C.
rem It takes mantissa.py's options (START-MANTISSA.bat --help lists them), opens no browser, never waits for a key and
rem ends with mantissa.py's exit code, so another program can run it.
setlocal
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo  python\python.exe is missing: extract the whole zip again.
  exit /b 1
)
rem the engine's CUDA libraries (cuBLAS) are in build\: the engine and the vision encoder find them there
set "PATH=%~dp0build;%PATH%"
"python\python.exe" mantissa.py %*
exit /b %errorlevel%
