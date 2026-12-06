@echo off
rem Mantissa's web app with the mock engine, to work on how it looks and behaves: no model, no GPU, nothing installed
rem system-wide. Opens http://127.0.0.1:8090/ (Mantissa itself stays on 8095, so both can run at once).
rem Change a file in serve\web and reload the page. Close this window to stop it.
rem START-UI-DEV.bat --port 8091 : another port; set MANTISSA_MOCK_TOK_S=40 first : slower writing.
setlocal
title Mantissa UI (mock engine, no GPU)
cd /d "%~dp0"
if exist ".venv-ui\Scripts\python.exe" goto deps

call :findpy
if defined PY goto venv
echo.
echo  64-bit Python 3.10 or newer is needed:
echo    winget install -e --id Python.Python.3.12 --scope user
echo.
pause
exit /b 1

:venv
rem its own small environment (.venv-ui), apart from Mantissa's .venv
%PY% -m venv .venv-ui
if not exist ".venv-ui\Scripts\python.exe" (
  echo  Could not create the Python environment in .venv-ui
  pause
  exit /b 1
)

:deps
".venv-ui\Scripts\python.exe" -c "import jinja2" >nul 2>nul
if errorlevel 1 ".venv-ui\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check jinja2 psutil
".venv-ui\Scripts\python.exe" serve\ui_dev.py %*
if errorlevel 1 pause
exit /b

:findpy
set "PY="
py -3 -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3" & goto :eof
python -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python" & goto :eof
for %%V in (313 312 311 310) do if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"" & goto :eof
goto :eof
