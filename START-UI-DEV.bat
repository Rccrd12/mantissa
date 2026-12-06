@echo off
rem Mantissa's web app with the mock engine, to work on how it looks and behaves: no model, no GPU, nothing installed
rem system-wide. The app opens in a window of its own (WebView2, as Mantissa for Windows), on port 8090 (Mantissa itself
rem stays on 8095, so both can run at once). Change a file in serve\web and reload the page (F5). Closing the window
rem stops it. START-UI-DEV.bat --browser : the page in the browser instead; --port 8091 : another port;
rem set MANTISSA_MOCK_TOK_S=40 first : slower writing.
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
".venv-ui\Scripts\python.exe" -c "import jinja2, psutil, webview" >nul 2>nul
if errorlevel 1 (
  echo  Installing what the app needs into .venv-ui (once^) ...
  ".venv-ui\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check jinja2 psutil pywebview==6.2.1
)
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
