@echo off
rem START-MAYA.bat - the name from before the rename to Mantissa, kept for a while so older shortcuts
rem still work: runs START-MANTISSA.bat with the same arguments.
call "%~dp0START-MANTISSA.bat" %*
exit /b %errorlevel%
