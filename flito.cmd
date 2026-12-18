@echo off
rem flito on Windows: runs ./flito inside WSL2. See flito.ps1 and the README.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0flito.ps1" %*
exit /b %ERRORLEVEL%
