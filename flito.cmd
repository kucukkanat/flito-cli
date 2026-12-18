@echo off
rem flito on Windows: runs ./flito inside WSL2. See flito.ps1 and the README.
rem Double-clicked (no arguments), it starts the step-by-step setup and keeps the window open.
if "%~1"=="" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0flito.ps1" setup
  echo.
  pause
  exit /b
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0flito.ps1" %*
exit /b %ERRORLEVEL%
