@echo off
cd /d "%~dp0"
if not exist ".venv-wave\Scripts\python.exe" (
  echo GUI environment missing. See README_V3.md
  pause
  exit /b 1
)
".venv-wave\Scripts\python.exe" studio_qt.py %*
if errorlevel 1 pause
