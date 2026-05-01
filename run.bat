@echo off
setlocal

cd /d "%~dp0"

set PYTHON_EXE=python
if exist ".venv\Scripts\python.exe" (
  set PYTHON_EXE=.venv\Scripts\python.exe
)

echo [GreyNOC] Launching local GreyNOC desktop UI...
"%PYTHON_EXE%" -m benchmark_engine.ui
if errorlevel 1 exit /b 1

endlocal
