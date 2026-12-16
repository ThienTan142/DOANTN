@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if not exist "checkpoints\model\model.pt" (
  echo Missing private E22 files. See README.md for setup.
  exit /b 1
)
"%PY%" -m scripts.run_vsl_live
