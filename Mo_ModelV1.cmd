@echo off
cd /d "%~dp0"
python -m scripts.install_live_assets
if errorlevel 1 goto end
echo Truy cap http://127.0.0.1:8874 sau khi ModelV1 san sang.
python -m scripts.run_vsl_live
:end
pause
