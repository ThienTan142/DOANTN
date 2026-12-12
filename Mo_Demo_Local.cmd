@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "WEB=.state\web\local_m3_original_v1\dist"
if not exist "%WEB%\index.html" (
  echo Khong tim thay thu muc web DOANTN.
  pause
  exit /b 1
)
powershell.exe -NoProfile -Command "$free=[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024); Write-Host ('RAM trong: ' + $free + ' MiB'); if ($free -lt 768) {exit 1}"
if errorlevel 1 (
  echo Can toi thieu 768 MiB RAM trong. Hay giai phong RAM va mo lai.
  pause
  exit /b 1
)
echo Khi may chu san sang, mo http://127.0.0.1:8624/
echo Giu cua so nay mo trong khi demo. Nhan Ctrl+C de dung.
python -m http.server 8624 --bind 127.0.0.1 --directory "%WEB%"
if errorlevel 1 pause
