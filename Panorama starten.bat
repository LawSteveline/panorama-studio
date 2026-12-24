@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PATH=C:\msys64\ucrt64\bin;%PATH%"
"build\bin\PanoramaStudio.exe"
if errorlevel 1 pause
