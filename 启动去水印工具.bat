@echo off
chcp 65001 >nul
set "PY=C:\Users\admin\.workbuddy\binaries\python\envs\watermark\Scripts\pythonw.exe"
set "SCRIPT=%~dp0watermark_tool.py"
if exist "%PY%" (
    start "" "%PY%" "%SCRIPT%"
) else (
    echo [ERROR] Python environment not found:
    echo   %PY%
    pause
)
