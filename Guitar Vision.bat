@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m guitar_vision.app
if errorlevel 1 (
    echo.
    echo App exited with an error. Press any key to close.
    pause >nul
)
