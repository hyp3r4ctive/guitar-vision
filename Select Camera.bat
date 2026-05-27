@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe scripts\select_camera.py
echo.
pause
