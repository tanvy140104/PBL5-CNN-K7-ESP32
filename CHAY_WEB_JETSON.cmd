@echo off
setlocal
cd /d "%~dp0"
"CNN\.venv\Scripts\python.exe" -B -X utf8 integration\local_server.py --monitor-only
if errorlevel 1 pause
