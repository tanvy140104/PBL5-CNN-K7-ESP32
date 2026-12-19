@echo off
setlocal
cd /d "%~dp0"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
echo Dang nap CNN K7. Mo http://127.0.0.1:8765 khi thay server san sang.
"CNN\.venv\Scripts\python.exe" -B -X utf8 integration\local_server.py %*
if errorlevel 1 pause
