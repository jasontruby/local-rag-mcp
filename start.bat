@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)
echo Starting Local RAG Library at http://127.0.0.1:8765
echo Press Ctrl+C to stop.
"%PY%" -m raglib.cli serve
