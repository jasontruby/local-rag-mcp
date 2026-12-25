@echo off
setlocal
set "URL=http://127.0.0.1:8765/worker"
if exist "C:\Program Files\Google\Chrome\Application\chrome.exe" (
    start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" "%URL%"
) else if exist "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe" (
    start "" "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe" "%URL%"
) else (
    start "" "%URL%"
)
echo Opened %URL% - keep that Chrome tab open so your phone can use Gemini Nano over Tailscale.
