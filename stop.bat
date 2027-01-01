@echo off
setlocal
REM Stop a locally running OrderFlow Lab server (port 8501).
set "found="
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /r /c:":8501 .*LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
    set "found=1"
)
if defined found (
    echo OrderFlow Lab server stopped.
) else (
    echo No OrderFlow Lab server is listening on port 8501.
)
