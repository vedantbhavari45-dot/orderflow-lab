@echo off
setlocal
REM Launch OrderFlow Lab in the default browser.
cd /d "%~dp0"

REM If the server is already running (e.g. started at logon), just open it.
curl -s --max-time 2 http://127.0.0.1:8501/_stcore/health | findstr /i "ok" >nul
if not errorlevel 1 (
    echo OrderFlow Lab is already running - opening http://127.0.0.1:8501
    start "" "http://127.0.0.1:8501"
    exit /b 0
)

python -m streamlit run app.py
pause
