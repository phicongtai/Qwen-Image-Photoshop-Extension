@echo off
setlocal enabledelayedexpansion

REM Dynamically resolve project root relative to this script (scripts\..)
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"

REM Prefer project-local virtual environment Python; fall back to PATH python
set "PYTHON_EXE=%PROJECT_ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

"%PYTHON_EXE%" --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python executable not found. Run scripts\setup_portable.ps1 first.
    exit /b 1
)

REM Resolve BACKEND_HOST and BACKEND_PORT from backend config (.env + env vars)
set "BACKEND_HOST=127.0.0.1"
set "BACKEND_PORT=8765"
set "PYTHONPATH=%PROJECT_ROOT%\backend;%PYTHONPATH%"
set "BIND_TMP=%TEMP%\qwen_backend_bind_%RANDOM%.txt"

"%PYTHON_EXE%" -c "from app.config import get_settings; s = get_settings(); print(s.backend_host + '|' + str(s.backend_port))" > "%BIND_TMP%" 2>nul
if exist "%BIND_TMP%" (
    for /f "usebackq tokens=1,2 delims=|" %%A in ("%BIND_TMP%") do (
        if not "%%A"=="" set "BACKEND_HOST=%%A"
        if not "%%B"=="" set "BACKEND_PORT=%%B"
    )
    del /q "%BIND_TMP%" >nul 2>&1
)

echo === Starting Qwen-Image Local Backend ===
echo Project Root : %PROJECT_ROOT%
echo Python       : %PYTHON_EXE%
echo Bind Address : !BACKEND_HOST!:!BACKEND_PORT!

"%PYTHON_EXE%" -u -m uvicorn app.main:app --app-dir "%PROJECT_ROOT%\backend" --host "!BACKEND_HOST!" --port "!BACKEND_PORT!" %*
endlocal
