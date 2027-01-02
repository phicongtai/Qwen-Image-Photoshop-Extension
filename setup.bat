@echo off
setlocal enabledelayedexpansion

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

REM Pause at exit only when double-clicked from Windows Explorer (never hang CLI runs)
if "%~1"=="" (
    echo(!CMDCMDLINE! | findstr /I /L /C:"/c \"\"%~f0\"" >nul 2>&1
    if not errorlevel 1 (
        echo.
        pause
    )
)

endlocal & exit /b %EXIT_CODE%
