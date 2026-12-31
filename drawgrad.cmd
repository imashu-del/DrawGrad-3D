@echo off
setlocal
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0drawgrad.py" %*
) else (
    python "%~dp0drawgrad.py" %*
)
exit /b %ERRORLEVEL%
