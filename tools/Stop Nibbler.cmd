@echo off
title Stop Nibbler
where pwsh >nul 2>nul
if errorlevel 1 (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop-nibbler.ps1" %*
) else (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop-nibbler.ps1" %*
)
echo.
pause
