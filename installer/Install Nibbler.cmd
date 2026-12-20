@echo off
rem Installs Nibbler: runs install.ps1 next to this file (pwsh if installed, else Windows PowerShell).
rem Options pass through, e.g. "Install Nibbler.cmd" -Target D:\Nibbler; set NIBBLER_NO_PAUSE=1 to skip the pause.
title Install Nibbler
where pwsh >nul 2>nul
if errorlevel 1 (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
) else (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
)
set NIBBLER_EXIT=%errorlevel%
echo.
if not defined NIBBLER_NO_PAUSE pause
exit /b %NIBBLER_EXIT%
