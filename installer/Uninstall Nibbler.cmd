@echo off
rem Removes Nibbler: runs a copy of uninstall.ps1 from %TEMP%, so it can remove this folder and this file.
rem Options pass through (-KeepModels, -RemoveModels, -Force); set NIBBLER_NO_PAUSE=1 to skip the pause.
title Uninstall Nibbler
set "NIBBLER_PS=powershell.exe"
where pwsh >nul 2>nul && set "NIBBLER_PS=pwsh"
copy /y "%~dp0uninstall.ps1" "%TEMP%\nibbler-uninstall.ps1" >nul
cd /d "%TEMP%"
rem One block to the end: cmd reads it whole, so it finishes even after this file is gone. "(goto) 2>nul" ends
rem the batch without reading this file again; "cmd /c exit N" then hands on the uninstaller's exit code.
(
    "%NIBBLER_PS%" -NoProfile -ExecutionPolicy Bypass -File "%TEMP%\nibbler-uninstall.ps1" -Target "%~dp0." %*
    if errorlevel 1 (set "NIBBLER_FAIL=1") else (set "NIBBLER_FAIL=")
    echo.
    if not defined NIBBLER_NO_PAUSE pause
    del "%TEMP%\nibbler-uninstall.ps1" >nul 2>nul
    if defined NIBBLER_FAIL ((goto) 2>nul & cmd /c exit 1) else ((goto) 2>nul & cmd /c exit 0)
)
