@echo off
rem wslgpu.cmd - runs a Linux GPU program in WSL through tools/gpu.sh; made to be started by gpu.ps1, which
rem then holds the Windows GPU lock around it:  pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd <program> [args]
rem gpu.ps1 would take wsl.exe's own -d and -- as its parameters; here they are out of its sight.
rem NIBBLER_WSL_DISTRO names the distribution (default Ubuntu-24.04), NIBBLER_GPU_SEC the Linux side's time limit (default 110).
setlocal
if not defined NIBBLER_WSL_DISTRO set "NIBBLER_WSL_DISTRO=Ubuntu-24.04"
if not defined NIBBLER_GPU_SEC set "NIBBLER_GPU_SEC=110"
wsl.exe -d %NIBBLER_WSL_DISTRO% --cd "%~dp0." -- bash ./gpu.sh -t %NIBBLER_GPU_SEC% %*
exit /b %ERRORLEVEL%
