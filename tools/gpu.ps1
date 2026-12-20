# Runs ONE GPU program at a time on this machine and stops it when it takes too long.
# Every program that opens a CUDA context goes through this script: two at once would spoil each other's
# timings and can run the GPU share out of memory.
#
# usage: pwsh -File tools\gpu.ps1 [-TimeoutSec 75] <exe> [arguments ...]
# exit code: the program's own; 124 when it was stopped after the timeout.
# Every run is noted in build\gpu-jobs.log (start time, seconds waited for the GPU, seconds run, exit code, command).
param(
    [int]$TimeoutSec = 75,
    [Parameter(Mandatory, Position = 0)][string]$Exe,
    [Parameter(ValueFromRemainingArguments)][string[]]$Rest
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$log = Join-Path $root 'build\gpu-jobs.log'
$mutex = [System.Threading.Mutex]::new($false, 'nibbler-gpu')
$held = $false
$code = 1
$waited = [Diagnostics.Stopwatch]::StartNew()
try {
    try { $held = $mutex.WaitOne() } catch [System.Threading.AbandonedMutexException] { $held = $true }
    $waitSec = [int]$waited.Elapsed.TotalSeconds
    # CUDA's DLL folders: a copy in %USERPROFILE%\cuda-13.5 if there is one, else the toolkit NVIDIA's installer set up
    $cuda = Join-Path $env:USERPROFILE 'cuda-13.5'
    if (-not (Test-Path -LiteralPath $cuda) -and $env:CUDA_PATH_V13_5) { $cuda = $env:CUDA_PATH_V13_5 }
    $env:PATH = "$cuda\bin\arm64;$cuda\bin;" + $env:PATH
    $psi = [System.Diagnostics.ProcessStartInfo]::new((Resolve-Path $Exe).Path)
    foreach ($a in $Rest) { $psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false
    $started = Get-Date
    $run = [Diagnostics.Stopwatch]::StartNew()
    $p = [System.Diagnostics.Process]::Start($psi)
    if ($p.WaitForExit($TimeoutSec * 1000)) {
        $code = $p.ExitCode
    } else {
        $p.Kill($true)
        $p.WaitForExit()
        $code = 124
        [Console]::Error.WriteLine("gpu.ps1: stopped after $TimeoutSec s")
    }
    $line = '{0:yyyy-MM-dd HH:mm:ss}  waited {1,3} s  ran {2,5:N1} s  exit {3,3}  {4} {5}' -f $started, $waitSec,
        $run.Elapsed.TotalSeconds, $code, $Exe, ($Rest -join ' ')
    try { Add-Content -Path $log -Value $line -Encoding utf8 } catch { }
} finally {
    if ($held) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
exit $code
