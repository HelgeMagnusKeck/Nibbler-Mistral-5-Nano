# stop-nano.ps1 - stops the Mistral 5 Nano server start-nano.ps1 started, and only that one: the process it recorded
# (PID, start time and path must all match, so another nibbler.exe on this PC is never touched), then its window.
# A server still working on requests keeps running unless -Force is given. Windows PowerShell 5.1 and pwsh.
#   stop-nano.ps1                the server start-nano.ps1 started on port 8085
#   stop-nano.ps1 -Port 8086
#   stop-nano.ps1 -Force         also when requests are running
param(
    [int]$Port = 8085,
    [switch]$Force
)

$PidFile = Join-Path ([IO.Path]::GetTempPath()) "nibbler-nano-$Port.json"
if (-not (Test-Path $PidFile)) { Write-Host "No server started by start-nano.ps1 is recorded for port $Port." -ForegroundColor Yellow; exit 0 }
try { $rec = Get-Content -Raw $PidFile | ConvertFrom-Json -ErrorAction Stop }
catch { Write-Host "$PidFile is not readable; nothing stopped." -ForegroundColor Red; exit 1 }

# The recorded process, if it is still the one start-nano.ps1 started (a PID can be reused by another program): the
# start time as UTC ticks (a number: ConvertFrom-Json would turn a date text into a local DateTime).
function Get-Recorded([int]$Id, [long]$StartTicks, [string[]]$Names, [string]$Path) {
    $p = Get-Process -Id $Id -ErrorAction SilentlyContinue
    if (-not $p -or $Names -notcontains $p.ProcessName) { return $null }
    try { if ($p.StartTime.ToUniversalTime().Ticks -ne $StartTicks) { return $null } } catch { return $null }
    if ($Path -and $p.Path -ne $Path) { return $null }
    return $p
}
$server = Get-Recorded ([int]$rec.pid) ([long]$rec.start_ticks) @('nibbler') ([string]$rec.exe)
$window = Get-Recorded ([int]$rec.window_pid) ([long]$rec.window_start_ticks) @('pwsh', 'powershell') ''

if (-not $server) {
    Write-Host "The server recorded for port $Port (PID $($rec.pid)) is no longer running; nothing to stop." -ForegroundColor Yellow
    if ($window) { Stop-Process -Id $window.Id -Force -ErrorAction SilentlyContinue }   # its window, left open
    Remove-Item $PidFile -ErrorAction SilentlyContinue
    exit 0
}

# Requests in progress? (/slots answers without a key from this PC)
if (-not $Force) {
    $busy = @()
    try {
        $slots = Invoke-RestMethod -TimeoutSec 3 "http://127.0.0.1:$Port/slots"
        $busy = @($slots | Where-Object { $_.is_processing })
    } catch { }
    if ($busy.Count) {
        Write-Host "The server is working on $($busy.Count) request(s); it keeps running. Use -Force to stop it anyway." -ForegroundColor Yellow
        foreach ($s in $busy) { Write-Host ("  slot {0}: {1}, {2} tokens written" -f $s.id, $s.state, $s.generated) }
        exit 1
    }
}

Write-Host "Stopping Mistral 5 Nano on port $Port (PID $($server.Id), $($server.Path)) ..."
# The clean stop first: the server's named event, its stand-in for Linux's SIGTERM (it ends the requests, and with
# --kv-disk-dir writes the cached conversations, a few seconds); killed if it has not ended in 30 s, and at once for a
# server older than the event or still loading
$asked = $false
try {
    $ev = [System.Threading.EventWaitHandle]::OpenExisting("Local\nibbler-stop-$($server.Id)")
    $asked = $ev.Set()
    $ev.Dispose()
} catch { }
if (-not $asked -or -not $server.WaitForExit(30000)) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
[void]$server.WaitForExit(15000)
if ($window -and -not $window.HasExited) { Stop-Process -Id $window.Id -Force -ErrorAction SilentlyContinue }
if (Get-Process -Id $server.Id -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -eq 'nibbler' }) {
    Write-Host "The server is still running." -ForegroundColor Red
    exit 1
}
Remove-Item $PidFile -ErrorAction SilentlyContinue
Write-Host "Stopped; its GPU memory is free." -ForegroundColor Green
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpu = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($gpu) {
        $used, $total = $gpu -split ',\s*'
        Write-Host ("GPU memory in use now: {0:N1} of {1:N0} GB" -f ([double]$used / 1024), ([double]$total / 1024))
    }
}
