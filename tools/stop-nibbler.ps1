# Stops the Nibbler server on a port, which frees its GPU memory, and closes its window.
# A server that is still working on requests is left running unless -Force is given.
# Runs in Windows PowerShell 5.1 and pwsh.
#   stop-nibbler.ps1               the server on port 8085
#   stop-nibbler.ps1 -Force        also when requests are running
#   stop-nibbler.ps1 -Port 8086
# Installed by installer\install.ps1 (bin\nibbler.exe next to this script): the port from settings.json unless -Port.
param(
    [int]$Port = 8085,
    [switch]$Force
)

$settingsFile = Join-Path $PSScriptRoot 'settings.json'
$apiKey = ''
if ((Test-Path (Join-Path $PSScriptRoot 'bin\nibbler.exe')) -and (Test-Path $settingsFile)) {
    try {
        $s = Get-Content -Raw $settingsFile | ConvertFrom-Json -ErrorAction Stop
        if ($s.port -and -not $PSBoundParameters.ContainsKey('Port')) { $Port = [int]$s.port }
        if ($s.apiKey) { $apiKey = [string]$s.apiKey }
    } catch { }
}
# The address a server listens on as the host of a URL on this machine, as start-nibbler.ps1's $pollHost: the loopback
# for the addresses that take every interface (0.0.0.0, "::") and for localhost; any other address is the only one the
# server answers on, so it is asked itself
function Get-UrlHost([string]$Listen) {
    if ($Listen -in '', '0.0.0.0', '::', 'localhost') { '127.0.0.1' } elseif ($Listen -like '*:*') { "[$Listen]" } else { $Listen }
}

$owner = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
$p = if ($owner) { Get-Process -Id $owner.OwningProcess -ErrorAction SilentlyContinue } else { $null }
if (-not $p -or $p.ProcessName -ne 'nibbler') {
    if ($p) { Write-Host "Port $Port belongs to $($p.ProcessName) (PID $($p.Id)), not to Nibbler." -ForegroundColor Yellow }
    else { Write-Host "Nibbler is not running on port $Port." -ForegroundColor Yellow }
    # a window left from a server that ended by itself
    Get-Process pwsh, powershell, cmd -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "*Nibbler server :$Port*" } |
        Stop-Process -Force -ErrorAction SilentlyContinue
    exit 0
}

# Requests in progress? Asked on the address the server listens on (one bound to a LAN address does not answer on
# 127.0.0.1), with settings.json's API key when there is one (the server then wants it for /slots too)
if (-not $Force) {
    $busy = @()
    try {
        $headers = @{}
        if ($apiKey) { $headers['Authorization'] = "Bearer $apiKey" }
        $slots = Invoke-RestMethod -TimeoutSec 3 -Headers $headers ("http://{0}:{1}/slots" -f (Get-UrlHost "$($owner.LocalAddress)"), $Port)
        $busy = @($slots | Where-Object { $_.is_processing })
    } catch { }
    if ($busy.Count) {
        Write-Host "Nibbler is working on $($busy.Count) request(s); it keeps running. Use -Force to stop it anyway." -ForegroundColor Yellow
        foreach ($s in $busy) { Write-Host ("  slot {0}: {1}, {2} tokens written" -f $s.id, $s.state, $s.generated) }
        exit 1
    }
}

Write-Host "Stopping Nibbler on port $Port (PID $($p.Id), $($p.Path)) ..."
Stop-Process -Id $p.Id -Force
[void]$p.WaitForExit(15000)
Get-Process pwsh, powershell, cmd -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "*Nibbler server :$Port*" } |
    Stop-Process -Force -ErrorAction SilentlyContinue
if (Get-Process -Id $p.Id -ErrorAction SilentlyContinue) {
    Write-Host "Nibbler is still running." -ForegroundColor Red
    exit 1
}
Write-Host "Nibbler stopped; its GPU memory is free." -ForegroundColor Green
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpu = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($gpu) {
        $used, $total = $gpu -split ',\s*'
        Write-Host ("GPU memory in use now: {0:N1} of {1:N0} GB" -f ([double]$used / 1024), ([double]$total / 1024))
    }
}
