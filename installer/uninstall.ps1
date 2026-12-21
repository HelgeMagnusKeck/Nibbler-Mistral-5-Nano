# uninstall.ps1 - removes Nibbler: stops its server, removes the shortcuts and the program files, and the model
# files too if asked (they are kept by default, so a new install needs no download). It removes only what the
# installer put there, and only in the install folder: a model folder outside it (settings.json "modelDir") is never
# touched. "Uninstall Nibbler.cmd" runs a copy of it from %TEMP%, so it can remove its own folder.
# Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   uninstall.ps1                        the installation this script is in, else %LOCALAPPDATA%\Nibbler; asks
#   uninstall.ps1 -Target D:\Nibbler     another installation
#   uninstall.ps1 -KeepModels            keep the model files without asking; -RemoveModels: remove them too
#   uninstall.ps1 -Unattended            ask nothing (keeps the models, leaves a busy server running)
#   uninstall.ps1 -Force                 stop the server even when it is working on requests
param(
    [string]$Target = '',
    [switch]$KeepModels,
    [switch]$RemoveModels,
    [switch]$Unattended,
    [switch]$Force
)

$ErrorActionPreference = 'Continue'
# What install.ps1 copies to the install folder, besides bin\ and logs\
$ProgramFiles = @('start-nibbler.ps1', 'stop-nibbler.ps1', 'banner.ps1', 'Start Nibbler.cmd', 'Stop Nibbler.cmd',
                  'uninstall.ps1', 'Uninstall Nibbler.cmd', 'models.json', 'LICENSE', 'THIRD-PARTY-NOTICES.md',
                  'package.json', 'INSTALL.txt', 'nibbler.ico', 'settings.json', 'settings.json.bad')

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
$CanAsk = -not $Unattended
try { if ([Console]::IsInputRedirected) { $CanAsk = $false } } catch { }
function Ask([string]$Question, [bool]$Default) {
    if (-not $CanAsk) { return $Default }
    $hint = if ($Default) { '[Y/n]' } else { '[y/N]' }
    try { $a = Read-Host "$Question $hint" } catch { return $Default }
    if ([string]::IsNullOrWhiteSpace($a)) { return $Default }
    return $a.Trim().ToLowerInvariant().StartsWith('y')
}
# The address a server listens on as the host of a URL on this machine, as start-nibbler.ps1's $pollHost: the loopback
# for the addresses that take every interface (0.0.0.0, "::") and for localhost; any other address is the only one the
# server answers on, so it is asked itself
function Get-UrlHost([string]$Listen) {
    if ($Listen -in '', '0.0.0.0', '::', 'localhost') { '127.0.0.1' } elseif ($Listen -like '*:*') { "[$Listen]" } else { $Listen }
}
function Test-Install([string]$Dir) {
    (Test-Path -LiteralPath (Join-Path $Dir 'settings.json')) -or (Test-Path -LiteralPath (Join-Path $Dir 'bin\nibbler.exe'))
}

if (-not $Target) {
    $Target = if ($PSScriptRoot -and (Test-Install $PSScriptRoot)) { $PSScriptRoot } else { Join-Path $env:LOCALAPPDATA 'Nibbler' }
}
$TargetFull = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Target).TrimEnd('\', '.')
if (-not (Test-Install $TargetFull)) { Say "No Nibbler installation in $TargetFull (no settings.json, no bin\nibbler.exe)." Red; exit 1 }
Set-Location -LiteralPath $env:TEMP   # a shell sitting in the folder would keep it from being removed
Say ''
Say "Removing Nibbler from $TargetFull" White

# ---- Stop the server (every nibbler.exe of this installation) ----------------------------------------------------
$exe = Join-Path $TargetFull 'bin\nibbler.exe'
$procs = @(Get-Process nibbler -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path -eq $exe })
# /slots wants the API key when settings.json has one
$headers = @{}
try {
    $key = (Get-Content -Raw -LiteralPath (Join-Path $TargetFull 'settings.json') -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop).apiKey
    if ($key) { $headers['Authorization'] = "Bearer $key" }
} catch { }
foreach ($p in $procs) {
    # one listening socket per port: its address is where the server answers (a LAN address: not on 127.0.0.1)
    $sockets = @(Get-NetTCPConnection -State Listen -OwningProcess $p.Id -ErrorAction SilentlyContinue | Sort-Object LocalPort -Unique)
    $ports = @($sockets | ForEach-Object { $_.LocalPort })
    $busy = 0
    foreach ($c in $sockets) {
        # through a variable: Invoke-RestMethod hands the whole JSON array on as one object, and is_processing of an
        # array of slots is a non-empty list (true) even when every slot is idle
        $url = "http://{0}:{1}/slots" -f (Get-UrlHost "$($c.LocalAddress)"), $c.LocalPort
        try { $slots = Invoke-RestMethod -TimeoutSec 3 -Headers $headers $url; $busy += @($slots | Where-Object { $_.is_processing }).Count } catch { }
    }
    if ($busy -and -not $Force) {
        if (-not (Ask ("Nibbler (PID {0}) is working on {1} request(s). Stop it anyway?" -f $p.Id, $busy) $false)) {
            Say 'Nothing was removed. Stop Nibbler when it is idle (or use -Force), then uninstall again.' Yellow
            exit 1
        }
    }
    Say ("  stopping Nibbler (PID {0}, port {1})" -f $p.Id, ($ports -join ', '))
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    [void]$p.WaitForExit(15000)
    foreach ($port in $ports) {
        Get-Process pwsh, powershell, cmd -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "*Nibbler server :$port*" } |
            Stop-Process -Force -ErrorAction SilentlyContinue
    }
}
if (@(Get-Process nibbler -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }).Count) {
    Say 'Nibbler is still running; nothing was removed.' Red
    exit 1
}

# ---- Keep the models? --------------------------------------------------------------------------------------------
# Every file models.json names: "files", and each checkpoint it offers (whichever one is installed)
$Files = @()
try {
    $manifest = Get-Content -Raw -LiteralPath (Join-Path $TargetFull 'models.json') | ConvertFrom-Json
    $seen = @{}
    foreach ($f in @($manifest.files) + @($manifest.checkpoints.choices | ForEach-Object { $_.files })) {
        if (-not $f) { continue }
        $k = ('{0}\{1}' -f $f.dir, $f.name).ToLowerInvariant()
        if (-not $seen.ContainsKey($k)) { $seen[$k] = $true; $Files += $f }
    }
} catch { }
# The model folder, read before settings.json goes: it is outside the installation and stays
$modelFolder = ''
try { $modelFolder = [string](Get-Content -Raw -LiteralPath (Join-Path $TargetFull 'settings.json') -ErrorAction Stop | ConvertFrom-Json).modelDir } catch { }
$modelsDir = Join-Path $TargetFull 'models'
# RadixArk's checkpoint (11 shards), which earlier versions installed: models.json no longer names its shards, so the
# ones still in the install folder (a switch to NVIDIA's that did not finish) are told by their names
$cpDir = 'qwen4-nvfp4'
try { if ($manifest.checkpoints.dir) { $cpDir = [string]$manifest.checkpoints.dir } } catch { }
$old = @{}
foreach ($x in @(Get-ChildItem -LiteralPath (Join-Path $modelsDir $cpDir) -File -Force -ErrorAction SilentlyContinue)) {
    if ($x.Name -match '^(model-\d{5}-of-00011\.safetensors)(\.part)?$' -and -not $old.ContainsKey($Matches[1])) {
        $old[$Matches[1]] = $true; $Files += [pscustomobject]@{ dir = $cpDir; name = $Matches[1] }
    }
}
$modelBytes = [double]0
foreach ($f in $Files) {
    $i = Get-Item -LiteralPath (Join-Path $modelsDir ('{0}\{1}' -f $f.dir, $f.name)) -ErrorAction SilentlyContinue
    if ($i) { $modelBytes += $i.Length }
}
$remove = $false
if ($RemoveModels -and -not $KeepModels) { $remove = $true }
elseif (-not $KeepModels -and $modelBytes -gt 0) {
    $remove = Ask ("Remove the model files too ({0:N1} GB)? Kept, a new install takes them without downloading." -f ($modelBytes / 1GB)) $false
}

# ---- Shortcuts (only those that point into this installation) ----------------------------------------------------
$sh = New-Object -ComObject WScript.Shell
function Remove-Shortcut([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $to = $sh.CreateShortcut($Path).TargetPath
    if ($to -and $to.StartsWith($TargetFull + '\', [StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $Path -Force
        Say "  removed  $Path"
    }
}
$menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'Nibbler'
foreach ($n in 'Start Nibbler.lnk', 'Stop Nibbler.lnk', 'Uninstall Nibbler.lnk') { Remove-Shortcut (Join-Path $menu $n) }
$url = Join-Path $menu 'Nibbler Dashboard.url'
if ((Test-Path -LiteralPath $url) -and -not @(Get-ChildItem -LiteralPath $menu -Filter *.lnk).Count) {
    Remove-Item -LiteralPath $url -Force
    Say "  removed  $url"
}
if ((Test-Path -LiteralPath $menu) -and -not @(Get-ChildItem -LiteralPath $menu -Force).Count) { Remove-Item -LiteralPath $menu -Force }
$desk = [Environment]::GetFolderPath('Desktop')
foreach ($n in 'Start Nibbler.lnk', 'Stop Nibbler.lnk') { Remove-Shortcut (Join-Path $desk $n) }
# The sign-in entry runs powershell.exe, so it is matched by the start script it names
$startup = Join-Path ([Environment]::GetFolderPath('Startup')) 'Start Nibbler.lnk'
if ((Test-Path -LiteralPath $startup) -and
    $sh.CreateShortcut($startup).Arguments.IndexOf(('"{0}"' -f (Join-Path $TargetFull 'start-nibbler.ps1')), [StringComparison]::OrdinalIgnoreCase) -ge 0) {
    Remove-Item -LiteralPath $startup -Force
    Say "  removed  $startup"
}

# ---- Program files -----------------------------------------------------------------------------------------------
# bin\ whole: nibbler.exe and any DLL that ships with it
foreach ($d in 'bin', 'logs') {
    $p = Join-Path $TargetFull $d
    if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Recurse -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $p) { Say "  note     $d\ could not be removed completely: a program has a file in it open" Yellow }
}
foreach ($n in $ProgramFiles) {
    $p = Join-Path $TargetFull $n
    if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue }
}
Say '  removed  the program files'

# ---- Model files -------------------------------------------------------------------------------------------------
# transfers of an interrupted install into this folder
Get-BitsTransfer -ErrorAction SilentlyContinue | Where-Object {
    $_.DisplayName -like 'Nibbler *' -and @($_.FileList | Where-Object { $_.LocalName.StartsWith($modelsDir + '\', [StringComparison]::OrdinalIgnoreCase) }).Count
} | Remove-BitsTransfer -ErrorAction SilentlyContinue
if ($remove) {
    foreach ($f in $Files) {
        $p = Join-Path $modelsDir ('{0}\{1}' -f $f.dir, $f.name)
        foreach ($x in $p, "$p.part") { if (Test-Path -LiteralPath $x) { Remove-Item -LiteralPath $x -Force } }
    }
    $cache = Join-Path $modelsDir '.verified.json'
    if (Test-Path -LiteralPath $cache) { Remove-Item -LiteralPath $cache -Force }
    foreach ($d in @($Files | ForEach-Object { [string]$_.dir } | Sort-Object -Unique)) {
        $p = Join-Path $modelsDir $d
        if ((Test-Path -LiteralPath $p) -and -not @(Get-ChildItem -LiteralPath $p -Force).Count) { Remove-Item -LiteralPath $p -Force }
    }
    if ((Test-Path -LiteralPath $modelsDir) -and -not @(Get-ChildItem -LiteralPath $modelsDir -Force).Count) { Remove-Item -LiteralPath $modelsDir -Force }
    Say ('  removed  the model files ({0:N1} GB)' -f ($modelBytes / 1GB))
} elseif ($modelBytes -gt 0) {
    Say ('  kept     the model files in {0} ({1:N1} GB)' -f $modelsDir, ($modelBytes / 1GB))
}
if ($modelFolder -and (Test-Path -LiteralPath $modelFolder -PathType Container)) {
    Say "  kept     the model folder ${modelFolder}: it is outside the installation; delete it yourself if you no longer need it"
}

if ((Test-Path -LiteralPath $TargetFull) -and -not @(Get-ChildItem -LiteralPath $TargetFull -Force).Count) {
    Remove-Item -LiteralPath $TargetFull -Force -ErrorAction SilentlyContinue
}
Say ''
if (Test-Path -LiteralPath $TargetFull) {
    $left = @(Get-ChildItem -LiteralPath $TargetFull -Force | ForEach-Object { $_.Name })
    Say ("Nibbler is removed; {0} keeps: {1}" -f $TargetFull, ($left -join ', ')) Green
} else {
    Say 'Nibbler is removed.' Green
}
exit 0
