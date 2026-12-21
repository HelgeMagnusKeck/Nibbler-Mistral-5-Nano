# install_memory_tests.ps1 - the installer's memory check (installer/install.ps1) without installing anything and
# without the GPU: the file parses and is plain ASCII, its share arithmetic (the server's rule, src/engine/memplan.cpp)
# gives the reported machines' answers and the server's own --plan answer, and --plan's runner, arguments and verdicts
# work. The functions are taken from install.ps1 by its syntax tree, so the installer itself never runs.
#   pwsh -File tests\installer\install_memory_tests.ps1        (and powershell.exe -File ..., as the installer runs in both)
param([string]$Installer = '')

$ErrorActionPreference = 'Stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
$script:checks = 0; $script:fails = 0
function Expect([bool]$Ok, [string]$What) {
    $script:checks++
    if ($Ok) { Write-Host "  ok    $What" } else { $script:fails++; Write-Host "  FAIL  $What" -ForegroundColor Red }
}
function Has([string]$Text, [string]$Part) { return $Text.IndexOf($Part, [StringComparison]::Ordinal) -ge 0 }

if (-not $Installer) { $Installer = Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'installer\install.ps1' }
Write-Host ("install.ps1, PowerShell {0} {1}" -f $PSVersionTable.PSEdition, $PSVersionTable.PSVersion)

# ---- The file -------------------------------------------------------------------------------------------------------
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Installer, [ref]$tokens, [ref]$errors)
Expect ($errors.Count -eq 0) ("parses without errors ({0})" -f $(if ($errors.Count) { $errors[0].Message } else { 'none' }))
$bytes = [IO.File]::ReadAllBytes($Installer)
Expect (@($bytes | Where-Object { $_ -gt 127 }).Count -eq 0) 'plain ASCII (Windows PowerShell 5.1 reads a file without BOM as ANSI)'

# The functions and values the memory check uses, defined here from their source text
$names = 'GB', 'Initialize-Native', 'Get-SystemMemory', 'Get-ShareAdvice', 'Get-ShareAdviceText', 'Get-MemoryVerdict',
         'Get-PlanArguments', 'Invoke-NibblerPlan', 'ConvertFrom-Plan', 'Get-PlanVerdict'
$defs = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)
foreach ($name in $names) {
    $d = @($defs | Where-Object { $_.Name -eq $name }) | Select-Object -First 1
    Expect ([bool]$d) "defines $name"
    if ($d) { . ([scriptblock]::Create($d.Extent.Text)) }
}
foreach ($var in 'NativeSource', 'DeviceNeedGiB', 'PinnedNeedGiB') {
    $a = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
                       $n.Left -is [System.Management.Automation.Language.VariableExpressionAst] -and
                       $n.Left.VariablePath.UserPath -eq $var }, $true) | Select-Object -First 1
    Expect ([bool]$a) "sets `$$var"
    if ($a) { . ([scriptblock]::Create($a.Extent.Text)) }
}
if ($script:fails) { Write-Host "install_memory_tests: cannot go on without them" -ForegroundColor Red; exit 1 }

# ---- The share arithmetic on made-up machines (GiB; memplan_tests.cpp has the same machines) -------------------------
function Machine([double]$Share, [double]$Windows, [double]$Free, [double]$Segment, [double]$SharedUsed = 0.1, [double]$Installed = 128) {
    return [pscustomobject]@{ Share = $Share * 1GB; SharedSegment = $Segment * 1GB; SharedUsed = $SharedUsed * 1GB
                              RamTotal = $Windows * 1GB; RamFree = $Free * 1GB; RamInstalled = $Installed * 1GB }
}
function Test-Machine($M) {
    $adv = Get-ShareAdvice $M ($DeviceNeedGiB * 1GB) ($PinnedNeedGiB * 1GB)
    $text = Get-ShareAdviceText $M $adv
    $v = Get-MemoryVerdict $M $adv $text
    Write-Host ("        share {0:N2} GiB, Windows {1:N1}, free {2:N1}, segment {3:N2}: share {4}-{5} GB, {6}" -f ($M.Share / 1GB),
                ($M.RamTotal / 1GB), ($M.RamFree / 1GB), ($M.SharedSegment / 1GB), $adv.MinGB, $adv.MaxGB, $(if ($v.Warn) { 'warning' } else { 'fits' }))
    return [pscustomobject]@{ Advice = $adv; Text = $text; Verdict = $v }
}

Write-Host '128 GB machine, 96 GB share (the report: Windows 30.5 GiB, 17.5 free), shared GPU memory half of Windows'' RAM'
$r = Test-Machine (Machine 95.99 30.5 17.5 15.25)
Write-Host ("        [warn] Memory left to Windows: {0}`n               fix: {1}" -f $r.Verdict.Value, $r.Verdict.Fix) -ForegroundColor Yellow
Expect ($r.Verdict.Warn) '96 GB share: a warning'
Expect ($r.Advice.MaxGB -eq 80 -and $r.Advice.MinGB -eq 32) "96 GB share: a share of 32-80 GB fits (got $($r.Advice.MinGB)-$($r.Advice.MaxGB))"
Expect ((Has $r.Text 'at most 80 GB') -and (Has $r.Text '62 %') -and (Has $r.Text 'NVIDIA app > System > Advanced > GPU memory')) '96 GB share: the NVIDIA app''s setting, at most 80 GB, about 62 %'
Expect ((Has $r.Text 'Task Manager > Performance > GPU') -and (Has $r.Text 'restart the computer')) '96 GB share: restart, and how to see the share Windows applied'
Expect ($r.Verdict.Fix -eq $r.Text -and (Has $r.Verdict.Value 'at most 80 GB')) '96 GB share: the line names the largest share, the fix is the server''s sentence'

Write-Host '128 GB machine, 96 GB share, no shared GPU memory figure (the RAM alone)'
$r = Test-Machine (Machine 95.99 30.5 17.5 0)
Expect ($r.Verdict.Warn -and $r.Advice.MaxGB -ge 85 -and $r.Advice.MaxGB -le 92) "no segment figure: still a warning, at most ~90 GB (got $($r.Advice.MaxGB))"

Write-Host '128 GB machine, 64 GB share (this machine: Windows 62.48 GiB, shared GPU memory 46.48)'
$r = Test-Machine (Machine (68704796672 / 1GB) 62.48 50.0 46.48 0.11)
Expect (-not $r.Verdict.Warn -and $r.Text -eq '') '64 GB share: no warning, no advice'
Expect ($r.Advice.MinGB -eq 32 -and $r.Advice.MaxGB -ge 64) "64 GB share: within the range (got $($r.Advice.MinGB)-$($r.Advice.MaxGB))"
Expect (Has $r.Verdict.Value ('a GPU share of 32-{0} GB fits' -f $r.Advice.MaxGB)) '64 GB share: the line gives the range'

Write-Host '128 GB machine, 64 GB share, shared GPU memory half of Windows'' RAM'
$r = Test-Machine (Machine 63.99 64 50 32)
Expect (-not $r.Verdict.Warn) '64 GB share, half: no warning'

Write-Host '128 GB machine, 80 GB share (the report''s second try: Windows 46.5 GiB, 38 free), half'
$r = Test-Machine (Machine 79.99 46.5 38 23.25)
Expect (-not $r.Verdict.Warn -and $r.Advice.MaxGB -eq 80) "80 GB share: no warning, at most 80 GB (got $($r.Advice.MaxGB))"

Write-Host '64 GB machine (-MinRamGB 60), 32 GB share'
$r = Test-Machine (Machine 32 31 25 15.5 0.1 64)
Expect ($r.Verdict.Warn -and (Has $r.Text 'too little memory for the model') -and (Has $r.Verdict.Value 'too little memory')) '64 GB machine: a warning, too little memory for both'

Write-Host '128 GB machine, 24 GB share (too small: the share check fails, not this one)'
$r = Test-Machine (Machine 24 102 90 76)
Expect (-not $r.Verdict.Warn -and (Has $r.Text 'larger memory share')) '24 GB share: no warning here, the advice says larger'

# ---- The server's own answer: --plan's JSON -------------------------------------------------------------------------
# nibbler.exe --plan on this machine (2026-12-18, 64 GB share, the server's defaults: 512K context, 64 snapshots)
$plan64 = '{"format":1,"ok":true,"error":"","system":{"gpuShare":68704796672,"gpuShareUsed":1674891264,"sharedGpuMemory":49905668096,' +
          '"sharedGpuMemoryUsed":112623616,"ramTotal":67085537280,"ramFree":52134588416,"ramInstalled":137438953472},"need":{"device":45043726950.4,' +
          '"deviceWeights":23289275392.0,"deviceEngine":20036464640.0,"deviceVision":1717986918.4,"pinned":26930774016.0,"pinnedTables":21751857152.0,' +
          '"pinnedSnapshots":4994367488.0,"pinnedHostTier":0.0,"pinnedBuffers":184549376.0,"freeShare":65311918489.6,"pinnedRoom":49793044480.0},' +
          '"plan":{"kvGib":16.0,"kvAuto":true,"kvTokens":789504,"snapshots":64,"snapshotsAuto":true,"context":524288,"slots":8,"why":"..."},' +
          '"advice":{"minShareGb":32,"maxShareGb":86,"installedGib":128.0,"text":""}}'
Write-Host '--plan of this machine (64 GB share): the same arithmetic gives the server''s answer'
$p = $plan64 | ConvertFrom-Json
$c = ConvertFrom-Plan $p
# the server's advice counts the default snapshot pool (here the 64 it chose) and the KV pool at its 1 GiB floor
$adv = Get-ShareAdvice $c.Mem ([double]$p.need.device - ([double]$p.plan.kvGib - 1) * 1GB) ([double]$p.need.pinned)
Expect ($adv.MaxGB -eq [int]$p.advice.maxShareGb -and $adv.MinGB -eq [int]$p.advice.minShareGb) ("same range as the server: {0}-{1} GB (server {2}-{3})" -f $adv.MinGB, $adv.MaxGB, $p.advice.minShareGb, $p.advice.maxShareGb)
Expect ((Get-ShareAdviceText $c.Mem $adv) -eq '') 'no advice, as the server'
$v = Get-PlanVerdict $p
Write-Host "        [ok]   nibbler.exe --plan: $($v.Value)" -ForegroundColor Green
Expect (-not $v.Warn -and (Has $v.Value 'a GPU share of 32-86 GB fits') -and (Has $v.Value 'conversation cache')) 'verdict: fits, with the range and what the server takes'

Write-Host '--plan of the 96 GB machine (as the server refuses it)'
$text96 = 'Give the GPU a smaller memory share so Windows keeps more of the RAM: NVIDIA app > System > Advanced > GPU memory, at most 80 GB (about 62 % of the 128 GB of memory, where the slider shows a percentage; Windows then has about 48 GB), then restart the computer. The slider''s value and the share Windows applies can differ: after the restart, Task Manager > Performance > GPU should show at most 80 GB of dedicated GPU memory'
$p96 = [pscustomobject]@{ format = 1; ok = $false; error = "not enough memory that the GPU can map for the model: ... $text96"
    system = [pscustomobject]@{ gpuShare = 103068553216; gpuShareUsed = 3221225472; sharedGpuMemory = 16374562816; sharedGpuMemoryUsed = 107374182
                                ramTotal = 32749125632; ramFree = 18790481920; ramInstalled = 137438953472 }
    need = [pscustomobject]@{ device = 30e9; pinned = 24.4e9 }; plan = [pscustomobject]@{ kvGib = 16.0 }
    advice = [pscustomobject]@{ minShareGb = 32; maxShareGb = 80; installedGib = 128.0; text = $text96 } }
$v = Get-PlanVerdict $p96
Expect ($v.Warn -and $v.Fix -eq $text96 -and (Has $v.Value 'at most 80 GB')) 'verdict: a warning with the server''s advice'
# the same advice from the PowerShell arithmetic for these numbers, word for word
$m96 = (ConvertFrom-Plan $p96).Mem
$a96 = Get-ShareAdvice $m96 ($DeviceNeedGiB * 1GB) ($PinnedNeedGiB * 1GB)
Expect ((Get-ShareAdviceText $m96 $a96) -eq $text96) 'the installer''s sentence is the server''s, word for word'

Write-Host '--plan refusals without share advice'
$v = Get-PlanVerdict ('{"format":1,"ok":false,"error":"the checkpoint file x is missing"}' | ConvertFrom-Json)
Expect ($v.Warn -and $v.Fix -eq 'the checkpoint file x is missing') 'no plan (a missing file): a warning with the server''s message'
$low = $plan64 | ConvertFrom-Json
$low.ok = $false; $low.error = 'not enough free memory (RAM) for the model: ... Close other programs and start again'
$v = Get-PlanVerdict $low
Expect ($v.Warn -and (Has $v.Fix 'Close other programs')) 'share fits but RAM short now: a warning with the server''s message'

# ---- --plan's arguments from settings.json --------------------------------------------------------------------------
Write-Host 'settings.json to --plan''s arguments'
$defaults = [ordered]@{ port = 8085; ctx = 196608; slots = 8; listen = '127.0.0.1'; apiKey = '' }
$a = Get-PlanArguments $defaults 'C:\Some Folder\models'
Expect ($a -eq '--plan --models "C:\Some Folder\models" --ctx 196608 --slots 8') "the installer's defaults: $a"
$s = [ordered]@{ ctx = [int64]262144; slots = [int64]4 }
foreach ($prop in ('{"kvGib":12.5,"hostCacheGib":4,"promptChunk":16384,"kv8":true,"qsaKey16":true,"tablesGpu":true,"snapshots":8,"images":false,"imageCacheMib":256}' | ConvertFrom-Json).PSObject.Properties) { $s[$prop.Name] = $prop.Value }
$culture = [Threading.Thread]::CurrentThread.CurrentCulture
try { [Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::GetCultureInfo('de-DE'); $a = Get-PlanArguments $s 'C:\m' }
finally { [Threading.Thread]::CurrentThread.CurrentCulture = $culture }
Expect ($a -eq '--plan --models "C:\m" --ctx 262144 --slots 4 --kv-gib 12.5 --host-cache-gib 4 --prompt-chunk 16384 --kv8 --qsa-key16 --tables-gpu --snapshots 8 --no-vision --image-cache-mib 256') "every memory setting, a decimal point under de-DE: $a"
# Key16, wide copy rounds and the snapshot stride are on by default since 2026-12-20: off is said, 128 / 8192 kept
$s = [ordered]@{ ctx = [int64]196608; slots = [int64]8 }
foreach ($prop in ('{"qsaKey16":false,"copyWide":0,"snapStride":0}' | ConvertFrom-Json).PSObject.Properties) { $s[$prop.Name] = $prop.Value }
$a = Get-PlanArguments $s 'C:\m'
Expect ($a -eq '--plan --models "C:\m" --ctx 196608 --slots 8 --no-qsa-key16 --copy-wide 0 --snap-stride 0') "the memory options turned off: $a"
$s = [ordered]@{ ctx = [int64]196608; slots = [int64]8 }
foreach ($prop in ('{"copyWide":128,"snapStride":32768}' | ConvertFrom-Json).PSObject.Properties) { $s[$prop.Name] = $prop.Value }
$a = Get-PlanArguments $s 'C:\m'
Expect ($a -eq '--plan --models "C:\m" --ctx 196608 --slots 8 --copy-wide 128 --snap-stride 32768') "copyWide and snapStride as set: $a"
# the dense W4 side file: on unless settings.json says "w4": false (-NoW4, the app's setup), which --plan must see
$s = [ordered]@{ ctx = [int64]196608; slots = [int64]8; w4 = $false }
$a = Get-PlanArguments $s 'C:\m'
Expect ($a -eq '--plan --models "C:\m" --ctx 196608 --slots 8 --no-w4') "w4 false: $a"
$s['w4'] = $true
$a = Get-PlanArguments $s 'C:\m'
Expect ($a -eq '--plan --models "C:\m" --ctx 196608 --slots 8') "w4 true leaves it to the server: $a"

# ---- Running --plan: cmd.exe stands in for nibbler.exe --------------------------------------------------------------
Write-Host 'the --plan runner'
$cmd = Join-Path $env:SystemRoot 'System32\cmd.exe'
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("nibbler-plan-test-{0}.txt" -f [guid]::NewGuid().ToString('N'))
try {
    [IO.File]::WriteAllText($tmp, "nibbler: a line before the JSON`r`n$plan64`r`n")
    $r = Invoke-NibblerPlan $cmd ('/c type "{0}"' -f $tmp) 10
    Expect ($r.Plan -and $r.Plan.advice.maxShareGb -eq 86 -and $r.Why -eq '') 'its JSON line is read past other output'
    $r = Invoke-NibblerPlan $cmd '/c echo nibbler 0.4.2 - the Nibbler server& exit /b 2' 10
    Expect (-not $r.Plan -and (Has $r.Why 'exit code 2') -and (Has $r.Why 'nibbler 0.4.2')) "an older nibbler.exe (usage, exit 2): no plan, why: $($r.Why)"
    $t = [Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-NibblerPlan $cmd '/c ping -n 6 127.0.0.1 >nul' 1
    Expect (-not $r.Plan -and (Has $r.Why 'no answer in 1 s') -and $t.Elapsed.TotalSeconds -lt 4) ("no answer: given up after {0:N1} s" -f $t.Elapsed.TotalSeconds)
    $r = Invoke-NibblerPlan (Join-Path ([IO.Path]::GetTempPath()) 'no-such-nibbler.exe') '--plan' 10
    Expect (-not $r.Plan -and $r.Why) "no such program: no plan, why: $($r.Why)"
} finally { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }

# ---- This machine's numbers, read as the installer reads them (nothing is asserted about the share itself) -----------
Write-Host 'this machine''s numbers (DXGI, GlobalMemoryStatusEx, the GPU adapter counter)'
if (-not (Initialize-Native)) { Expect $false 'the native helper compiles (Add-Type)' }
else {
    Expect $true 'the native helper compiles (Add-Type)'
    $adapter = [NibblerSetup.Native]::AdapterMemory(0x10de)
    if ([double]$adapter[0] -le 0) { Write-Host '        skipped: no NVIDIA adapter' }
    else {
        $installed = [double](Get-CimInstance Win32_PhysicalMemory | Measure-Object -Property Capacity -Sum).Sum
        $m = Get-SystemMemory ([double]$adapter[0]) $installed $adapter
        Write-Host ("        share {0:N2} GiB, shared GPU memory {1:N2} GiB ({2:N2} in use), Windows {3:N2} GiB ({4:N2} free), modules {5:N0} GiB" -f
                    ($m.Share / 1GB), ($m.SharedSegment / 1GB), ($m.SharedUsed / 1GB), ($m.RamTotal / 1GB), ($m.RamFree / 1GB), ($m.RamInstalled / 1GB))
        Expect ($m.SharedSegment -gt 0 -and $m.SharedSegment -lt $m.RamTotal) 'shared GPU memory read, less than Windows'' RAM'
        Expect ($m.RamTotal -gt 0 -and $m.RamFree -gt 0 -and $m.RamFree -le $m.RamTotal) 'RAM and free RAM read'
        Expect ($m.SharedUsed -gt 0) 'the adapter''s shared usage read (the display holds some)'
        $os = Get-CimInstance Win32_OperatingSystem
        Expect ([Math]::Abs($m.RamTotal - [double]$os.TotalVisibleMemorySize * 1KB) -lt 1MB) 'GlobalMemoryStatusEx agrees with the fallback (Win32_OperatingSystem)'
        $adv = Get-ShareAdvice $m ($DeviceNeedGiB * 1GB) ($PinnedNeedGiB * 1GB)
        $v = Get-MemoryVerdict $m $adv (Get-ShareAdviceText $m $adv)
        $running = @(Get-Process nibbler -ErrorAction SilentlyContinue).Count
        Write-Host ("        {0} {1}{2}" -f $(if ($v.Warn) { '[warn]' } else { '[ok]  ' }), $v.Value, $(if ($running) { ' (a Nibbler runs: its memory counts as in use)' } else { '' }))
    }
}

Write-Host ("install_memory_tests: {0} checks, {1} failed ({2:N1} s)" -f $script:checks, $script:fails, $clock.Elapsed.TotalSeconds)
if ($script:fails) { exit 1 } else { exit 0 }
