# install_w4_tests.ps1 - the dense W4 side file on or off (install.ps1 -W4 / -NoW4, settings.json "w4",
# start-nibbler.ps1 -NoW4), end to end as install_modeldir_tests.ps1 does it: the real scripts install a stand-in
# package (whoami.exe as nibbler.exe, model files of a few bytes) into folders under %TEMP%. No GPU and no network: the
# downloads come from a file server on 127.0.0.1 (NIBBLER_HF_BASE). No shortcuts are made, nothing outside %TEMP% is touched.
#   pwsh -File tests\installer\install_w4_tests.ps1        (and powershell.exe -File ..., as the installer runs in both)
param([switch]$Keep)   # -Keep: leave the work folder for a look

$ErrorActionPreference = 'Stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
$script:checks = 0; $script:fails = 0; $script:last = $null
function Expect([bool]$Ok, [string]$What) {
    $script:checks++
    if ($Ok) { Write-Host "  ok    $What" }
    else {
        $script:fails++; Write-Host "  FAIL  $What" -ForegroundColor Red
        if ($script:last) { Write-Host ("        the script's output (exit {0}):" -f $script:last.Code); $script:last.Text -split "`n" | ForEach-Object { Write-Host "        | $_" }; $script:last = $null }
    }
}
function Has([string]$Text, [string]$Part) { return $Text.IndexOf($Part, [StringComparison]::OrdinalIgnoreCase) -ge 0 }

$Repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$Shell = (Get-Process -Id $PID).Path
Write-Host ("the dense W4 side file on or off, PowerShell {0} {1}" -f $PSVersionTable.PSEdition, $PSVersionTable.PSVersion)
$Work = Join-Path ([IO.Path]::GetTempPath()) ('nibbler-w4-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $Work | Out-Null

# ---- Model files of a few bytes, served by a file server on 127.0.0.1 -----------------------------------------------
$sha256 = [Security.Cryptography.SHA256]::Create()
function Body([string]$Text, [int]$Times) { [Text.Encoding]::ASCII.GetBytes($Text * $Times) }
function Sha([byte[]]$Bytes) { -join ($sha256.ComputeHash($Bytes) | ForEach-Object { $_.ToString('x2') }) }
function Put([string]$Path, [byte[]]$Bytes) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Path) | Out-Null
    [IO.File]::WriteAllBytes($Path, $Bytes)
}
function Entry([string]$Dir, [string]$Name, [byte[]]$Bytes) {
    [ordered]@{ dir = $Dir; name = $Name; size = $Bytes.Length; sha256 = (Sha $Bytes)
                source = [ordered]@{ repo = 'example/test'; commit = '0000000'; path = $Name } }
}
$Cp = 'qwen4-nvfp4'
$data = [ordered]@{
    drafterConfig = Body 'drafter config ' 3; drafter = Body 'drafter weights ' 400; side = Body 'side file ' 300
    config = Body 'nvidia config ' 5; tokenizer = Body 'tokenizer ' 50; shard = Body 'nvidia shard ' 900
}
$nvidia = @((Entry $Cp 'config.json' $data.config), (Entry $Cp 'tiktoken.model' $data.tokenizer),
            (Entry $Cp 'model-00001-of-00001.safetensors' $data.shard))
$manifest = [ordered]@{
    format = 1
    files = @($nvidia) + @((Entry 'dflash2' 'config.json' $data.drafterConfig), (Entry 'dflash2' 'model.safetensors' $data.drafter),
                           (Entry 'w4' 'dense-nvfp4.safetensors' $data.side))
    checkpoints = [ordered]@{ dir = $Cp; default = 'nvidia'; choices = @(
        [ordered]@{ id = 'nvidia'; name = 'NVIDIA'; repo = 'example/test'; detail = ''; files = $nvidia }) }
}
$Served = Join-Path $Work 'served'
Put (Join-Path $Served 'config.json') $data.config
Put (Join-Path $Served 'tiktoken.model') $data.tokenizer
Put (Join-Path $Served 'model-00001-of-00001.safetensors') $data.shard
Put (Join-Path $Served 'model.safetensors') $data.drafter
Put (Join-Path $Served 'dense-nvfp4.safetensors') $data.side
# the drafter's config.json has the checkpoint's name: it comes from -Source instead (both are "config.json" here)
$Src = Join-Path $Work 'source'
Put (Join-Path $Src 'dflash2\config.json') $data.drafterConfig

# ---- The package: the repository's scripts, a stand-in program, the manifest above -----------------------------------
$Pkg = Join-Path $Work 'package'
New-Item -ItemType Directory -Force -Path (Join-Path $Pkg 'bin') | Out-Null
foreach ($f in 'installer\install.ps1', 'installer\uninstall.ps1', 'installer\Install Nibbler.cmd', 'installer\Uninstall Nibbler.cmd',
               'installer\THIRD-PARTY-NOTICES.md', 'tools\start-nibbler.ps1', 'tools\stop-nibbler.ps1', 'tools\banner.ps1',
               'tools\Start Nibbler.cmd', 'tools\Stop Nibbler.cmd', 'LICENSE') {
    Copy-Item -LiteralPath (Join-Path $Repo $f) -Destination (Join-Path $Pkg (Split-Path -Leaf $f))
}
Copy-Item -LiteralPath (Join-Path $env:SystemRoot 'System32\whoami.exe') -Destination (Join-Path $Pkg 'bin\nibbler.exe')
[IO.File]::WriteAllText((Join-Path $Pkg 'models.json'), ($manifest | ConvertTo-Json -Depth 8))
[IO.File]::WriteAllText((Join-Path $Pkg 'package.json'), '{"version": "0.0.0", "commit": "test"}')

# The file server: GET and HEAD of a file of $Served by its last path part; every request line goes to $requests
$listener = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$requests = [Collections.Concurrent.ConcurrentQueue[string]]::new()
$server = [PowerShell]::Create()
[void]$server.AddScript({
    param($listener, $root, $requests)
    while ($true) {
        try { $client = $listener.AcceptTcpClient() } catch { break }
        try {
            $stream = $client.GetStream()
            $reader = New-Object IO.StreamReader($stream, [Text.Encoding]::ASCII, $false, 4096, $true)
            $line = $reader.ReadLine()
            $requests.Enqueue([string]$line)
            while ($true) { $h = $reader.ReadLine(); if ($null -eq $h -or $h -eq '') { break } }
            $name = ''
            if ($line -match '^(GET|HEAD) \S*/([^/\s?]+) ') { $name = [Uri]::UnescapeDataString($Matches[2]) }
            $file = Join-Path $root $name
            if ($name -and (Test-Path -LiteralPath $file -PathType Leaf)) {
                $body = [IO.File]::ReadAllBytes($file)
                $head = "HTTP/1.1 200 OK`r`nContent-Length: $($body.Length)`r`nContent-Type: application/octet-stream`r`nConnection: close`r`n`r`n"
            } else { $body = New-Object byte[] 0; $head = "HTTP/1.1 404 Not Found`r`nContent-Length: 0`r`nConnection: close`r`n`r`n" }
            $hb = [Text.Encoding]::ASCII.GetBytes($head)
            $stream.Write($hb, 0, $hb.Length)
            if ($line -like 'GET *' -and $body.Length) { $stream.Write($body, 0, $body.Length) }
            $stream.Flush()
        } catch { } finally { $client.Close() }
    }
}).AddArgument($listener).AddArgument($Served).AddArgument($requests)
$serving = $server.BeginInvoke()
$Hub = "http://127.0.0.1:$port"
$NoHub = 'http://127.0.0.1:9'   # nothing listens there: a download that is tried fails
function Side-Requests { @($requests.ToArray() | Where-Object { $_ -like '*dense-nvfp4.safetensors*' }).Count }

function Invoke-Script([string]$Script, [string[]]$Arguments) {
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $Script) + $Arguments
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $out = & $Shell @a 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    $script:last = [pscustomobject]@{ Code = $code; Text = ($out -join "`n") }
    return $script:last
}
function Install([string]$Target, [string]$From, [string[]]$More = @()) {
    $env:NIBBLER_HF_BASE = $From
    # every download goes through curl.exe (BITS wants a server that answers ranges): an empty .part per missing file
    try {
        Invoke-Script (Join-Path $Pkg 'install.ps1') (@('-Target', $Target, '-Unattended', '-NoShortcuts', '-Force', '-Source', $Src,
            '-MinDiskGB', '0.001', '-MinRamGB', '1', '-MinShareGB', '1') + $More)
    } finally { $env:NIBBLER_HF_BASE = $null }
}
function Settings([string]$Target) { Get-Content -Raw -LiteralPath (Join-Path $Target 'settings.json') | ConvertFrom-Json }
function Same([string]$Path, [byte[]]$Bytes) { (Test-Path -LiteralPath $Path) -and ((Sha ([IO.File]::ReadAllBytes($Path))) -eq (Sha $Bytes)) }
function Side([string]$Target) { Join-Path $Target 'models\w4\dense-nvfp4.safetensors' }
# curl.exe goes on with an empty .part; BITS would need byte ranges, which this server does not answer
function Prime([string]$Target) {
    foreach ($n in "models\$Cp\config.json", "models\$Cp\tiktoken.model", "models\$Cp\model-00001-of-00001.safetensors",
                   'models\dflash2\model.safetensors', 'models\w4\dense-nvfp4.safetensors') {
        $p = Join-Path $Target $n
        if (-not (Test-Path -LiteralPath $p)) { Put "$p.part" (New-Object byte[] 0) }
    }
}
function Unprime([string]$Target) { Get-ChildItem -LiteralPath $Target -Recurse -Filter *.part -Force -ErrorAction SilentlyContinue | Remove-Item -Force }

try {
    # ---- A: a first install without the side file -------------------------------------------------------------------
    Write-Host 'A: a first install with -NoW4'
    $A = Join-Path $Work 'install-a'
    Prime $A
    $r = Install $A $Hub @('-NoW4')
    Expect ($r.Code -eq 0) 'the installer ends with 0'
    Expect (-not (Test-Path -LiteralPath (Side $A)) -and (Side-Requests) -eq 0) 'the side file is not downloaded (no request for it)'
    Expect ((Settings $A).w4 -eq $false) 'settings.json says "w4": false'
    Expect ((Has $r.Text 'Model files (5 files') -and (Has $r.Text '0 model files kept, 5 fetched')) 'the totals leave it out (5 files of 6)'
    Expect (Has $r.Text 'without the dense W4 side file') 'the model files section says so'
    Unprime $A
    # start-nibbler.ps1: --no-w4, and no --w4-file even when settings.json names an existing side file
    $j = Settings $A
    $other = Join-Path $Work 'other-side.safetensors'
    Put $other $data.side
    $j | Add-Member -NotePropertyName w4File -NotePropertyValue $other -Force
    [IO.File]::WriteAllText((Join-Path $A 'settings.json'), ($j | ConvertTo-Json))
    $s = Invoke-Script (Join-Path $A 'start-nibbler.ps1') @('-PrintOnly')
    Expect ($s.Code -eq 0 -and (Has $s.Text ' --no-w4') -and -not (Has $s.Text '--w4-file')) "start-nibbler.ps1 passes --no-w4 and no --w4-file: $($s.Text)"
    $j.PSObject.Properties.Remove('w4File')
    [IO.File]::WriteAllText((Join-Path $A 'settings.json'), ($j | ConvertTo-Json))

    # ---- B: a rerun keeps it ------------------------------------------------------------------------------------------
    Write-Host 'B: a rerun without -W4 or -NoW4'
    $r = Install $A $NoHub
    Expect ($r.Code -eq 0 -and (Has $r.Text '5 model files kept, 0 fetched')) 'every file is kept, nothing fetched (no hub to reach)'
    Expect ((Settings $A).w4 -eq $false -and -not (Test-Path -LiteralPath (Side $A))) 'w4 stays false, no side file'

    # ---- C: -W4 downloads it ------------------------------------------------------------------------------------------
    Write-Host 'C: -W4'
    Prime $A
    $r = Install $A $Hub @('-W4')
    Expect ($r.Code -eq 0 -and (Has $r.Text 'fetched  w4/dense-nvfp4.safetensors') -and (Same (Side $A) $data.side)) 'the side file is downloaded and right'
    Expect ((Settings $A).w4 -eq $true) 'settings.json says "w4": true'
    Expect ((Has $r.Text 'Model files (6 files') -and (Has $r.Text '5 model files kept, 1 fetched')) 'the totals count it again'
    $s = Invoke-Script (Join-Path $A 'start-nibbler.ps1') @('-PrintOnly')
    Expect ($s.Code -eq 0 -and -not (Has $s.Text '--no-w4')) "start-nibbler.ps1 leaves it to the server: $($s.Text)"
    $s = Invoke-Script (Join-Path $A 'start-nibbler.ps1') @('-PrintOnly', '-NoW4')
    Expect ($s.Code -eq 0 -and (Has $s.Text ' --no-w4')) '-NoW4 on the command line wins over settings.json'

    # ---- D: off again: the file stays; on again: no download ------------------------------------------------------
    Write-Host 'D: -NoW4 with the side file there, then -W4 again'
    $r = Install $A $NoHub @('-NoW4')
    Expect ($r.Code -eq 0 -and (Settings $A).w4 -eq $false -and (Has $r.Text '5 model files kept, 0 fetched')) 'w4 false, 5 files kept'
    Expect (Same (Side $A) $data.side) 'the side file stays where it is'
    $r = Install $A $NoHub @('-W4')
    Expect ($r.Code -eq 0 -and (Has $r.Text 'ok       w4/dense-nvfp4.safetensors (checked before)') -and (Has $r.Text '6 model files kept, 0 fetched')) 'on again: kept as checked before, nothing downloaded'
    Expect ((Settings $A).w4 -eq $true) 'w4 true again'

    # ---- E: an installation from before the setting ----------------------------------------------------------------
    Write-Host 'E: settings.json without "w4"'
    $j = Settings $A
    $j.PSObject.Properties.Remove('w4')
    [IO.File]::WriteAllText((Join-Path $A 'settings.json'), ($j | ConvertTo-Json))
    $s = Invoke-Script (Join-Path $A 'start-nibbler.ps1') @('-PrintOnly')
    Expect ($s.Code -eq 0 -and -not (Has $s.Text '--no-w4')) 'absent: start-nibbler.ps1 uses the side file'
    $r = Install $A $NoHub
    Expect ($r.Code -eq 0 -and (Settings $A).w4 -eq $true -and (Has $r.Text '6 model files kept')) 'a rerun keeps it on and writes "w4": true'
    $r = Install $A $NoHub @('-W4', '-NoW4')
    Expect ($r.Code -eq 1 -and (Has $r.Text 'give one of them')) '-W4 with -NoW4 is refused'

    # ---- F: --plan's arguments --------------------------------------------------------------------------------------
    Write-Host 'F: install.ps1''s --plan arguments'
    $ast = [Management.Automation.Language.Parser]::ParseFile((Join-Path $Repo 'installer\install.ps1'), [ref]$null, [ref]$null)
    $fn = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-PlanArguments' }, $true)
    . ([scriptblock]::Create($fn.Extent.Text))
    Expect (Has (Get-PlanArguments ([ordered]@{ ctx = 196608; slots = 8; w4 = $false }) 'C:\m') ' --no-w4') 'w4 false gives --plan --no-w4'
    Expect (-not (Has (Get-PlanArguments ([ordered]@{ ctx = 196608; slots = 8 }) 'C:\m') '--no-w4')) 'absent: no --no-w4'
} finally {
    $listener.Stop(); $server.Dispose()
}

if (-not $Keep) { Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue } else { Write-Host "kept $Work" }
Write-Host ("{0} checks, {1} failed, {2:N0} s" -f $script:checks, $script:fails, $clock.Elapsed.TotalSeconds)
exit $(if ($script:fails) { 1 } else { 0 })
