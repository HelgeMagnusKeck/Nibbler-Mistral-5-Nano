# install_modeldir_tests.ps1 - the model folder (install.ps1 -ModelDir / -NoModelDir, settings.json "modelDir",
# start-nibbler.ps1, uninstall.ps1), end to end: the real scripts install a stand-in package (whoami.exe as
# nibbler.exe, model files of a few bytes) into folders under %TEMP%. No GPU and no network: the one download comes
# from a file server on 127.0.0.1 (NIBBLER_HF_BASE). No shortcuts are made, nothing outside %TEMP% is touched.
#   pwsh -File tests\installer\install_modeldir_tests.ps1        (and powershell.exe -File ..., as the installer runs in both)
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
Write-Host ("the model folder, PowerShell {0} {1}" -f $PSVersionTable.PSEdition, $PSVersionTable.PSVersion)
$Work = Join-Path ([IO.Path]::GetTempPath()) ('nibbler-modeldir-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $Work | Out-Null

# ---- Model files of a few bytes -------------------------------------------------------------------------------------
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
    drafterConfig = Body 'drafter config ' 3;  drafter = Body 'drafter weights ' 400;  side = Body 'side file ' 300
    tokenizer = Body 'tokenizer ' 50                                    # the same file in both checkpoints
    nvConfig = Body 'nvidia config ' 5;  nvShard = Body 'nvidia shard ' 900
    # RadixArk's checkpoint, which earlier versions installed and this one no longer offers: told by its shards' names
    rxConfig = Body 'radixark config ' 6;  rxShard1 = Body 'radixark shard one ' 500;  rxShard2 = Body 'radixark shard two ' 500
}
$others = @((Entry 'dflash2' 'config.json' $data.drafterConfig), (Entry 'dflash2' 'model.safetensors' $data.drafter),
            (Entry 'w4' 'dense-nvfp4.safetensors' $data.side))
$nvidia = @((Entry $Cp 'config.json' $data.nvConfig), (Entry $Cp 'tiktoken.model' $data.tokenizer),
            (Entry $Cp 'model-00001-of-00001.safetensors' $data.nvShard))
# as installer\models.json: NVIDIA's checkpoint in "files" and as the one choice
$manifest = [ordered]@{
    format = 1
    files = @($nvidia) + @($others)
    checkpoints = [ordered]@{ dir = $Cp; default = 'nvidia'; choices = @(
        [ordered]@{ id = 'nvidia'; name = 'NVIDIA'; repo = 'example/test'; detail = ''; files = $nvidia }) }
}
function Put-Nvidia([string]$Folder) {
    Put (Join-Path $Folder 'config.json') $data.nvConfig
    Put (Join-Path $Folder 'tiktoken.model') $data.tokenizer
    Put (Join-Path $Folder 'model-00001-of-00001.safetensors') $data.nvShard
}
function Put-Radix([string]$Folder) {
    Put (Join-Path $Folder 'config.json') $data.rxConfig
    Put (Join-Path $Folder 'tiktoken.model') $data.tokenizer
    Put (Join-Path $Folder 'model-00001-of-00011.safetensors') $data.rxShard1
    Put (Join-Path $Folder 'model-00002-of-00011.safetensors') $data.rxShard2
}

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

# The user's own folder with NVIDIA's files, as Hugging Face has them (and a file that is not Nibbler's business);
# an earlier installation's files: the drafter, the side file, RadixArk's checkpoint (its tokenizer is NVIDIA's)
$Mine = Join-Path $Work 'My models\nvidia'
Put-Nvidia $Mine
Put (Join-Path $Mine 'README.md') (Body 'readme ' 3)
$Earlier = Join-Path $Work 'earlier'
Put (Join-Path $Earlier 'dflash2\config.json') $data.drafterConfig
Put (Join-Path $Earlier 'dflash2\model.safetensors') $data.drafter
Put (Join-Path $Earlier 'w4\dense-nvfp4.safetensors') $data.side
Put-Radix (Join-Path $Earlier 'radix')

function Invoke-Script([string]$Script, [string[]]$Arguments) {
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $Script) + $Arguments
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $out = & $Shell @a 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    $script:last = [pscustomobject]@{ Code = $code; Text = ($out -join "`n") }
    return $script:last
}
function Install([string]$Target, [string[]]$More = @()) {
    Invoke-Script (Join-Path $Pkg 'install.ps1') (@('-Target', $Target, '-Unattended', '-NoShortcuts', '-Force',
        '-MinDiskGB', '0.001', '-MinRamGB', '1', '-MinShareGB', '1') + $More)
}
function Settings([string]$Target) { Get-Content -Raw -LiteralPath (Join-Path $Target 'settings.json') | ConvertFrom-Json }
function Same([string]$Path, [byte[]]$Bytes) { (Test-Path -LiteralPath $Path) -and ((Sha ([IO.File]::ReadAllBytes($Path))) -eq (Sha $Bytes)) }
function Own([string]$Target) { Join-Path $Target "models\$Cp" }
function OwnFiles([string]$Target) { @(Get-ChildItem -LiteralPath (Own $Target) -File -Force -ErrorAction SilentlyContinue) }
function Start-Arguments([string]$Target) { Invoke-Script (Join-Path $Target 'start-nibbler.ps1') @('-PrintOnly') }
$stamp = (Get-Item -LiteralPath (Join-Path $Mine 'model-00001-of-00001.safetensors')).LastWriteTimeUtc.Ticks

# ---- A: a first install with the checkpoint in a folder of the user's own --------------------------------------------
Write-Host 'A: a first install, the checkpoint read from a folder that holds it'
$A = Join-Path $Work 'install-a'
$r = Install $A @('-ModelDir', $Mine, '-Source', $Earlier)
Expect ($r.Code -eq 0) 'the installer ends with 0'
Expect (Has $r.Text 'checkpoint NVIDIA (example/test)') 'it names the checkpoint (NVIDIA) and its repository'
Expect ((Settings $A).modelDir -eq $Mine) 'settings.json names the folder ("modelDir")'
Expect ((OwnFiles $A).Count -eq 0) 'no copy of the checkpoint in the install folder'
Expect ((Same (Join-Path $Mine 'model-00001-of-00001.safetensors') $data.nvShard) -and
        (Get-Item -LiteralPath (Join-Path $Mine 'model-00001-of-00001.safetensors')).LastWriteTimeUtc.Ticks -eq $stamp) 'the folder''s shard is as it was'
Expect (Test-Path -LiteralPath (Join-Path $Mine 'README.md')) 'a file of the folder that is not the model''s is still there'
Expect ((Same (Join-Path $A 'models\dflash2\model.safetensors') $data.drafter) -and (Same (Join-Path $A 'models\w4\dense-nvfp4.safetensors') $data.side)) 'the drafter and the side file are in the install folder'
$cache = Get-Content -Raw -LiteralPath (Join-Path $A 'models\.verified.json') | ConvertFrom-Json
$entry = $cache."$Cp/model-00001-of-00001.safetensors"
Expect ([bool]$entry -and [string]$entry.mtime -eq [string]$stamp) 'the checked-files cache holds the folder''s shard under its usual key'
Expect (Has $r.Text ("The checkpoint is read from {0}" -f $Mine)) 'the last lines say where the checkpoint is read from'
$s = Start-Arguments $A
Expect ($s.Code -eq 0 -and (Has $s.Text ("--model-dir '{0}'" -f $Mine)) -and (Has $s.Text ("--models '{0}'" -f (Join-Path $A 'models')))) 'start-nibbler.ps1 starts the server with --model-dir and --models'
$s = Invoke-Script (Join-Path $A 'start-nibbler.ps1') @('-PrintOnly', '-Fake')
Expect ($s.Code -eq 0 -and (Has $s.Text '--fake') -and (Has $s.Text ("--model-dir '{0}'" -f $Mine))) 'the fake engine (tests) reads its tokenizer from the model folder too'
# the many-agents keys (docs/linux.md "Many agents, long contexts") become their options; then settings.json as it was
$sf = Join-Path $A 'settings.json'
$before = [IO.File]::ReadAllText($sf)
$j = $before | ConvertFrom-Json
$j | Add-Member -NotePropertyName snapStride -NotePropertyValue 32768 -Force
$j | Add-Member -NotePropertyName snapshots -NotePropertyValue 96 -Force
$j | Add-Member -NotePropertyName promptSliceMs -NotePropertyValue 600 -Force
[IO.File]::WriteAllText($sf, ($j | ConvertTo-Json -Depth 5))
$s = Start-Arguments $A
Expect ($s.Code -eq 0 -and (Has $s.Text '--snap-stride 32768 --prompt-slice-ms 600') -and (Has $s.Text '--snapshots 96')) "snapStride, promptSliceMs and snapshots from settings.json: $($s.Text)"
$s = Invoke-Script (Join-Path $A 'start-nibbler.ps1') @('-PrintOnly', '-PromptSliceMs', '150')
Expect ($s.Code -eq 0 -and (Has $s.Text '--prompt-slice-ms 150') -and -not (Has $s.Text '--prompt-slice-ms 600')) '-PromptSliceMs wins over settings.json'
# the options on by default since 2026-12-20: absent says nothing (the server's default), false / 0 turn them off
[IO.File]::WriteAllText($sf, $before)
$s = Start-Arguments $A
Expect ($s.Code -eq 0 -and -not (Has $s.Text '-r16') -and -not (Has $s.Text '-hc2') -and -not (Has $s.Text '-gdnc') -and
        -not (Has $s.Text '-a16') -and -not (Has $s.Text 'key16') -and -not (Has $s.Text '--copy-wide') -and
        -not (Has $s.Text '--snap-stride')) "the default options are left to the server: $($s.Text)"
$j = $before | ConvertFrom-Json
foreach ($k in 'promptR16', 'promptHc2', 'promptGdnc', 'promptA16', 'qsaKey16') { $j | Add-Member -NotePropertyName $k -NotePropertyValue $false -Force }
$j | Add-Member -NotePropertyName copyWide -NotePropertyValue 0 -Force
$j | Add-Member -NotePropertyName snapStride -NotePropertyValue 0 -Force
[IO.File]::WriteAllText($sf, ($j | ConvertTo-Json -Depth 5))
$s = Start-Arguments $A
Expect ($s.Code -eq 0 -and (Has $s.Text '--no-prompt-r16 --no-prompt-hc2 --no-prompt-gdnc --no-prompt-a16 --copy-wide 0 --snap-stride 0 --no-qsa-key16')) "false and 0 in settings.json turn them off: $($s.Text)"
$s = Invoke-Script (Join-Path $A 'start-nibbler.ps1') @('-PrintOnly', '-PromptR16', '-CopyWide', '128')
Expect ($s.Code -eq 0 -and (Has $s.Text '--prompt-r16 --no-prompt-hc2') -and (Has $s.Text '--copy-wide 128') -and -not (Has $s.Text '--no-prompt-r16')) "the command line wins over settings.json: $($s.Text)"
[IO.File]::WriteAllText($sf, $before)

# ---- B: a rerun keeps it ---------------------------------------------------------------------------------------------
Write-Host 'B: a rerun without options'
$r = Install $A
Expect ($r.Code -eq 0 -and (Has $r.Text '6 model files kept, 0 fetched')) 'every file is kept, none fetched'
Expect (Has $r.Text "ok       $Cp/model-00001-of-00001.safetensors (checked before)") 'the folder''s shard is not hashed again'
Expect ((Settings $A).modelDir -eq $Mine -and (OwnFiles $A).Count -eq 0) 'the folder stays the model folder'

# ---- C: an installation with its own copy goes over to the folder ----------------------------------------------------
Write-Host 'C: a copy in the install folder, then the same checkpoint from the user''s folder'
$C = Join-Path $Work 'install-c'
$r = Install $C @('-Source', $Work)
Expect ($r.Code -eq 0 -and (OwnFiles $C).Count -eq 3 -and -not (Settings $C).modelDir) 'first: NVIDIA copied into the install folder, no model folder'
$r = Install $C @('-ModelDir', $Mine)
Expect ($r.Code -eq 0) 'the installer ends with 0'
Expect (-not (Has $r.Text "copied   $Cp/")) 'nothing of the checkpoint is copied'
Expect ((OwnFiles $C).Count -eq 0 -and (Has $r.Text 'removed  the copy in')) 'the copy in the install folder is removed'
Expect ((Settings $C).modelDir -eq $Mine) 'settings.json names the folder'
Expect (Same (Join-Path $Mine 'config.json') $data.nvConfig) 'the folder''s files are as they were'

# ---- D: another, empty folder: the files move there, from the old folder ---------------------------------------------
Write-Host 'D: another, empty model folder'
$Empty = Join-Path $Work 'elsewhere\qwen'
$r = Install $C @('-ModelDir', $Empty)
Expect ($r.Code -eq 0 -and (Settings $C).modelDir -eq $Empty) 'the new folder is the model folder'
Expect ((Same (Join-Path $Empty 'model-00001-of-00001.safetensors') $data.nvShard) -and (Same (Join-Path $Empty 'config.json') $data.nvConfig) -and
        (Same (Join-Path $Empty 'tiktoken.model') $data.tokenizer)) 'it holds the checkpoint the installation had (NVIDIA), taken from the old folder'
Expect (-not (Has $r.Text 'download')) 'nothing is downloaded'
Expect (Same (Join-Path $Mine 'model-00001-of-00001.safetensors') $data.nvShard) 'the old folder keeps its files'

# ---- E: a file of the model folder that is wrong is replaced ---------------------------------------------------------
Write-Host 'E: a wrong file in the model folder'
$bad = [byte[]]$data.nvShard.Clone(); $bad[10] = 0x58
[IO.File]::WriteAllBytes((Join-Path $Empty 'model-00001-of-00001.safetensors'), $bad)
(Get-Item -LiteralPath (Join-Path $Empty 'model-00001-of-00001.safetensors')).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(-5)
$r = Install $C @('-Source', $Mine)
Expect ($r.Code -eq 0 -and (Has $r.Text "replace  $Cp/model-00001-of-00001.safetensors")) 'it is found wrong (same size, another sha256)'
Expect (Same (Join-Path $Empty 'model-00001-of-00001.safetensors') $data.nvShard) 'and replaced in the model folder, from -Source'

# ---- F: missing files are fetched into the model folder --------------------------------------------------------------
Write-Host 'F: a model folder to download into'
$listener = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$served = Join-Path $Work 'served'
Put-Nvidia $served
$server = [PowerShell]::Create()
[void]$server.AddScript({
    param($listener, $root)
    while ($true) {
        try { $client = $listener.AcceptTcpClient() } catch { break }
        try {
            $stream = $client.GetStream()
            $reader = New-Object IO.StreamReader($stream, [Text.Encoding]::ASCII, $false, 4096, $true)
            $line = $reader.ReadLine()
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
}).AddArgument($listener).AddArgument($served)
$serving = $server.BeginInvoke()
$F = Join-Path $Work 'install-f'
$Down = Join-Path $Work 'downloads\qwen'
# an empty .part per file, as a download that had only begun leaves one: the installer then goes on with curl.exe
# (its other way, BITS, wants a server that answers ranges); they also show that a .part is no foreign file
foreach ($n in 'config.json', 'tiktoken.model', 'model-00001-of-00001.safetensors') { Put (Join-Path $Down "$n.part") (New-Object byte[] 0) }
$env:NIBBLER_HF_BASE = "http://127.0.0.1:$port"
try { $r = Install $F @('-ModelDir', $Down, '-Source', $Earlier) }
finally { $env:NIBBLER_HF_BASE = $null; $listener.Stop(); $server.Dispose() }
Expect ($r.Code -eq 0) 'the installer ends with 0'
Expect ((Same (Join-Path $Down 'model-00001-of-00001.safetensors') $data.nvShard) -and (Same (Join-Path $Down 'config.json') $data.nvConfig) -and
        (Same (Join-Path $Down 'tiktoken.model') $data.tokenizer)) 'the checkpoint''s files were fetched into the model folder'
Expect (@(Get-ChildItem -LiteralPath $Down -Filter *.part -Force).Count -eq 0) 'no .part is left there'
Expect ((OwnFiles $F).Count -eq 0 -and (Settings $F).modelDir -eq $Down) 'nothing in the install folder''s checkpoint folder; settings.json names the folder'
Expect ((Has $r.Text "fetched  $Cp/model-00001-of-00001.safetensors") -and (Has $r.Text "fetched  $Cp/config.json")) 'the shard and its config.json were downloaded (the rest came from -Source)'

# ---- G: a folder with other model files is refused -------------------------------------------------------------------
Write-Host 'G: folders that cannot be the model folder'
$Foreign = Join-Path $Work 'foreign'
Put-Nvidia $Foreign
Put (Join-Path $Foreign 'another-model.safetensors') (Body 'another model ' 20)
$before = Get-Content -Raw -LiteralPath (Join-Path $A 'settings.json')
$r = Install $A @('-ModelDir', $Foreign)
Expect ($r.Code -eq 1 -and (Has $r.Text 'another-model.safetensors') -and (Has $r.Text 'the server would load them too')) 'a folder with another *.safetensors is refused, the file named'
Expect ((Get-Content -Raw -LiteralPath (Join-Path $A 'settings.json')) -eq $before -and (Test-Path -LiteralPath (Join-Path $Foreign 'another-model.safetensors'))) 'nothing was changed: settings.json and the folder are as they were'
$OldMine = Join-Path $Work 'My models\radixark'
Put-Radix $OldMine
$r = Install $A @('-ModelDir', $OldMine)
Expect ($r.Code -eq 1 -and (Has $r.Text 'holds RadixArk''s checkpoint') -and (Has $r.Text 'no longer supports') -and (Has $r.Text 'Nothing was changed')) 'a folder with RadixArk''s checkpoint is refused, and says why'
Expect ((Get-Content -Raw -LiteralPath (Join-Path $A 'settings.json')) -eq $before -and (Same (Join-Path $OldMine 'model-00001-of-00011.safetensors') $data.rxShard1) -and
        (Same (Join-Path $OldMine 'config.json') $data.rxConfig) -and @(Get-ChildItem -LiteralPath $OldMine -Force).Count -eq 4) 'nothing was changed: settings.json and that folder are as they were'
$r = Install $A @('-ModelDir', (Join-Path $A 'models\dflash2'))
Expect ($r.Code -eq 1 -and (Has $r.Text 'inside the install folder')) 'a folder inside the install folder is refused'
$r = Install $A @('-ModelDir', $Mine, '-NoModelDir')
Expect ($r.Code -eq 1 -and (Has $r.Text 'give one of them')) '-ModelDir with -NoModelDir is refused'

# ---- H: a model folder that is gone ----------------------------------------------------------------------------------
Write-Host 'H: the model folder is not there'
$Gone = Join-Path $Work 'gone'
Put-Nvidia $Gone
$G = Join-Path $Work 'install-h'
$r = Install $G @('-ModelDir', $Gone, '-Source', $Earlier)
Expect ($r.Code -eq 0) 'installed with a model folder'
Rename-Item -LiteralPath $Gone -NewName 'gone-away'
$r = Install $G
Expect ($r.Code -eq 1 -and (Has $r.Text 'was not found; nothing was changed') -and (Has $r.Text '-NoModelDir')) 'the installer stops and says how to go on'
$s = Start-Arguments $G
Expect ($s.Code -eq 1 -and (Has $s.Text "The model folder $Gone was not found")) 'start-nibbler.ps1 says so instead of starting a server without a model'
Rename-Item -LiteralPath (Join-Path $Work 'gone-away') -NewName 'gone'

# ---- I: back to the install folder -----------------------------------------------------------------------------------
Write-Host 'I: -NoModelDir'
$r = Install $A @('-NoModelDir')
Expect ($r.Code -eq 0 -and -not (Settings $A).modelDir) 'settings.json no longer names a model folder'
Expect ((OwnFiles $A).Count -eq 3 -and (Same (Join-Path (Own $A) 'model-00001-of-00001.safetensors') $data.nvShard)) 'the checkpoint is in the install folder again, taken from the model folder'
Expect (-not (Has $r.Text 'download')) 'nothing is downloaded'
Expect ((Same (Join-Path $Mine 'model-00001-of-00001.safetensors') $data.nvShard) -and (Test-Path -LiteralPath (Join-Path $Mine 'README.md'))) 'the folder keeps its files'
$s = Start-Arguments $A
Expect ($s.Code -eq 0 -and -not (Has $s.Text '--model-dir')) 'start-nibbler.ps1 starts the server without --model-dir'

# ---- I2: RadixArk's checkpoint in the install folder, from an earlier version ---------------------------------------
Write-Host 'I2: an installation with RadixArk''s checkpoint'
$L = Join-Path $Work 'install-l'
Put-Radix (Own $L)
$r = Install $L @('-Source', $Work)
Expect ($r.Code -eq 0) 'the installer ends with 0 (-Unattended takes yes)'
Expect ((Has $r.Text 'RadixArk''s checkpoint in') -and (Has $r.Text 'is no longer supported')) 'it says plainly that RadixArk''s checkpoint is no longer supported'
Expect (((OwnFiles $L).Count -eq 3) -and (Same (Join-Path (Own $L) 'model-00001-of-00001.safetensors') $data.nvShard) -and
        (Same (Join-Path (Own $L) 'config.json') $data.nvConfig)) 'NVIDIA''s checkpoint is in its place'
Expect ((Has $r.Text "removed  $Cp/model-00001-of-00011.safetensors") -and -not (Test-Path -LiteralPath (Join-Path (Own $L) 'model-00002-of-00011.safetensors'))) 'RadixArk''s shards are removed'
$r = Install $L
Expect ($r.Code -eq 0 -and -not (Has $r.Text 'RadixArk') -and (Has $r.Text '6 model files kept, 0 fetched')) 'a rerun says nothing of it and keeps every file'

# ---- J: the uninstaller leaves the model folder alone ----------------------------------------------------------------
Write-Host 'J: uninstall'
$r = Invoke-Script (Join-Path $C 'uninstall.ps1') @('-Target', $C, '-Unattended', '-RemoveModels')
Expect ($r.Code -eq 0 -and (Has $r.Text "kept     the model folder $Empty")) 'it says the model folder stays'
Expect ((Same (Join-Path $Empty 'model-00001-of-00001.safetensors') $data.nvShard) -and -not (Test-Path -LiteralPath (Join-Path $C 'models\dflash2\model.safetensors'))) 'the model folder''s files are there; the install folder''s model files are gone'
# RadixArk's shards beside it, as a switch to NVIDIA's that did not finish leaves them (models.json no longer names them)
Put (Join-Path (Own $A) 'model-00001-of-00011.safetensors') $data.rxShard1
Put (Join-Path (Own $A) 'model-00002-of-00011.safetensors.part') $data.rxShard2
$r = Invoke-Script (Join-Path $A 'uninstall.ps1') @('-Target', $A, '-Unattended', '-RemoveModels')
Expect ($r.Code -eq 0 -and (OwnFiles $A).Count -eq 0) 'with the checkpoint in the install folder, every checkpoint file goes (RadixArk''s leftovers too)'

# ---- K: where start-nibbler.ps1 waits for the server, and the address it names for other machines ------------------
# Its two pieces taken from the script itself (starting a server window is more than this test does)
Write-Host 'K: start-nibbler.ps1, the listen address'
$ast = [Management.Automation.Language.Parser]::ParseFile((Join-Path $Repo 'tools\start-nibbler.ps1'), [ref]$null, [ref]$null)
$pollAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.AssignmentStatementAst] -and "$($n.Left)" -eq '$pollHost' }, $true)
$lanAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-LanAddress' }, $true)
Expect ($null -ne $pollAst -and $null -ne $lanAst) 'the script has both ($pollHost, Get-LanAddress)'
function Get-PollHost([string]$Listen) { & ([scriptblock]::Create("param(`$Listen) $($pollAst.Extent.Text); `$pollHost")) $Listen }
Expect ((Get-PollHost '0.0.0.0') -eq '127.0.0.1' -and (Get-PollHost '::') -eq '127.0.0.1' -and (Get-PollHost 'localhost') -eq '127.0.0.1' -and (Get-PollHost '127.0.0.1') -eq '127.0.0.1') 'it waits on 127.0.0.1 for 0.0.0.0, ::, localhost and 127.0.0.1'
Expect ((Get-PollHost '192.0.2.7') -eq '192.0.2.7' -and (Get-PollHost '2001:db8::7') -eq '[2001:db8::7]') 'and on the address itself for any other (IPv6 in brackets)'
. ([scriptblock]::Create($lanAst.Extent.Text))
$lan = Get-LanAddress
$parsed = $null
Expect ($lan -eq '' -or ([Net.IPAddress]::TryParse($lan, [ref]$parsed) -and $parsed.AddressFamily -eq 'InterNetwork' -and -not $lan.StartsWith('127.'))) "the address for other machines is an IPv4 address and not the loopback ('$lan')"

# ---- L: the listen address in the other scripts --------------------------------------------------------------------
# install.ps1 (its last lines and the Dashboard shortcut), stop-nibbler.ps1 and uninstall.ps1 (the busy check) name the
# server as start-nibbler.ps1 waits for it: the listen address when it is a specific one, else 127.0.0.1
Write-Host 'L: the listen address in install.ps1, stop-nibbler.ps1 and uninstall.ps1'
$cases = @('', '0.0.0.0', '::', 'localhost', '127.0.0.1', '127.0.0.2', '192.0.2.7', '2001:db8::7', '::1')
foreach ($f in 'installer\install.ps1', 'tools\stop-nibbler.ps1', 'installer\uninstall.ps1') {
    $fAst = [Management.Automation.Language.Parser]::ParseFile((Join-Path $Repo $f), [ref]$null, [ref]$null)
    $urlAst = $fAst.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-UrlHost' }, $true)
    $same = $null -ne $urlAst
    if ($same) {
        . ([scriptblock]::Create($urlAst.Extent.Text))
        foreach ($c in $cases) { if ((Get-UrlHost $c) -ne (Get-PollHost $c)) { $same = $false } }
    }
    Expect $same "$f has Get-UrlHost, with start-nibbler.ps1's rule for every case"
}
function Set-Setting([string]$Target, [hashtable]$Values) {
    $j = Settings $Target
    foreach ($k in $Values.Keys) { $j | Add-Member -NotePropertyName $k -NotePropertyValue $Values[$k] -Force }
    [IO.File]::WriteAllText((Join-Path $Target 'settings.json'), ($j | ConvertTo-Json))
}
Set-Setting $G @{ listen = '192.0.2.7'; apiKey = '' }
$r = Install $G
Expect ($r.Code -eq 0 -and (Has $r.Text 'Dashboard: http://192.0.2.7:8085/') -and (Has $r.Text 'No API key is set')) 'install.ps1 names the listen address 192.0.2.7 and reminds of the API key'
Set-Setting $G @{ listen = '0.0.0.0'; apiKey = 'k' }
$r = Install $G
Expect ($r.Code -eq 0 -and (Has $r.Text 'Dashboard: http://127.0.0.1:8085/') -and -not (Has $r.Text 'No API key is set')) '0.0.0.0 with a key: 127.0.0.1, no reminder'

# A server on 127.0.0.2 (for a LAN address) with an API key: Windows PowerShell as bin\nibbler.exe runs a stand-in that
# answers /health, and /slots only with the key; busy while the file "busy" is there
$srv = Join-Path $Work 'stand-in.ps1'
[IO.File]::WriteAllText($srv, @'
param([string]$Address, [int]$Port, [string]$Busy, [string]$Key)
$l = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Parse($Address), $Port)
$l.Start()
while ($true) {
    $c = $l.AcceptTcpClient()
    try {
        $st = $c.GetStream(); $rd = New-Object IO.StreamReader($st)
        $path = ($rd.ReadLine() -split ' ')[1]; $auth = ''
        while ($h = $rd.ReadLine()) { if ($h -like 'Authorization:*') { $auth = $h.Substring(14).Trim() } }
        $code = '200 OK'; $body = '{"status":"ok"}'
        if ($path -eq '/slots') {
            if ($auth -ne "Bearer $Key") { $code = '401 Unauthorized'; $body = '{}' }
            else { $body = '[{"id":0,"is_processing":' + $(if (Test-Path $Busy) { 'true' } else { 'false' }) + ',"state":"decode","generated":12},{"id":1,"is_processing":false,"state":"idle","generated":0}]' }
        }
        $b = [Text.Encoding]::ASCII.GetBytes($body)
        $hd = [Text.Encoding]::ASCII.GetBytes("HTTP/1.1 $code`r`nContent-Type: application/json`r`nContent-Length: $($b.Length)`r`nConnection: close`r`n`r`n")
        $st.Write($hd, 0, $hd.Length); $st.Write($b, 0, $b.Length); $st.Flush()
    } catch { } finally { $c.Close() }
}
'@)
$probe = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, 0)
$probe.Start(); $sport = $probe.LocalEndpoint.Port; $probe.Stop()
Set-Setting $G @{ listen = '127.0.0.2'; apiKey = 'k'; port = $sport }
Copy-Item -LiteralPath (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe') -Destination (Join-Path $G 'bin\nibbler.exe') -Force
$busyFile = Join-Path $Work 'busy'
New-Item -ItemType File -Force -Path $busyFile | Out-Null
$fake = Start-Process (Join-Path $G 'bin\nibbler.exe') -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$srv`"", '127.0.0.2', $sport, "`"$busyFile`"", 'k' -WindowStyle Hidden -PassThru
try {
    $up = $false
    for ($i = 0; $i -lt 50 -and -not $up; $i++) {
        try { $up = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.2:$sport/health").StatusCode -eq 200 } catch { Start-Sleep -Milliseconds 200 }
    }
    Expect $up 'the stand-in server answers on 127.0.0.2'
    $r = Invoke-Script (Join-Path $G 'stop-nibbler.ps1') @()
    Expect ($r.Code -eq 1 -and (Has $r.Text 'working on 1 request(s)') -and (Has $r.Text 'slot 0: decode, 12 tokens written') -and -not $fake.HasExited) 'stop-nibbler.ps1 asks /slots on 127.0.0.2 with the key and leaves the busy server'
    $r = Invoke-Script (Join-Path $G 'uninstall.ps1') @('-Target', $G, '-Unattended')
    Expect ($r.Code -eq 1 -and (Has $r.Text 'Nothing was removed') -and -not $fake.HasExited -and (Test-Path -LiteralPath (Join-Path $G 'bin\nibbler.exe'))) 'so does uninstall.ps1: nothing is removed'
    Remove-Item -LiteralPath $busyFile
    $r = Invoke-Script (Join-Path $G 'stop-nibbler.ps1') @()
    Expect ($r.Code -eq 0 -and (Has $r.Text 'Nibbler stopped') -and $fake.WaitForExit(5000)) 'idle, stop-nibbler.ps1 stops it'
} finally {
    if (-not $fake.HasExited) { Stop-Process -Id $fake.Id -Force -ErrorAction SilentlyContinue; [void]$fake.WaitForExit(5000) }
}

if (-not $Keep) { Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue } else { Write-Host "kept $Work" }
Write-Host ("{0} checks, {1} failed, {2:N0} s" -f $script:checks, $script:fails, $clock.Elapsed.TotalSeconds)
exit $(if ($script:fails) { 1 } else { 0 })
