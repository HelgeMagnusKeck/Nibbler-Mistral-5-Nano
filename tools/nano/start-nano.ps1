# start-nano.ps1 - starts this fork's nibbler.exe with Mistral 5 Nano (127.0.0.1:8085 by default) in a window of its
# own, minimized or hidden, keeps the system and the display awake while it runs (a standby while the GPU runs a model
# bluescreens this Surface), waits until /health answers and records the server's PID for stop-nano.ps1.
# Windows PowerShell 5.1 and pwsh.
#   start-nano.ps1                     the newest build under build\ whose nibbler.exe has the Nano engine linked in
#   start-nano.ps1 -Best               every measured speed option (the user's test of 2026-12-20): 8 slots, trunk8,
#                                      head8 + screen, trunk4 gdp,dsa,dense,shared (calibrated) and mtp (the MTP
#                                      block, rounded at load), the prompt options, mtp 1 over 32,768 ids, copy 32, kv8,
#                                      moe_sparse, 3 snapshots per slot with snap stride 8,192, and
#                                      context 262,144 asked for (the engine fits it to the free GPU memory: about 143-147K
#                                      at 8 slots); any option given as well wins over the preset
#   start-nano.ps1 -Build nanosrvx     the build in build\nanosrvx
#   start-nano.ps1 -Trunk8 -Head8      the Nano engine's 8-bit options (--trunk8: block linears, --head8: output head)
#   start-nano.ps1 -Trunk8 -Router8    the expert routers 8-bit too (--router8)
#   start-nano.ps1 -Trunk4 -Head8      block linears as NVFP4 (--trunk4), the head 8-bit
#   start-nano.ps1 -Head8 -HeadScreen  the 8-bit head screened by a 4-bit copy (--head-screen; the 8-bit head in host
#                                      memory); -HeadScreenIds N: at most N ids rescored per row (default 16,384)
#   start-nano.ps1 -Trunk4 -Trunk4Groups gdp,dsa   only those groups NVFP4 (gdp, dsa, dense, shared, latent, mtp)
#   start-nano.ps1 -Trunk4 -Trunk4Skip 0-2,38-39   those blocks left out of trunk4 (K8 with -Trunk8)
#   start-nano.ps1 -Trunk4 -Trunk4File D:\Models\nano-w4cal\trunk-nvfp4.safetensors   calibrated NVFP4 values
#                                      (tools/w4cal/nano_w4cal.py) for the matrices the file holds
#   start-nano.ps1 -Trunk8 -PromptA8   prompt chunks on 8-bit rows (int8 tensor cores: faster reading; --prompt-a8);
#                                      -PromptA8Form 2: a scale per 32 values instead of per row (closer, slower)
#   start-nano.ps1 -PromptMoe4         prompt chunks' routed experts on two-term FP4 rows (FP4 tensor cores: faster
#                                      reading; --prompt-moe4)
#   start-nano.ps1 -Kv8                 the attention caches' K|V in the trained FP8 form (528 instead of 1,024 bytes
#                                      per layer and token: more context per slot; --kv8)
#   start-nano.ps1 -Kv8 -PromptDsa8    prompt chunks' attention on 8-bit tensor cores (faster reading; --prompt-dsa8;
#                                      only with -Kv8)
#   start-nano.ps1 -KvPool             the attention caches as one pool for all slots (--kv-pool; the same tokens): a long
#                                      request takes what short ones leave; it keeps more conversations than slots, which
#                                      share a common beginning, and gives the old ones up when full
#   start-nano.ps1 -Best -KvDiskDir "$env:LOCALAPPDATA\Nibbler\kv-cache"  keep the cached conversations across a restart
#                                      (--kv-disk-dir; off by default: it stores what users wrote; the folder is made
#                                      readable by you alone): stop-nano.ps1 writes them, the first turn after a start
#                                      reads its conversation back; -KvDiskGib N the most the folder holds (the server's 8)
#   start-nano.ps1 -MoeSparse          the routed experts' w2 read only the hidden units in use (--moe-sparse)
#   start-nano.ps1 -MoeSparse -NoExpertS2  their block scales as E4M3 bytes instead of 2-bit steps (--no-expert-s2;
#                                      the same numbers, 4.6 GiB more memory, slower expert products)
#   start-nano.ps1 -Trunk4 -PromptT4x2 prompt chunks' NVFP4 block linears on two-term FP4 rows instead of 16-bit rows
#                                      (FP4 tensor cores: faster reading; --prompt-t4x2; only with -Trunk4)
#   start-nano.ps1 -PromptGdpc         prompt chunks' GDP layers in chunks of 16 tokens on tensor cores (faster
#                                      reading; --prompt-gdpc)
#   start-nano.ps1 -Slots 2            requests at once (default 4)
#   start-nano.ps1 -Ctx 32768          context per request (default 131,072, fitted to the free GPU memory; caches:
#                                      ctx x slots x about 9 KiB)
#   start-nano.ps1 -Ctx 32768 -CtxStrict   the server stops when that context does not fit instead of taking a
#                                      smaller one (--ctx-strict)
#   start-nano.ps1 -Mtp 2 -MtpHot 32768  MTP drafts: 2 per round, scored over 32,768 frequent ids (options, default off)
#   start-nano.ps1 -Best -Mtp 3 -MtpAuto  MTP drafts 0..3 per round, chosen from the drafts' probability and the
#                                      measured costs (--mtp-auto, lever 56; option, default off)
#   start-nano.ps1 -Best -Mtp 1 -MtpSample  sampled requests' drafts drawn and tested against the model's distribution
#                                      (--mtp-sample, lever 18; more drafts kept, other text per seed; default off)
#   start-nano.ps1 -Copy 16           copy drafts: up to 16 per round where the text repeats earlier text (rewrites,
#                                      edits; option, default off)
#   start-nano.ps1 -Best -CopyWide 128  with -Copy 16 or more: a confirmed copy may verify 64 or 128 rows in one round
#                                      (--copy-wide, lever 15; option, default off)
#   start-nano.ps1 -Best -CopyCorpus 64  with -Copy: 64 MiB of what earlier requests wrote as copy drafts for later
#                                      ones (a retry, the same task again; --copy-corpus, lever 75; option, default
#                                      off: a timing side channel between users, requests with a cache_salt stay out)
#   start-nano.ps1 -SnapStride 8192    conversation cache: also a snapshot every 8,192 tokens of a long read and one
#                                      where a prompt leaves the cached one (a new question on the same document)
#   start-nano.ps1 -Snapshots 4        conversation cache: state snapshots per slot (0: the server's 2; 28.4 MB each)
#   start-nano.ps1 -NoCache            no conversation cache (every prompt read from the start)
#   start-nano.ps1 -Hidden             no window at all; the output is in the log (build\<build>\nano-<port>.log)
#   start-nano.ps1 -Port 8086          another port (one server per port)
#   start-nano.ps1 -Fake               tests only: the fake engine (no GPU; reads only tekken.json)
param(
    [string]$Build = '',        # a folder under build\; empty: the newest build with the Nano engine
    [int]$Port = 8085,
    [int]$Slots = 4,
    [int]$Ctx = 0,              # 0: nibbler's default (131,072, fitted to the free GPU memory)
    [string]$Models = 'D:\Models\Mistral-5-Nano-95B-A7B-Preview',   # the checkpoint folder
    [string]$Listen = '127.0.0.1',   # 0.0.0.0 for the LAN (then also set an API key)
    [string]$ApiKey = '',
    [switch]$Trunk8,
    [switch]$Router8,           # with -Trunk8: the expert routers as 8-bit rows too (option, default off)
    [switch]$Head8,
    [switch]$Trunk4,            # block linears as NVFP4 (option, default off)
    [string]$Trunk4Groups = '', # with -Trunk4: only these groups (comma list; empty: all)
    [string]$Trunk4Skip = '',   # with -Trunk4: blocks left out (e.g. 0-2,12,38-39; empty: none)
    [string]$Trunk4File = '',   # with -Trunk4: the calibrated side file (empty: rounded at load)
    [switch]$PromptA8,          # with -Trunk8: prompt chunks' 8-bit linears on 8-bit rows (option, default off)
    [int]$PromptA8Form = 1,     # with -PromptA8: 1 a scale per row, 2 a scale per 32 values
    [switch]$HeadScreen,        # with -Head8: decode rows through the head screen (option, default off)
    [int]$HeadScreenIds = 0,    # with -HeadScreen: ids rescored per row at most (0: the server's default, 16,384)
    [switch]$PromptMoe4,        # prompt chunks' routed experts on two-term FP4 rows (option, default off)
    [switch]$Kv8,               # attention K|V caches in FP8 (option, default off)
    [switch]$PromptDsa8,        # with -Kv8: prompt chunks' attention on 8-bit tensor cores (option, default off)
    [switch]$KvPool,            # attention caches as one pool shared by all slots (option, default off)
    [string]$KvDiskDir = '',    # conversations kept across a restart: their folder (option, default off)
    [double]$KvDiskGib = 0,     # with -KvDiskDir: the most it holds in GiB (0: the server's default, 8)
    [switch]$MoeSparse,         # routed experts' w2 over the hidden units in use (option, default off)
    [switch]$NoExpertS2,        # with -MoeSparse: the experts' scales as E4M3 bytes, not 2-bit steps (default: 2-bit)
    [switch]$PromptT4x2,        # with -Trunk4: prompt chunks' NVFP4 block linears on two-term FP4 rows (option, default off)
    [switch]$PromptGdpc,        # prompt chunks' GDP layers in chunks of 16 tokens on tensor cores (option, default off)
    [int]$Mtp = 0,              # MTP draft tokens per round (0..3; 0 off)
    [int]$MtpHot = 0,           # with -Mtp: drafts over this many frequent ids (0: the whole head)
    [switch]$MtpAuto,           # with -Mtp: drafts per round 0..Mtp from their probability (option, default off)
    [switch]$MtpSample,         # with -Mtp: sampled requests' drafts drawn from the head's distribution (option, default off)
    [int]$Copy = 0,             # copy drafts per round at most (2..32; 0 off)
    [int]$CopyWide = 0,         # with -Copy 16+: wide copy windows of up to 64 or 128 rows (0 off)
    [int]$CopyCorpus = 0,       # with -Copy: MiB of earlier requests' text as copy drafts (1..4096; 0 off)
    [int]$SnapStride = 0,       # conversation cache: a snapshot every this many tokens of a read (0 off)
    [int]$Snapshots = 0,        # conversation cache: snapshots per slot (0: the server's default, 2)
    [int]$PromptChunk = 0,      # prompt rows per pass (0: the engine's default; at most 16384)
    [int]$PromptBudget = 0,     # prompt rows per round while other requests write (0: a whole chunk; measured slower, README "A prompt budget while others write")
    [switch]$NoCache,           # no conversation cache
    [switch]$CtxStrict,         # a -Ctx that does not fit stops the server instead of a smaller context
    [switch]$Best,              # every measured speed option; options given as well win
    [switch]$Hidden,            # no window (default: a minimized one that stays open if the server ends)
    [switch]$Fake,
    [int]$WaitSec = 600         # the checkpoint loads in minutes, not seconds
)

# ---- -Best: the measured set; an option the caller gave stays as given ----------
if ($Best) {
    $preset = [ordered]@{
        Slots = 8; Trunk8 = $true; Head8 = $true; HeadScreen = $true; Trunk4 = $true
        Trunk4Groups = 'gdp,dsa,dense,shared,mtp'; Trunk4File = 'D:\Models\nano-w4cal\trunk-nvfp4.safetensors'
        PromptA8 = $true; PromptA8Form = 2; PromptMoe4 = $true; PromptT4x2 = $true; Mtp = 1; MtpHot = 32768
        Copy = 32; Kv8 = $true; MoeSparse = $true; Ctx = 262144; SnapStride = 8192; Snapshots = 3
    }
    foreach ($k in $preset.Keys) {
        if ($PSBoundParameters.ContainsKey($k)) { continue }
        $v = $preset[$k]
        if ($v -is [bool]) { $v = [switch]$v }
        Set-Variable -Name $k -Value $v
    }
    if (-not (Test-Path $Trunk4File)) { Write-Host "-Best: the calibrated file $Trunk4File is missing (give -Trunk4File)." -ForegroundColor Red; exit 1 }
}

$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$PidFile = Join-Path ([IO.Path]::GetTempPath()) "nibbler-nano-$Port.json"
function Q([string]$Text) { "'" + $Text.Replace("'", "''") + "'" }   # a PowerShell string literal for the window's command

# This fork's nibbler.exe names Mistral 5 Nano in its help; one built without src/nano says it needs --fake.
function Get-Kind([string]$Path) {
    $text = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($Path))
    if (-not $text.Contains('the Nibbler server for Mistral 5 Nano')) { return 'other' }
    if ($text.Contains('built without src/nano; start with --fake')) { return 'fake-only' }
    return 'nano'
}

# ---- Which nibbler.exe ------------------------------------------------------
if ($Build) {
    $exe = Join-Path $Repo "build\$Build\bin\nibbler.exe"
    if (-not (Test-Path $exe)) { Write-Host "No nibbler.exe in build\$Build\bin." -ForegroundColor Red; exit 1 }
    $kind = Get-Kind $exe
    if ($kind -eq 'other') { Write-Host "build\$Build\bin\nibbler.exe is not the Mistral 5 Nano server." -ForegroundColor Red; exit 1 }
    if ($kind -eq 'fake-only' -and -not $Fake) {
        Write-Host "build\$Build was built without src/nano (fake engine only); build with src/nano or start with -Fake." -ForegroundColor Red
        exit 1
    }
} else {
    $found = Get-ChildItem (Join-Path $Repo 'build') -Directory -ErrorAction SilentlyContinue |
        ForEach-Object { Get-Item (Join-Path $_.FullName 'bin\nibbler.exe') -ErrorAction SilentlyContinue } |
        Sort-Object LastWriteTime -Descending |
        Where-Object { $k = Get-Kind $_.FullName; $k -eq 'nano' -or ($Fake -and $k -eq 'fake-only') } |
        Select-Object -First 1
    if (-not $found) { Write-Host "No build under $Repo\build has a nibbler.exe with the Nano engine." -ForegroundColor Red; exit 1 }
    $exe = $found.FullName
}
$buildDir = Split-Path -Parent (Split-Path -Parent $exe)
$log = Join-Path $buildDir "nano-$Port.log"
if (-not (Test-Path (Join-Path $Models 'tekken.json'))) { Write-Host "No tekken.json in $Models (the checkpoint folder)." -ForegroundColor Red; exit 1 }

# ---- Already running? -------------------------------------------------------
$owner = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
if ($owner) {
    $p = Get-Process -Id $owner.OwningProcess -ErrorAction SilentlyContinue
    $mine = $false
    if ($p -and (Test-Path $PidFile)) {
        try { $rec = Get-Content -Raw $PidFile | ConvertFrom-Json; $mine = [int]$rec.pid -eq $p.Id } catch { }
    }
    if ($mine) { Write-Host "Mistral 5 Nano is already running on port $Port (PID $($p.Id), $($p.Path))." -ForegroundColor Yellow; exit 0 }
    Write-Host "Port $Port is in use by $($p.ProcessName) (PID $($owner.OwningProcess)); nothing started (use -Port)." -ForegroundColor Red
    exit 1
}
# Other LLM servers hold GPU memory the Nano engine needs: say so, the log shows if the load failed.
if (-not $Fake) {
    foreach ($o in @(Get-Process llama-server, basalt, nibbler -ErrorAction SilentlyContinue)) {
        Write-Host "Note: $($o.ProcessName) (PID $($o.Id)) is running and uses GPU memory." -ForegroundColor Yellow
    }
}

# ---- Start it in its own window -----------------------------------------------
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) { 'pwsh' } else { 'powershell' }
$serverArgs = "--port $Port --slots $Slots --host $Listen --models $(Q $Models)"
if ($Ctx -gt 0) { $serverArgs += " --ctx $Ctx" }
if ($CtxStrict) { $serverArgs += ' --ctx-strict' }
if ($ApiKey) { $serverArgs += " --api-key $(Q $ApiKey)" }
if ($Trunk8) { $serverArgs += ' --trunk8' }
if ($Router8) { $serverArgs += ' --router8' }
if ($Head8) { $serverArgs += ' --head8' }
if ($Head8 -and $HeadScreen) { $serverArgs += $(if ($HeadScreenIds -gt 0) { " --head-screen $HeadScreenIds" } else { ' --head-screen' }) }
if ($Trunk4) { $serverArgs += $(if ($Trunk4Groups) { " --trunk4 $Trunk4Groups" } else { ' --trunk4' }) }
if ($Trunk4 -and $Trunk4Skip) { $serverArgs += " --trunk4-skip $Trunk4Skip" }
if ($Trunk4 -and $Trunk4File) { $serverArgs += " --trunk4-file $(Q $Trunk4File)" }
if ($Mtp -gt 0) { $serverArgs += " --mtp $Mtp" }
if ($Mtp -gt 0 -and $MtpHot -gt 0) { $serverArgs += " --mtp-hot $MtpHot" }
if ($Mtp -gt 0 -and $MtpAuto) { $serverArgs += " --mtp-auto" }
if ($Mtp -gt 0 -and $MtpSample) { $serverArgs += " --mtp-sample" }
if ($Copy -gt 0) { $serverArgs += " --copy $Copy" }
if ($Copy -gt 0 -and $CopyWide -gt 0) { $serverArgs += " --copy-wide $CopyWide" }
if ($Copy -gt 0 -and $CopyCorpus -gt 0) { $serverArgs += " --copy-corpus $CopyCorpus" }
if ($SnapStride -gt 0) { $serverArgs += " --snap-stride $SnapStride" }
if ($Snapshots -gt 0) { $serverArgs += " --snapshots $Snapshots" }
if ($PromptChunk -gt 0) { $serverArgs += " --prompt-chunk $PromptChunk" }
if ($PromptBudget -gt 0) { $serverArgs += " --prompt-budget $PromptBudget" }
if ($PromptA8) { $serverArgs += " --prompt-a8 $PromptA8Form" }
if ($PromptMoe4) { $serverArgs += " --prompt-moe4" }
if ($PromptT4x2) { $serverArgs += " --prompt-t4x2" }
if ($PromptGdpc) { $serverArgs += " --prompt-gdpc" }
if ($Kv8) { $serverArgs += " --kv8" }
if ($Kv8 -and $PromptDsa8) { $serverArgs += " --prompt-dsa8" }
if ($KvPool) { $serverArgs += " --kv-pool" }
if ($MoeSparse) { $serverArgs += " --moe-sparse" }
if ($NoExpertS2) { $serverArgs += " --no-expert-s2" }
if ($NoCache) { $serverArgs += ' --no-cache' }
if ($KvDiskDir -and -not $Fake) {
    $serverArgs += " --kv-disk-dir $(Q $KvDiskDir)"
    if ($KvDiskGib -gt 0) { $serverArgs += ' --kv-disk-gib ' + $KvDiskGib.ToString([Globalization.CultureInfo]::InvariantCulture) }
}
if ($Fake) { $serverArgs = '--fake ' + $serverArgs }
$title = "Nibbler Nano :$Port"
# The window keeps the system and the display awake for as long as the server runs (2147483651 = ES_CONTINUOUS |
# ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED on its thread; the Nano engine also holds a power request of its own), and
# lets go (ES_CONTINUOUS alone) when the server ends, also when the window stays open to show an error.
$cmd = "`$Host.UI.RawUI.WindowTitle = '$title'; " +
       "Add-Type -Namespace NibblerNano -Name Power -MemberDefinition '[DllImport(""kernel32.dll"")] public static extern uint SetThreadExecutionState(uint flags);'; " +
       "[void][NibblerNano.Power]::SetThreadExecutionState([uint32]2147483651); " +
       "Set-Location $(Q (Split-Path -Parent $exe)); " +
       "try { & $(Q $exe) $serverArgs 2>&1 | ForEach-Object { `"`$_`" } | Tee-Object -FilePath $(Q $log) } " +
       "finally { [void][NibblerNano.Power]::SetThreadExecutionState([uint32]2147483648) }"
$enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($cmd))
Write-Host "Starting $exe"
Write-Host "  port $Port, $Slots slots, listening on $Listen, checkpoint $Models; log $log"
if ($Trunk8 -or $Head8) { Write-Host "  8-bit: $(if ($Trunk8) { 'trunk8 ' })$(if ($Trunk8 -and $Router8) { 'router8 ' })$(if ($Head8) { 'head8' })$(if ($Head8 -and $HeadScreen) { ', head screen' })" }
if ($Router8 -and -not $Trunk8) { Write-Host '  -Router8 needs -Trunk8: off' -ForegroundColor Yellow }
if ($HeadScreen -and -not $Head8) { Write-Host '  -HeadScreen needs -Head8: off' -ForegroundColor Yellow }
if ($Trunk4) { Write-Host "  NVFP4: trunk4 $(if ($Trunk4Groups) { $Trunk4Groups } else { 'all' })$(if ($Trunk4Skip) { ", blocks $Trunk4Skip left out" })$(if ($Trunk4File) { ", calibrated values from $Trunk4File" })" }
if ($PromptA8) { Write-Host "  prompt_a8: 8-bit prompt rows ($(if ($PromptA8Form -eq 2) { 'a scale per 32 values' } else { 'a scale per row' }))$(if (-not $Trunk8) { ' - needs -Trunk8, off without it' })" }
if ($PromptMoe4) { Write-Host "  prompt_moe4: the prompt's routed experts on two-term FP4 rows" }
if ($PromptT4x2) { Write-Host "  prompt_t4x2: the prompt's NVFP4 block linears on two-term FP4 rows$(if (-not $Trunk4) { ' - needs -Trunk4, off without it' })" }
if ($PromptGdpc) { Write-Host "  prompt_gdpc: the prompt's GDP layers in chunks of 16 tokens on tensor cores" }
if ($Kv8) { Write-Host "  kv8: FP8 K|V caches" }
if ($PromptDsa8) { Write-Host "  prompt_dsa8: the prompt's attention on 8-bit tensor cores$(if (-not $Kv8) { ' - needs -Kv8, off without it' })" }
if ($KvPool) { Write-Host "  kv pool: one cache pool shared by all slots" }
if ($KvDiskDir) { Write-Host "  conversations kept across a restart in $KvDiskDir$(if ($NoCache) { ' - needs the conversation cache, off without it' })" }
if ($MoeSparse) { Write-Host "  moe_sparse: expert w2 over the hidden units in use$(if ($NoExpertS2) { ', E4M3 expert scales' } else { ', 2-bit expert scales' })" }
if ($Mtp -gt 0) { Write-Host "  MTP: $(if ($MtpAuto) { "0..$Mtp drafts per round by their probability" } else { "$Mtp drafts per round" })$(if ($MtpHot -gt 0) { ", over $MtpHot hot ids" })$(if ($MtpSample) { ', drawn for sampled requests' })" }
if ($Copy -gt 0) { Write-Host "  copy drafts: up to $Copy per round$(if ($CopyWide -gt 0) { ", wide windows up to $CopyWide rows" })" }
if ($Fake) { Write-Host '  FAKE ENGINE' -ForegroundColor Yellow }
$shellArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass')
if (-not $Hidden) { $shellArgs += '-NoExit' }   # a hidden window that stayed would be left forever
$shellArgs += @('-EncodedCommand', $enc)
$style = if ($Hidden) { 'Hidden' } else { 'Minimized' }
$proc = Start-Process $shell -ArgumentList $shellArgs -WindowStyle $style -PassThru

# ---- Record the server's PID, wait until it answers ----------------------------
# The server is the window's child: recorded as soon as it runs, so stop-nano.ps1 works during the load too.
function Find-Server {
    $child = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($proc.Id) AND Name = 'nibbler.exe'" -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $child) { return $null }
    $p = Get-Process -Id $child.ProcessId -ErrorAction SilentlyContinue
    if ($p) {
        [ordered]@{
            pid = $p.Id; start_ticks = $p.StartTime.ToUniversalTime().Ticks; exe = $exe; port = $Port
            window_pid = $proc.Id; window_start_ticks = $proc.StartTime.ToUniversalTime().Ticks; log = $log
        } | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8
    }
    return $p
}
$t0 = Get-Date
$server = $null
while (((Get-Date) - $t0).TotalSeconds -lt $WaitSec) {
    Start-Sleep -Milliseconds 500
    if (-not $server) { $server = Find-Server }
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$Port/health"
        if ($r.StatusCode -eq 200) {
            # it can answer before the loop saw it: look once more (the port's owner is a child of the window)
            for ($i = 0; -not $server -and $i -lt 10; ++$i) { $server = Find-Server; if (-not $server) { Start-Sleep -Milliseconds 300 } }
            if (-not $server) {
                Write-Host "The server answers, but its process was not found under the window (PID $($proc.Id)); stop-nano.ps1 cannot stop it." -ForegroundColor Red
                exit 1
            }
            Write-Host ("Mistral 5 Nano is ready on port {0} after {1:N0} s (PID {2})." -f $Port, ((Get-Date) - $t0).TotalSeconds, $server.Id) -ForegroundColor Green
            Write-Host "Dashboard: http://127.0.0.1:$Port/   Stop: pwsh -File tools\nano\stop-nano.ps1$(if ($Port -ne 8085) { " -Port $Port" })"
            exit 0
        }
    } catch { }
    # the server ended while loading (after 15 s: a new window can take several seconds to start it)
    $gone = if ($server) { $server.HasExited } else { ((Get-Date) - $t0).TotalSeconds -gt 15 }
    if ($gone -or $proc.HasExited) {
        Write-Host "The server ended while starting. The last lines of its log:" -ForegroundColor Red
        Get-Content $log -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
        Remove-Item $PidFile -ErrorAction SilentlyContinue
        exit 1
    }
}
Write-Host "The server did not answer within $WaitSec s; see $log (stop it with stop-nano.ps1)." -ForegroundColor Red
exit 1
