# package.ps1 - makes the release of Nibbler for Mistral 5 Nano: a staging folder and
# Nibbler-Mistral-<version>-win-arm64.zip with bin\nibbler.exe from a build and any CUDA DLL it needs (none today:
# AGENTS.md wants none; one would come unchanged from the toolkit the build used, as NVIDIA's EULA lets an application
# ship it), INSTALL.txt (installer\mistral), LICENSE, THIRD-PARTY-NOTICES.md, package.json and SHA256SUMS. A
# program-only package: no installer scripts and no models.json (the Nibbler App installs it and the model; by hand
# INSTALL.txt says how). It refuses an exe that needs a DLL which is neither Windows' own nor in the package
# (dumpbin), runs it once with --help (no GPU: it must name Mistral 5 Nano and the version) and refuses to zip when
# the exe or a text file holds a private string. It builds nothing. Plain ASCII source; runs in Windows PowerShell
# 5.1 and pwsh 7.
#   package.ps1                              build\relbuild (tools\release\build-release.ps1), else the newest
#                                            build under build\ (refused: it names this machine), into build\release
#   package.ps1 -Build relmistral -Version 0.4.17 -Out D:\release
#   package.ps1 -CudaBin <folder>            where the CUDA DLLs come from when the build has no CMakeCache.txt
param(
    [string]$Build = '',            # a folder under build\ or a path; empty: the newest build with bin\nibbler.exe
    [string]$Version = '0.4.17',     # the server's kVersion (src/server/server.h): keep the two equal
    [string]$Out = '',              # empty: build\release
    [string]$CudaBin = '',          # empty: bin\arm64 of the toolkit in the build's CMakeCache.txt (CMAKE_CUDA_COMPILER)
    [switch]$NoSmoke,
    [switch]$NoZip,
    [switch]$AllowPrivateExe        # package a development build anyway (only for tests: it names this machine's folders)
)

$ErrorActionPreference = 'Continue'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# Private strings, taken from this machine at run time (this file is published too, so it names none): the Windows
# user name, git's user.email and its domain, the LAN prefix 192.168.
$words = @([regex]::Escape($env:USERNAME), '192\.168\.\d')
$email = (& git -C $Repo config user.email 2>$null) -as [string]
if ($email) {
    $words += [regex]::Escape($email.Trim())
    $domain = ($email.Trim() -split '@')[-1] -replace '\.[^.]+$', ''
    if ($domain.Length -ge 4) { $words += [regex]::Escape($domain) }
}
$Private = '(?i:' + ($words -join '|') + ')'
# Public names that hold a private word: the GitHub and Hugging Face accounts of the public repositories.
# Ignored by the scan, in exactly this spelling.
$PublicNames = @('HelgeMagnusKeck', 'HelgeKeck')
# The one private line that belongs in the package: the copyright line of LICENSE.
$Allowed = @{ 'LICENSE' = (@(Get-Content -LiteralPath (Join-Path $Repo 'LICENSE') | Where-Object { $_ -like 'Copyright*' }) | Select-Object -First 1) }
# repo path -> name at the top of the package
$Payload = [ordered]@{
    'installer\mistral\INSTALL.txt' = 'INSTALL.txt'; 'installer\THIRD-PARTY-NOTICES.md' = 'THIRD-PARTY-NOTICES.md'; 'LICENSE' = 'LICENSE'
}
$Binary = [ordered]@{}
# The DLLs nibbler.exe needs (dumpbin /dependents; the same for every DLL the package takes) must be one of:
# - Windows' own: an API set, or a DLL in System32 that Microsoft made;
# - the Visual C++ runtime: install.ps1 checks for it (package.json's vcRuntime), though the build links it statically;
# - the NVIDIA driver's: install.ps1 checks for the driver;
# - a CUDA DLL that NVIDIA's CUDA Toolkit EULA lets an application ship with it (Attachment A: cudart, cublas,
#   cublasLt), copied unchanged from the toolkit the build used into bin\ next to nibbler.exe, where Windows looks first.
# Anything else stops the package: nibbler.exe would not start on another laptop.
$ApiSetDll = '^(api-ms-win-|ext-ms-)'
$VcRuntimeDll = '^(MSVCP140|VCRUNTIME140|CONCRT140|VCCORLIB140|VCOMP140)'
$DriverDll = '^(nvcuda|nvml)\.dll$'
$CudaDll = '^(cudart64_\d+|cublas64_\d+|cublasLt64_\d+)\.dll$'

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
function Fail([string]$Text) { Say $Text Red; exit 1 }
function Get-Sha256([string]$Path) {
    $alg = if ($PSVersionTable.PSEdition -eq 'Desktop') { New-Object System.Security.Cryptography.SHA256Cng } else { [System.Security.Cryptography.SHA256]::Create() }
    $s = [IO.File]::OpenRead($Path)
    try { return ([BitConverter]::ToString($alg.ComputeHash($s)) -replace '-', '').ToLowerInvariant() } finally { $s.Dispose() }
}

# ---- The build -----------------------------------------------------------------------------------------------------
if ($Build) {
    $bd = if (Test-Path -LiteralPath $Build -PathType Container) { (Resolve-Path -LiteralPath $Build).Path } else { Join-Path $Repo "build\$Build" }
} elseif (Test-Path -LiteralPath (Join-Path $Repo 'build\relbuild\bin\nibbler.exe')) {
    $bd = Join-Path $Repo 'build\relbuild'   # tools\release\build-release.ps1
} else {
    $found = Get-ChildItem (Join-Path $Repo 'build') -Directory -ErrorAction SilentlyContinue |
        ForEach-Object { Get-Item (Join-Path $_.FullName 'bin\nibbler.exe') -ErrorAction SilentlyContinue } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $found) { Fail "No build with bin\nibbler.exe under $Repo\build." }
    $bd = Split-Path -Parent (Split-Path -Parent $found.FullName)
}
$exe = Join-Path $bd 'bin\nibbler.exe'
if (-not (Test-Path -LiteralPath $exe)) { Fail "No nibbler.exe in $bd\bin." }
if (-not $Out) { $Out = Join-Path $Repo 'build\release' }
$name = "Nibbler-Mistral-$Version-win-arm64"
$stage = Join-Path $Out $name
$zip = "$stage.zip"
Say "Packaging $exe as $name"

if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'bin') | Out-Null
Copy-Item -LiteralPath $exe -Destination (Join-Path $stage 'bin\nibbler.exe')

# ---- Text files: ASCII only, Windows line ends -----------------------------------------------------------------------
foreach ($k in $Payload.Keys) {
    $from = Join-Path $Repo $k
    if (-not (Test-Path -LiteralPath $from)) { Fail "Missing $from" }
    $t = [IO.File]::ReadAllText($from)
    if ($t -match '[^\x00-\x7F]') { Fail "$k is not plain ASCII (Windows PowerShell 5.1 would misread it)." }
    [IO.File]::WriteAllText((Join-Path $stage $Payload[$k]), ($t -replace "`r?`n", "`r`n"), [Text.Encoding]::ASCII)
}
foreach ($k in $Binary.Keys) {
    $from = Join-Path $Repo $k
    if (-not (Test-Path -LiteralPath $from)) { Fail "Missing $from" }
    Copy-Item -LiteralPath $from -Destination (Join-Path $stage $Binary[$k])
}

# ---- The exe's DLLs -------------------------------------------------------------------------------------------------
$bytes = [IO.File]::ReadAllBytes($exe)
$peAt = [BitConverter]::ToInt32($bytes, 0x3C)
$linker = '{0}.{1}' -f $bytes[$peAt + 24 + 2], $bytes[$peAt + 24 + 3]   # optional header: major, minor linker version
$dumpbin = (Get-Command dumpbin -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $dumpbin) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $dumpbin = & $vswhere -latest -products * -prerelease -find 'VC\Tools\MSVC\**\bin\Hostarm64\arm64\dumpbin.exe' 2>$null | Select-Object -First 1
    }
}
# Without dumpbin the DLLs nibbler.exe needs are unknown, and a package that lacks one does not start elsewhere
if (-not $dumpbin) { Fail 'dumpbin.exe not found (Visual Studio Build Tools, ARM64 tools): the DLLs nibbler.exe needs cannot be checked.' }
function Get-Dependents([string]$Path) {
    @(& $dumpbin /nologo /dependents $Path | ForEach-Object { if ($_ -match '^\s+(\S+\.dll)\s*$') { $Matches[1] } })
}
# The CUDA DLLs come from the toolkit the build was made with: the ones nibbler.exe was linked against
if (-not $CudaBin) {
    $cache = Join-Path $bd 'CMakeCache.txt'
    $nvcc = $null
    if (Test-Path -LiteralPath $cache) { $nvcc = Select-String -LiteralPath $cache -Pattern '^CMAKE_CUDA_COMPILER:FILEPATH=(.+)$' | Select-Object -First 1 }
    if ($nvcc) {
        $cudaRoot = Split-Path -Parent (Split-Path -Parent ($nvcc.Matches[0].Groups[1].Value.Trim() -replace '/', '\'))
        foreach ($c in (Join-Path $cudaRoot 'bin\arm64'), (Join-Path $cudaRoot 'bin')) {
            if (-not $CudaBin -and (Test-Path -LiteralPath $c -PathType Container)) { $CudaBin = $c }
        }
    }
}
$exeDeps = Get-Dependents $exe
Say ("  nibbler.exe needs: {0}" -f ($exeDeps -join ', '))
$vc = @(); $lacking = @()
$Shipped = New-Object System.Collections.ArrayList   # file names in bin\ besides nibbler.exe, in the order found
$dllFrom = @{}                                       # name -> the toolkit's file
$todo = New-Object System.Collections.ArrayList      # (who, path) whose DLLs are to be checked
[void]$todo.Add(@('nibbler.exe', $exe))
for ($i = 0; $i -lt $todo.Count; $i++) {
    $who = $todo[$i][0]
    $deps = if ($i -eq 0) { $exeDeps } else { Get-Dependents $todo[$i][1] }
    foreach ($d in $deps) {
        if ($d -match $ApiSetDll -or $d -match $DriverDll -or $dllFrom.ContainsKey($d)) { continue }
        if ($d -match $VcRuntimeDll) { if ($vc -notcontains $d) { $vc += $d }; continue }
        $sys = Get-Item -LiteralPath (Join-Path $env:SystemRoot "System32\$d") -ErrorAction SilentlyContinue
        if ($sys -and $sys.VersionInfo.CompanyName -eq 'Microsoft Corporation') { continue }
        $f = $null
        if ($CudaBin -and $d -match $CudaDll) { $f = Get-Item -LiteralPath (Join-Path $CudaBin $d) -ErrorAction SilentlyContinue }
        if ($f) {
            $dllFrom[$d] = $f.FullName
            [void]$Shipped.Add($f.Name)
            [void]$todo.Add(@($f.Name, $f.FullName))
        } else { $lacking += "$d (for $who)" }
    }
}
if ($lacking.Count) {
    $where = if ($CudaBin) { $CudaBin } else { 'the build''s toolkit, which its CMakeCache.txt does not name (-CudaBin)' }
    Fail ("  nibbler.exe needs DLLs that are neither Windows' own nor in the package: {0}. The package takes only the CUDA DLLs NVIDIA lets an application ship (cudart, cublas, cublasLt), from {1}." -f ($lacking -join ', '), $where)
}
foreach ($n in $Shipped) {
    # NVIDIA's own file, unchanged: the EULA lets an application ship it, not change it
    $src = $dllFrom[$n]
    $sig = Get-AuthenticodeSignature -LiteralPath $src
    if ("$($sig.Status)" -ne 'Valid' -or -not $sig.SignerCertificate -or $sig.SignerCertificate.Subject -notmatch 'O=NVIDIA Corporation') {
        Fail ("  {0}: its signature is {1}, not NVIDIA's; the package takes only NVIDIA's unchanged files." -f $src, $sig.Status)
    }
    Copy-Item -LiteralPath $src -Destination (Join-Path $stage "bin\$n")
    Say ("  bin\{0}: {1:N0} MB, signed by NVIDIA, from {2}" -f $n, ((Get-Item -LiteralPath $src).Length / 1MB), (Split-Path -Parent $src))
}
$vcRuntime = ''
if ($vc.Count) {
    $vcRuntime = $linker
    Say ("  WARNING: nibbler.exe uses {0}: the user's PC needs the Visual C++ runtime (ARM64) {1} or newer; install.ps1 checks for it. A static runtime (/MT) would remove this." -f ($vc -join ', '), $linker) Yellow
}
$ascii = [Text.Encoding]::ASCII.GetString($bytes)
$hits = @([regex]::Matches($ascii, '[ -~]{0,40}' + $Private + '[ -~]{0,40}') | ForEach-Object { $_.Value })
# UTF-16 strings as well (a wide literal, such as an assert's file name), at both byte offsets: the word first, then
# the text around it
foreach ($skip in 0, 1) {
    $wide = [Text.Encoding]::Unicode.GetString($bytes, $skip, $bytes.Length - $skip)
    foreach ($m in [regex]::Matches($wide, $Private)) {
        $a = [Math]::Max(0, $m.Index - 40)
        $hits += ($wide.Substring($a, [Math]::Min($wide.Length, $m.Index + $m.Length + 40) - $a) -replace '[^ -~]', '.')
    }
}
$hits = @($hits | Sort-Object -Unique)
if ($hits.Count) {
    # A development build has this machine's folders and the source paths of -lineinfo in it; a release build
    # (tools\release\build-release.ps1, NIBBLER_RELEASE) has neither.
    $msg = "nibbler.exe holds {0} private strings (development folders, source paths), e.g. {1}. Build it with tools\release\build-release.ps1." -f $hits.Count, $hits[0]
    if (-not $AllowPrivateExe) { Fail "  $msg" }
    Say "  WARNING: $msg" Yellow
} else { Say '  no private strings in nibbler.exe' Green }

# ---- package.json: the version, for the Nibbler App --------------------------------------------------------
$commit = ''
if (Get-Command git -ErrorAction SilentlyContinue) { $commit = (& git -C $Repo rev-parse --short HEAD 2>$null) }
# bin: every file of the package's bin\, which install.ps1 and the Nibbler app require before they install anything
$pkg = [ordered]@{ name = 'Nibbler for Mistral 5 Nano'; version = $Version; commit = [string]$commit; build = (Split-Path -Leaf $bd); vcRuntime = $vcRuntime
                   bin = @(@($Shipped) + 'nibbler.exe') }
[IO.File]::WriteAllText((Join-Path $stage 'package.json'), (($pkg | ConvertTo-Json) -replace "`r?`n", "`r`n") + "`r`n", [Text.Encoding]::ASCII)

# ---- Smoke test: the packaged exe's --help (no GPU) names Mistral 5 Nano and the version ---------------------------
if (-not $NoSmoke) {
    $help = (& (Join-Path $stage 'bin\nibbler.exe') --help 2>&1 | Out-String)
    $first = (($help -split "`r?`n") | Select-Object -First 1)
    if ($help -notmatch [regex]::Escape("nibbler $Version - the Nibbler server for Mistral 5 Nano")) {
        Fail "Smoke test: nibbler.exe --help does not say 'nibbler $Version - the Nibbler server for Mistral 5 Nano' (it says: $first)."
    }
    Say "  smoke test: $first" Green
}

# ---- No private strings in the text files ---------------------------------------------------------------------------
$found = @()
foreach ($f in Get-ChildItem -LiteralPath $stage -Recurse -File | Where-Object { $_.FullName -notlike "$stage\bin\*" -and $_.FullName -notlike "$stage\models\*" -and $_.Extension -ne '.ico' }) {
    $n = 0
    foreach ($line in [IO.File]::ReadAllLines($f.FullName)) {
        $n++
        $l = $line
        foreach ($p in $PublicNames) { $l = $l.Replace($p, '<public>') }
        if ($l -match $Private -and -not ($Allowed.ContainsKey($f.Name) -and $line.Trim() -eq $Allowed[$f.Name])) {
            $found += ('{0}:{1}: {2}' -f $f.FullName.Substring($stage.Length + 1), $n, $line.Trim())
        }
    }
}
if ($found.Count) { $found | ForEach-Object { Say "    $_" Red }; Fail ("{0} private string(s) in the package's text files; nothing was zipped." -f $found.Count) }
Say '  no private strings in the text files' Green

# ---- SHA256SUMS, then the zip ----------------------------------------------------------------------------------------
$sums = foreach ($f in Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object FullName) {
    '{0} *{1}' -f (Get-Sha256 $f.FullName), ($f.FullName.Substring($stage.Length + 1) -replace '\\', '/')
}
# LF line ends, so "sha256sum -c SHA256SUMS" works as well as PowerShell
[IO.File]::WriteAllText((Join-Path $stage 'SHA256SUMS'), (($sums -join "`n") + "`n"), [Text.Encoding]::ASCII)
Say ("  SHA256SUMS: {0} files" -f @($sums).Count)
if ($NoZip) { Say "Staged in $stage (no zip)." Green; exit 0 }
Add-Type -AssemblyName System.IO.Compression.FileSystem
$t0 = Get-Date
[IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip, [IO.Compression.CompressionLevel]::Optimal, $true)
$zi = Get-Item -LiteralPath $zip
$zipSha = Get-Sha256 $zip
Say ("Made {0} ({1:N0} MB in {2:N0} s), sha256 {3}" -f $zip, ($zi.Length / 1MB), ((Get-Date) - $t0).TotalSeconds, $zipSha) Green
# SHA256SUMS beside the zip, for the release page (docs/release.md): the zip's line; the lines of other files in the
# folder (the Linux tar.gz, when package.sh's SHA256SUMS lines were put here) are kept while their files are there
$sumsOut = Join-Path $Out 'SHA256SUMS'
$lines = @()
if (Test-Path -LiteralPath $sumsOut) {
    foreach ($l in [IO.File]::ReadAllLines($sumsOut)) {
        if ($l -match '^[0-9a-f]{64} \*(.+)$' -and $Matches[1] -ne (Split-Path -Leaf $zip) -and
            (Test-Path -LiteralPath (Join-Path $Out $Matches[1]) -PathType Leaf)) { $lines += $l }
    }
}
$lines += '{0} *{1}' -f $zipSha, (Split-Path -Leaf $zip)
$lines = @($lines | Sort-Object { ($_ -split '\*', 2)[1] })
[IO.File]::WriteAllText($sumsOut, (($lines -join "`n") + "`n"), [Text.Encoding]::ASCII)
Say ("  {0}: {1} file(s)" -f $sumsOut, $lines.Count)
exit 0
