# export.ps1 - writes a copy of the repository for a public release: the files git tracks at a commit less those of
# tools\release\not-public.txt (research notes, design records, agent instructions), with this
# machine's paths replaced by placeholders and tests\text\golden.bin rebuilt from the cleaned texts, then checks every
# file (text and binary) for private strings and fails if one is left. It publishes nothing; the private repository
# is not changed. Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   export.ps1 -Out D:\nibbler-public               HEAD
#   export.ps1 -Out D:\nibbler-public -Commit master
# The private strings are not written in this file (it is exported too): they come from this machine at run time:
# the Windows user name, git's user.email and its domain, the LAN prefix 192.168., and every line of the file
# -PrivateWords (outside the repository; one word or name per line) for names that are not derived from this machine.
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Commit = 'HEAD',
    [string]$ModelDir = '',      # the checkpoint folder, for golden.bin; empty: the installed Nibbler's (below)
    [string]$PrivateWords = (Join-Path $env:USERPROFILE '.nibbler-private-words.txt'),
    [string]$Python = (Join-Path $env:USERPROFILE 'basalt\.venv\Scripts\python.exe')                  # with regex
)

$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# The installed Nibbler's checkpoint: models\qwen4-nvfp4, or the model folder its settings.json names ("modelDir")
if (-not $ModelDir) {
    $ModelDir = Join-Path $env:LOCALAPPDATA 'Nibbler\models\qwen4-nvfp4'
    if (-not (Test-Path -LiteralPath (Join-Path $ModelDir 'tiktoken.model'))) {
        try {
            $md = [string](Get-Content -Raw -LiteralPath (Join-Path $env:LOCALAPPDATA 'Nibbler\settings.json') -ErrorAction Stop | ConvertFrom-Json).modelDir
            if ($md) { $ModelDir = $md }
        } catch { }
    }
}
$Home_ = $env:USERPROFILE.TrimEnd('\')
$User = $env:USERNAME
# This machine's paths, longest first, and what they become.
$Paths = [ordered]@{}
$Paths[$Repo] = '<repo>'
$Paths[(Split-Path -Parent $Repo)] = '<dev>'
$Paths["$Home_\Documents\LLM"] = '<models>'
$Paths[(Join-Path $env:LOCALAPPDATA 'Nibbler\models')] = '<models>'
$Paths["$Home_\cuda-13.5"] = '%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.5'
$Paths["$Home_\basalt"] = '<basalt>'
$Paths["$Home_\fp4-ref"] = '<ref>'
$Paths[$Home_] = '%USERPROFILE%'

$words = New-Object System.Collections.Generic.List[string]
$words.Add([regex]::Escape($User))
$email = (& git -C $Repo config user.email 2>$null) -as [string]
# A GitHub noreply address is public by design (it names the public account): it is no private word.
if ($email -and $email.Trim() -notlike '*@users.noreply.github.com') {
    $words.Add([regex]::Escape($email.Trim()))
    $domain = ($email.Trim() -split '@')[-1] -replace '\.[^.]+$', ''   # the domain without its top level
    if ($domain.Length -ge 4) { $words.Add([regex]::Escape($domain)) }
}
$words.Add('192\.168\.\d')
# Without the list the check would miss names no machine setting gives away: refuse to run.
if (-not (Test-Path -LiteralPath $PrivateWords)) {
    Write-Host "  no private word list at $PrivateWords (one word per line; -PrivateWords to point elsewhere)" -ForegroundColor Red; exit 1
}
foreach ($w in Get-Content -LiteralPath $PrivateWords) {
    if ($w.Trim()) { $words.Add([regex]::Escape($w.Trim())) }
}
$Private = '(?i:' + ($words -join '|') + ')'
# Public names that hold a private word: the GitHub and Hugging Face accounts of the public repositories.
# Ignored by the scan, in exactly this spelling.
$PublicNames = @('HelgeMagnusKeck', 'HelgeKeck')
# The one private line that belongs in the copy: the copyright line of LICENSE.
$AllowedLicense = @(Get-Content -LiteralPath (Join-Path $Repo 'LICENSE') | Where-Object { $_ -like 'Copyright*' })
$Binary = '\.(bin|safetensors|experts|png|jpg|ico|exe|dll|lib|pdb|zip)$'

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }

if (Test-Path -LiteralPath $Out) {
    if (@(Get-ChildItem -LiteralPath $Out -Force).Count) { Say "$Out is not empty; give an empty or new folder." Red; exit 1 }
} else { New-Item -ItemType Directory -Path $Out | Out-Null }
$Out = (Resolve-Path -LiteralPath $Out).Path

# The tracked files at the commit, through git archive (no build folders, no untracked files).
$tar = Join-Path $env:TEMP ("nibbler-export-{0}.tar" -f [guid]::NewGuid().ToString('N').Substring(0, 8))
& git -C $Repo archive --format=tar -o $tar $Commit
if ($LASTEXITCODE -ne 0) { Say "git archive failed." Red; exit 1 }
& tar.exe -xf $tar -C $Out
$rc = $LASTEXITCODE; Remove-Item -LiteralPath $tar -Force
if ($rc -ne 0) { Say "Unpacking failed." Red; exit 1 }
$sha = (& git -C $Repo rev-parse --short $Commit).Trim()
Say "Exported $Commit ($sha) to $Out"

# What stays private (tools\release\not-public.txt at the commit, .gitignore syntax): research notes, design records,
# the agents' instructions. Removed from the copy, and listed in its .gitignore so that they do not come back.
$listFile = Join-Path $Out 'tools\release\not-public.txt'
$patterns = @()
if (Test-Path -LiteralPath $listFile) {
    $patterns = @(Get-Content -LiteralPath $listFile | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith('#') })
}
# A pattern as a regex on the path from the root with / between folders: **/ any number of folders, * inside one.
$rxs = @(foreach ($p in $patterns) {
    $rx = [regex]::Escape($p.Trim('/')) -replace '\\\*\\\*/', '(?:.*/)?' -replace '\\\*', '[^/]*'
    "^$rx(?:/|$)"
})
$dropped = New-Object System.Collections.Generic.List[string]
foreach ($f in Get-ChildItem -LiteralPath $Out -Recurse -File) {
    $rel = $f.FullName.Substring($Out.Length + 1).Replace('\', '/')
    foreach ($rx in $rxs) { if ($rel -cmatch $rx) { $dropped.Add($rel); Remove-Item -LiteralPath $f.FullName -Force; break } }
}
Get-ChildItem -LiteralPath $Out -Recurse -Directory | Sort-Object { $_.FullName.Length } -Descending |
    Where-Object { -not @(Get-ChildItem -LiteralPath $_.FullName -Force).Count } | Remove-Item -Force
if ($patterns.Count) {
    $gi = Join-Path $Out '.gitignore'
    $block = "`n# Kept on the private server, not published (tools/release/not-public.txt)`n" + ($patterns -join "`n") + "`n"
    [IO.File]::AppendAllText($gi, $block, (New-Object System.Text.UTF8Encoding($false)))
    Say "  $($dropped.Count) files left out (tools\release\not-public.txt)"
    # Links of the published Markdown that now lead nowhere: reported, not fatal (the text still reads).
    $gone = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($d in $dropped) { [void]$gone.Add($d); $p = $d; while ($p.Contains('/')) { $p = $p.Substring(0, $p.LastIndexOf('/')); [void]$gone.Add($p) } }
    foreach ($f in Get-ChildItem -LiteralPath $Out -Recurse -File -Filter '*.md') {
        $rel = $f.FullName.Substring($Out.Length + 1).Replace('\', '/')
        $dir = if ($rel.Contains('/')) { $rel.Substring(0, $rel.LastIndexOf('/')) } else { '' }
        foreach ($m in [regex]::Matches([IO.File]::ReadAllText($f.FullName), '\]\(([^)#\s:]+)')) {
            $parts = New-Object System.Collections.Generic.List[string]
            foreach ($s in (($(if ($dir) { "$dir/" } else { '' }) + $m.Groups[1].Value) -split '/')) {
                if ($s -eq '..') { if ($parts.Count) { $parts.RemoveAt($parts.Count - 1) } } elseif ($s -and $s -ne '.') { $parts.Add($s) }
            }
            $target = $parts -join '/'
            if ($gone.Contains($target)) { Say "  link to a left-out file: ${rel}: $($m.Groups[1].Value)" Yellow }
        }
    }
}

# Replace the paths in the text files, in the forms they appear in (\, / and \\ in C strings and JSON); keep each
# file's line endings and its BOM.
$utf8 = New-Object System.Text.UTF8Encoding($false)
$changed = 0
foreach ($f in Get-ChildItem -LiteralPath $Out -Recurse -File) {
    if ($f.Name -match $Binary) { continue }
    $bytes = [IO.File]::ReadAllBytes($f.FullName)
    if ([Array]::IndexOf($bytes, [byte]0) -ge 0) { continue }   # binary without a known extension
    $bom = $bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF
    $skip = if ($bom) { 3 } else { 0 }
    $text = $utf8.GetString($bytes, $skip, $bytes.Length - $skip)
    $new = $text
    foreach ($p in $Paths.Keys) {
        $to = $Paths[$p]
        foreach ($form in @($p, ($p -replace '\\', '/'), ($p -replace '\\', '\\'))) {
            $toForm = if ($form.Contains('/')) { $to -replace '\\', '/' } elseif ($form.Contains('\\')) { $to -replace '\\', '\\' } else { $to }
            $new = [regex]::Replace($new, [regex]::Escape($form), { param($m) $toForm }, 'IgnoreCase')
        }
    }
    $new = [regex]::Replace($new, '(?i)Users-' + [regex]::Escape($User) + '-', 'Users-<user>-')   # tools' encoded paths
    $new = [regex]::Replace($new, '192\.168\.\d{1,3}\.\d{1,3}', '<lan-address>')
    if ($new -ne $text) {
        $data = $utf8.GetBytes($new)   # (not $out: PowerShell names ignore case, $Out is the folder)
        if ($bom) { $data = [byte[]](@(0xEF, 0xBB, 0xBF) + $data) }
        [IO.File]::WriteAllBytes($f.FullName, [byte[]]$data); $changed++
    }
}
Say "  paths replaced in $changed files"

# tests\text\golden.bin holds texts of this repository (with its paths): rebuild it from the cleaned copy.
$mk = Join-Path $Out 'tests\text\make_golden.py'
if (Test-Path -LiteralPath $mk) {
    if (-not (Test-Path -LiteralPath $Python) -or -not (Test-Path -LiteralPath (Join-Path $ModelDir 'tiktoken.model'))) {
        Say "  cannot rebuild tests\text\golden.bin: give -Python (with the regex module) and -ModelDir (the checkpoint)" Red; exit 1
    }
    $before = $env:NIBBLER_MODEL_DIR; $env:NIBBLER_MODEL_DIR = $ModelDir
    try { & $Python -I $mk | Out-Null; $rc = $LASTEXITCODE } finally { $env:NIBBLER_MODEL_DIR = $before }
    Get-ChildItem -LiteralPath $Out -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force
    if ($rc -ne 0) { Say "  rebuilding tests\text\golden.bin failed (exit $rc)" Red; exit 1 }
    Say '  tests\text\golden.bin rebuilt from the cleaned texts'
}

# Every file, text and binary, must be free of private strings now (the LICENSE copyright line excepted).
$hits = New-Object System.Collections.Generic.List[string]
foreach ($f in Get-ChildItem -LiteralPath $Out -Recurse -File) {
    $rel = $f.FullName.Substring($Out.Length + 1)
    $ascii = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($f.FullName))
    foreach ($p in $PublicNames) { $ascii = $ascii.Replace($p, '<public>') }
    foreach ($m in [regex]::Matches($ascii, '[ -~]{0,30}' + $Private + '[ -~]{0,30}')) {
        if ($rel -eq 'LICENSE' -and @($AllowedLicense | Where-Object { $m.Value.Trim() -eq $_.Trim() }).Count) { continue }
        $hits.Add(("{0}: {1}" -f $rel, $m.Value.Trim())); break
    }
}
if ($hits.Count) {
    Say ("{0} file(s) still hold private strings (first hit of each):" -f $hits.Count) Red
    $hits | Select-Object -First 40 | ForEach-Object { Say "  $_" Red }
    exit 1
}
Say "  no private strings left; the copy is ready for a public repository with fresh history (docs\release.md)" Green
