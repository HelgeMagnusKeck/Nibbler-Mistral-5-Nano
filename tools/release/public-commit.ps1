# public-commit.ps1 - prepares the next commit of the public GitHub repository in a temporary folder and pushes
# nothing. export.ps1 writes the cleaned tree of a commit (it fails if a private string is left), a fresh clone of
# the public repository takes the tree over (robocopy /MIR, its .git kept), and the commit gets the author of the
# public repository's first commit: the owner's name with the GitHub noreply address, never this machine's git identity.
# It refuses when the public branch has a commit the source lacks (an outside pull request not yet brought over),
# since the new tree would undo it. There is no permanent copy of the public tree on the build machine. The owner
# pushes when publishing (docs\release.md).
# Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   public-commit.ps1 -Message "Nibbler 0.1.3"
#   public-commit.ps1 -Message "README: ..." -Commit master -ModelDir <models>\qwen4-nvfp4
#   public-commit.ps1 -Message "Fix B" -Commit <sha> -Clone <the public folder of an earlier run>   (stacks a commit)
# Commits go to the branch `development` (the owner merges it into main by pull request); -Branch main only on the
# owner's word.
param(
    [Parameter(Mandatory = $true)][string]$Message,
    [string]$Commit = 'master',
    [string]$Remote = 'https://github.com/HelgeMagnusKeck/Nibbler-Mistral-5-Nano.git',
    [string]$Work = '',          # a new folder for the export and the clone; empty: one under %TEMP%
    [string]$ModelDir = '',      # the checkpoint folder (its tokenizer rebuilds tests\text\golden.bin); empty: export.ps1's
    [string]$Python = '',        # Python with the regex module; empty: export.ps1's
    [string]$Branch = 'development',   # the public branch the commit goes to; made from main if it does not exist
    [string]$Clone = ''          # an existing clone (the public folder of an earlier run, on -Branch): the commit is
                                 # added on top, so several commits go out with one push
)

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }

# The executable bits of the source commit, set in the clone's index. Windows git (core.filemode false) adds new files
# as 100644 and keeps the modes the clone had, and the export's tar was unpacked on Windows: without this, build.sh and
# the Linux scripts lose their bit on GitHub. Paths the export left out are skipped. Returns the paths it changed.
function Set-SourceModes([string]$Repo, [string]$Commit, [string]$Clone) {
    $want = New-Object 'System.Collections.Generic.Dictionary[string,string]'   # paths compared with their case
    foreach ($e in ((& git -C $Repo ls-tree -r -z $Commit | Out-String) -split "`0")) {
        if ($e -match '^(\d{6}) blob \S+\t(.+)$') { $want[$Matches[2]] = $Matches[1] }
    }
    $plus = New-Object System.Collections.Generic.List[string]
    $minus = New-Object System.Collections.Generic.List[string]
    foreach ($e in ((& git -C $Clone ls-files -s -z | Out-String) -split "`0")) {
        if ($e -notmatch '^(\d{6}) \S+ \d\t(.+)$') { continue }
        $mode = $Matches[1]; $path = $Matches[2]; $w = ''
        if (-not $want.TryGetValue($path, [ref]$w)) { continue }
        if ($w -eq '100755' -and $mode -eq '100644') { $plus.Add($path) }
        elseif ($w -eq '100644' -and $mode -eq '100755') { $minus.Add($path) }
    }
    if ($plus.Count) { & git -C $Clone update-index --chmod=+x -- @($plus); if ($LASTEXITCODE -ne 0) { return $null } }
    if ($minus.Count) { & git -C $Clone update-index --chmod=-x -- @($minus); if ($LASTEXITCODE -ne 0) { return $null } }
    # (the comma keeps an empty list a list: $null is the failure)
    return , [string[]](@($plus | ForEach-Object { "+x $_" }) + @($minus | ForEach-Object { "-x $_" }))
}

if (-not $Work) { $Work = Join-Path $env:TEMP ('nibbler-public-' + [guid]::NewGuid().ToString('N').Substring(0, 8)) }
if (Test-Path -LiteralPath $Work) { Say "$Work exists; give a new folder." Red; exit 1 }
New-Item -ItemType Directory -Path $Work | Out-Null
$tree = Join-Path $Work 'export'
$pub = if ($Clone) { $Clone } else { Join-Path $Work 'public' }

# 1. The cleaned tree, in a process of its own (its exit code is the export's verdict)
$shell = (Get-Process -Id $PID).Path
$exportArgs = @('-NoProfile', '-File', (Join-Path $PSScriptRoot 'export.ps1'), '-Out', $tree, '-Commit', $Commit)
if ($ModelDir) { $exportArgs += @('-ModelDir', $ModelDir) }
if ($Python) { $exportArgs += @('-Python', $Python) }
& $shell @exportArgs
if ($LASTEXITCODE -ne 0) { Say "export.ps1 failed (exit $LASTEXITCODE); nothing else done. Folder: $Work" Red; exit 1 }

# 2. The public repository as it is now, on -Branch (made from the default branch when GitHub has none yet)
if ($Clone) {
    $on = (& git -C $pub rev-parse --abbrev-ref HEAD | Out-String).Trim()
    if ($on -ne $Branch) { Say "$pub is on '$on', not '$Branch'. Folder: $Work" Red; exit 1 }
} else {
    & git clone -q $Remote $pub
    if ($LASTEXITCODE -ne 0) { Say "git clone $Remote failed. Folder: $Work" Red; exit 1 }
    & git -C $pub ls-remote --exit-code --heads origin $Branch | Out-Null
    if ($LASTEXITCODE -eq 0) { & git -C $pub checkout -q -B $Branch "origin/$Branch" }
    else { & git -C $pub checkout -q -b $Branch }
    if ($LASTEXITCODE -ne 0) { Say "git checkout $Branch failed. Folder: $Work" Red; exit 1 }
}

# 3. The publishing identity, and no outside commit lost. The identity is the author of the repository's first commit,
# the owner's name with the GitHub noreply address (a contributor's commit merged with a merge commit keeps the
# contributor's own noreply address as author and committer, so "the newest such commit" would pick the contributor).
# Every commit committed under another address (an outside pull request, an edit on GitHub's website) must already be
# in the source commit's history, brought over with `git cherry-pick -x` (its "cherry picked from commit <sha>" line):
# the tree below replaces the whole public tree and would undo it otherwise.
$root = ((& git -C $pub log --max-parents=0 --format='%an%x09%ae' | Out-String) -split "`n")[0].TrimEnd("`r").Split("`t")
$name = $root[0]; $mail = if ($root.Count -eq 2) { $root[1] } else { '' }
if ($mail -notlike '*@users.noreply.github.com') { Say "The public repository's first commit has no GitHub noreply author address; not committing. Folder: $Work" Red; exit 1 }
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$missing = @()
foreach ($l in (& git -C $pub log --no-merges --format='%H%x09%ce%x09%an%x09%s' | Out-String) -split "`n") {
    $f = $l.TrimEnd("`r").Split("`t")
    if ($f.Count -lt 4 -or $f[1] -eq $mail) { continue }
    $hit = (& git -C $repo log $Commit -1 --format=%H -F --grep "cherry picked from commit $($f[0])" | Out-String).Trim()
    if (-not $hit) { $missing += "  $($f[0].Substring(0, 12))  $($f[2]): $($f[3])" }
}
if ($missing.Count) {
    Say "The public branch has commits the source does not ($Commit); this commit would undo them:" Red
    $missing | ForEach-Object { Say $_ Red }
    Say "Bring each over first: git fetch $Remote $Branch; git cherry-pick -x <sha> (docs\release.md, Outside contributions). Folder: $Work" Red
    exit 1
}

# 4. The clone's files become the export's (added, changed and deleted files; .git stays)
& robocopy $tree $pub /MIR /XD .git /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Say "robocopy failed (exit $LASTEXITCODE). Folder: $Work" Red; exit 1 }

# 5. The commit, with the source commit's file modes and the publishing identity of step 3
& git -C $pub add -A
$modes = Set-SourceModes $repo $Commit $pub
if ($null -eq $modes) { Say "Setting the file modes failed. Folder: $Work" Red; exit 1 }
foreach ($m in $modes) { Say "  mode $m" }
if (-not (& git -C $pub status --porcelain)) { Say 'The public repository already has this tree: nothing to commit.' Yellow; exit 0 }

& git -C $pub -c "user.name=$name" -c "user.email=$mail" commit -q -m $Message
if ($LASTEXITCODE -ne 0) { Say "git commit failed. Folder: $Work" Red; exit 1 }

& git -C $pub --no-pager show --stat --format='%h %an <%ae>%n%n%B' HEAD
Say ''
Say "Ready, NOT pushed: $pub" Green
Say "To publish: git -C `"$pub`" push origin $Branch  (main only by the owner's pull request)"
Say "Then delete $Work."
