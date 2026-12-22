# build-release.ps1 - builds nibbler.exe for other laptops into build\relbuild: NIBBLER_RELEASE on (no development
# folders compiled in, src/model/paths.h; no CUDA -lineinfo, whose line tables carry the source files' full paths),
# only the server and what it links. Then tools\release\package.ps1 makes the zip from it.
# Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   build-release.ps1
param([string]$Name = 'relbuild')

$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# The components nibbler.exe needs (the test programs and labs are not built). src/media (pictures and video in,
# stb_image) is linked by the server; src/vision (the vision tower) only when it is in the build, so
# leaving it out would make a server without images, silently.
$Components = 'src/gpu+src/json+src/net+src/text+src/chat+src/media+src/model+src/load+src/kern/prod+src/kern/moe+' +
              'src/kern/gdn+src/kern/qsa+src/kern/hc+src/kern/head+src/kern/draft+src/kern/ple+src/vision+src/engine+src/kern/gdp+src/kern/dsa+src/nano+src/server'
$before = $env:NIBBLER_CMAKE_ARGS
$env:NIBBLER_CMAKE_ARGS = '-DNIBBLER_RELEASE=ON'
try {
    # A build folder made without the option would keep its old cache: start it fresh.
    $bd = Join-Path $Repo "build\$Name"
    if (Test-Path -LiteralPath (Join-Path $bd 'CMakeCache.txt')) { Remove-Item -LiteralPath $bd -Recurse -Force }
    & cmd.exe /c "`"$Repo\build.cmd`" $Name $Components nibbler"
    if ($LASTEXITCODE -ne 0) { Write-Host "The release build failed (exit $LASTEXITCODE)." -ForegroundColor Red; exit 1 }
    # The Mistral 5 Nano engine made it in (src/nano, linked only when it is in the build): its messages say so.
    $exeBytes = [IO.File]::ReadAllBytes((Join-Path $bd 'bin\nibbler.exe'))
    $exeText = [Text.Encoding]::ASCII.GetString($exeBytes)
    if ($exeText.IndexOf('nano engine', [StringComparison]::Ordinal) -lt 0) {
        Write-Host 'The release build has no Mistral 5 Nano engine (src/nano): is it in the build?' -ForegroundColor Red
        exit 1
    }
    # And the image encoder (src/vision, linked only when it is in the build): without it the server reads text only.
    if ($exeText.IndexOf('Pixtral on the GPU', [StringComparison]::Ordinal) -lt 0) {
        Write-Host 'The release build has no image encoder (src/vision): is it in the build?' -ForegroundColor Red
        exit 1
    }
} finally { $env:NIBBLER_CMAKE_ARGS = $before }
Write-Host "Release build: $bd\bin\nibbler.exe" -ForegroundColor Green
