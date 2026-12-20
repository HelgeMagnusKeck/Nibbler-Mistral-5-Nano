#!/bin/bash
# Runs ONE GPU program at a time on a Linux machine and stops it when it takes too long: the Linux twin of gpu.ps1.
# Every program that opens a CUDA context goes through this script: two at once would spoil each other's
# timings and can run the GPU out of memory.
#
# usage: tools/gpu.sh [-t seconds] <program> [arguments ...]      (default 75 s)
# exit code: the program's own; 124 when it was stopped after the timeout.
# Every run is noted in ~/.cache/nibbler/gpu-jobs.log.
#
# Under WSL on the laptop the Windows programs share the GPU, so the Windows lock is taken too:
#   pwsh -File tools\gpu.ps1 C:\Windows\System32\wsl.exe -d Ubuntu-24.04 -- bash <this file> <program> [arguments ...]
set -u
limit=75
if [ "${1:-}" = "-t" ]; then
    limit=$2
    shift 2
fi
if [ $# -lt 1 ]; then
    echo "usage: gpu.sh [-t seconds] <program> [arguments ...]" >&2
    exit 2
fi
dir=${XDG_CACHE_HOME:-$HOME/.cache}/nibbler
mkdir -p "$dir"
exec 9>"$dir/gpu.lock"
waited=$SECONDS
flock 9
waited=$((SECONDS - waited))
started=$(date '+%Y-%m-%d %H:%M:%S')
t0=$(date +%s.%N)
# The lock file must not be inherited: a program left running would hold the lock after this script ended.
timeout --signal=KILL "$limit" "$@" 9>&-
code=$?
if [ $code -eq 137 ]; then
    code=124
    echo "gpu.sh: stopped after $limit s" >&2
fi
ran=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
printf '%s  waited %3d s  ran %5s s  exit %3d  %s\n' "$started" "$waited" "$ran" "$code" "$*" >>"$dir/gpu-jobs.log"
exit $code
