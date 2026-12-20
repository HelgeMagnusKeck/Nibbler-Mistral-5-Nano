#!/bin/bash
# start-nano.sh - the Linux twin of start-nano.ps1, kept small: starts this fork's nibbler (build.sh's output) with
# Mistral 5 Nano in the background, its output in a log, waits until /health answers and records the PID for
# stop-nano.sh. The engine's options are nibbler's own, passed through as they are (nibbler --help lists them).
#   start-nano.sh [-b BUILD] [-p PORT] [-m CHECKPOINT] [-w SECONDS] [nibbler options ...]
#   start-nano.sh -b nanomerge --slots 8 --trunk8 --head8 --mtp 1 --mtp-hot 32768
#   start-nano.sh -b nanomerge --fake            tests only: the fake engine (no GPU; reads only tekken.json)
# BUILD: a folder under build.sh's build root (default: the newest one with bin/nibbler); PORT 8085; CHECKPOINT
# /mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview (or NIBBLER_MODEL_DIR); the wait 600 s (the checkpoint loads in minutes).
# The log and the PID file: $TMPDIR/nibbler-nano-PORT.log and .pid.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
build='' port=8085 wait=600
models=${NIBBLER_MODEL_DIR:-/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview}
# this script's own options first; everything from the first other word on goes to nibbler (getopts would take
# nibbler's --options for its own)
while [ $# -ge 2 ]; do
    case $1 in
        -b) build=$2 ;;
        -p) port=$2 ;;
        -m) models=$2 ;;
        -w) wait=$2 ;;
        *) break ;;
    esac
    shift 2
done

# build.sh's build root: build/ in the source folder, or ~/nibbler-build/<folder> for a source on a Windows drive
if [ -n "${NIBBLER_BUILD_ROOT:-}" ]; then broot=$NIBBLER_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then broot=$HOME/nibbler-build/$(basename "$root")
else broot=$root/build; fi
if [ -n "$build" ]; then
    exe=$broot/$build/bin/nibbler
else
    exe=$(ls -t "$broot"/*/bin/nibbler 2>/dev/null | head -n 1 || true)
fi
if [ -z "$exe" ] || [ ! -x "$exe" ]; then echo "start-nano.sh: no nibbler in $broot/${build:-*}/bin" >&2; exit 1; fi
if ! grep -q 'the Nibbler server for Mistral 5 Nano' "$exe"; then echo "start-nano.sh: $exe is not the Mistral 5 Nano server" >&2; exit 1; fi

tmp=${TMPDIR:-/tmp}
log=$tmp/nibbler-nano-$port.log pidfile=$tmp/nibbler-nano-$port.pid
if curl -s -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "start-nano.sh: port $port already answers; nothing started" >&2
    exit 1
fi
nohup "$exe" --port "$port" --models "$models" "$@" >"$log" 2>&1 &
pid=$!
echo "$pid" >"$pidfile"
echo "start-nano.sh: $exe (PID $pid), log $log"
for ((i = 0; i < wait; ++i)); do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "start-nano.sh: nibbler ended:" >&2
        tail -n 20 "$log" >&2
        rm -f "$pidfile"
        exit 1
    fi
    if curl -s -m 2 "http://127.0.0.1:$port/health" | grep -q '"status": "ok"'; then
        echo "start-nano.sh: ready on http://127.0.0.1:$port/"
        exit 0
    fi
    sleep 1
done
echo "start-nano.sh: no answer from /health after $wait s (still loading? see $log)" >&2
exit 1
