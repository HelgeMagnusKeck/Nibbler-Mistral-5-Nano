#!/bin/bash
# stop-nano.sh - stops the nibbler start-nano.sh recorded for a port (SIGTERM: the server's clean stop), and only that
# process: the PID file's process must still be a nibbler.
#   stop-nano.sh [PORT]      (default 8085)
set -euo pipefail
port=${1:-8085}
pidfile=${TMPDIR:-/tmp}/nibbler-nano-$port.pid
if [ ! -f "$pidfile" ]; then echo "stop-nano.sh: no server recorded for port $port" >&2; exit 1; fi
pid=$(cat "$pidfile")
if [ "$(cat "/proc/$pid/comm" 2>/dev/null || true)" != nibbler ]; then
    echo "stop-nano.sh: PID $pid is no longer a nibbler; record removed" >&2
    rm -f "$pidfile"
    exit 1
fi
kill -TERM "$pid"
# up to 30 s: with --kv-disk-dir the stop writes the cached conversations
for ((i = 0; i < 300; ++i)); do
    kill -0 "$pid" 2>/dev/null || { rm -f "$pidfile"; echo "stop-nano.sh: stopped (PID $pid)"; exit 0; }
    sleep 0.1
done
echo "stop-nano.sh: PID $pid still runs after 30 s (a second stop-nano.sh ends a hanging stop)" >&2
exit 1
