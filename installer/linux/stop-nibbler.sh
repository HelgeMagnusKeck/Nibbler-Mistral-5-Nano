#!/bin/bash
# stop-nibbler.sh - stops the Nibbler server on a port, which gives its memory back. The server gets SIGTERM, its own
# way to stop (it ends the requests and closes); one started as the systemd user service is stopped through systemd.
# A server that is still working on requests is left running unless --force is given. Once it has ended, the script
# waits until the memory it held is free again (a DGX Spark has been seen to take 30-60 s to give a GPU program's
# memory back), so that a start right after it plans with all of it. The twin of stop-nibbler.ps1.
#   stop-nibbler.sh              the server on the port of settings.json (8085)
#   stop-nibbler.sh --force      also when requests are running
#   stop-nibbler.sh --port 8086
#   stop-nibbler.sh --mem-wait 0 how long to wait for the memory, in seconds (60; 0: not at all)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STOP_SEC=15       # how long a server may take to end after SIGTERM before it is killed
MEM_WAIT_SEC=60   # how long to wait after its end for its memory to be free again (--mem-wait)
MEM_SMALL=$((512 << 20))   # a server that held less than this (bytes): nothing to wait for

if [ -t 1 ]; then
    C_RED=$'\e[31m' C_GREEN=$'\e[32m' C_YELLOW=$'\e[33m' C_OFF=$'\e[0m'
else
    C_RED='' C_GREEN='' C_YELLOW='' C_OFF=''
fi
say() { printf '%s\n' "$*"; }
good() { printf '%s%s%s\n' "$C_GREEN" "$*" "$C_OFF"; }
note() { printf '%s%s%s\n' "$C_YELLOW" "$*" "$C_OFF"; }
bad() { printf '%s%s%s\n' "$C_RED" "$*" "$C_OFF" >&2; }

# The program that listens on a TCP port, as "pid name"; "0 ?" when it is another user's (ss names no process
# then); nothing when the port is free. Without ss (a container without iproute2) it says so and fails: an empty
# answer would report a running server as not running.
listener() {
    local line
    if ! command -v ss > /dev/null 2>&1; then
        bad "stop-nibbler.sh needs ss to find the server on port $1 (sudo apt install iproute2)."
        return 1
    fi
    line=$(ss -ltnpH "sport = :$1" 2> /dev/null | head -n 1) || true
    if [ -z "$line" ]; then return 0; fi
    if [[ $line =~ users:\(\(\"([^\"]*)\",pid=([0-9]+) ]]; then echo "${BASH_REMATCH[2]} ${BASH_REMATCH[1]}"; else echo '0 ?'; fi
}
# The address the program listening on a TCP port is bound to, as ss prints it, without the port, the brackets of an
# IPv6 address and an interface ("127.0.0.1", "0.0.0.0", "::", "*" for every interface, "192.0.2.7")
listen_address() {
    local a
    a=$(ss -ltnH "sport = :$1" 2> /dev/null | awk 'NR == 1 { print $4 }') || true
    a=${a%:*}; a=${a%%\%*}; a=${a#\[}; a=${a%\]}
    printf '%s' "$a"
}
# The listen address as the host of a URL on this machine, as start-nibbler.sh has it: the loopback for the addresses
# that take every interface and for localhost; any other address is the only one the server answers on
local_host() {
    case $1 in
        '' | 0.0.0.0 | :: | '*' | localhost) printf '127.0.0.1' ;;
        *:*) printf '[%s]' "$1" ;;
        *) printf '%s' "$1" ;;
    esac
}
# The server's /slots on a port: asked on the address it listens on (one bound to a LAN address does not answer on
# 127.0.0.1), with settings.json's API key when there is one (the server then wants it for /slots too). The key goes
# to curl on its standard input, not on its command line, which other users can read.
slots_json() {   # port, settings.json
    local url key=''
    url="http://$(local_host "$(listen_address "$1")"):$1/slots"
    if [ -f "$2" ]; then
        key=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("apiKey") or "")' "$2" 2> /dev/null) || key=''
    fi
    if [ -n "$key" ]; then printf 'Authorization: Bearer %s\n' "$key" | curl -fsS -m 3 -H @- "$url"
    else curl -fsS -m 3 "$url"; fi
}
alive() { kill -0 "$1" 2> /dev/null; }
wait_gone() {   # pid, seconds
    local t0=$SECONDS
    while alive "$1" && [ $((SECONDS - t0)) -lt "$2" ]; do sleep 0.2; done
    ! alive "$1"
}

# A line of /proc/meminfo or /proc/<pid>/status in bytes (key "MemAvailable:", "RssAnon:"); 0 when it is not there
mem_bytes() {   # key, file
    local kb
    kb=$(awk -v k="$1" '$1 == k { print $2; exit }' "$2" 2> /dev/null) || kb=''
    case $kb in '' | *[!0-9]*) kb=0 ;; esac
    printf '%s' $((kb * 1024))
}
gb() { awk -v b="$1" 'BEGIN { printf "%.1f", (b < 0 ? 0 : b) / 1073741824 }'; }
# What the server's end gives back to MemAvailable, in bytes, counted as nibbler --plan counts a running server
# (src/gpu/device_linux.cpp server_on_port): its device block and pinned memory by its own count (GET /health
# "memory", which needs no API key; servers up to 0.4.6 have none), the device block only where it comes out of this
# RAM (the DGX Spark; under WSL, which has /dev/dxg, it is the Windows host's GPU memory), and the rest of its
# anonymous pages (RssAnon, less the device and pinned bytes when it holds them)
held_ram() {   # port, pid
    local mem device=0 pinned=0 anon
    mem=$(curl -fsS -m 3 "http://$(local_host "$(listen_address "$1")"):$1/health" 2> /dev/null | python3 -I -c '
import json, sys
try: m = json.load(sys.stdin)["memory"]
except Exception: m = None
if isinstance(m, dict) and all(isinstance(m.get(k), int) and m.get(k) >= 0 for k in ("device", "pinned")):
    print(m["device"], m["pinned"])
' 2> /dev/null) || mem=''
    if [ -n "$mem" ]; then device=${mem% *} pinned=${mem#* }; fi
    anon=$(mem_bytes RssAnon: "/proc/$2/status")
    if [ "$anon" -ge "$pinned" ]; then anon=$((anon - pinned)); fi
    if [ "$anon" -ge "$device" ]; then anon=$((anon - device)); fi
    if [ -e /dev/dxg ]; then device=0; fi
    printf '%s' $((device + pinned + anon))
}
# After the end: waits until MemAvailable has grown by about what the server held (9 parts in 10, since other programs
# move it too), MEM_WAIT_SEC at most, and says how it went
wait_memory() {   # bytes held, MemAvailable before the stop (bytes)
    local held=$1 before=$2 t0=$SECONDS waited=0 now back total
    total=$(mem_bytes MemTotal: /proc/meminfo)
    while :; do
        now=$(mem_bytes MemAvailable: /proc/meminfo)
        back=$((now - before))
        if [ "$MEM_WAIT_SEC" = 0 ] || [ "$held" -lt "$MEM_SMALL" ] || [ $((back * 10)) -ge $((held * 9)) ]; then
            good 'Nibbler stopped; its memory is free.'
            if [ "$waited" = 1 ]; then
                say "Memory available now: $(gb "$now") of $(gb "$total") GB ($(gb "$back") GB came back, $((SECONDS - t0)) s after the end)"
            else
                say "Memory available now: $(gb "$now") of $(gb "$total") GB"
            fi
            return 0
        fi
        if [ $((SECONDS - t0)) -ge "$MEM_WAIT_SEC" ]; then
            note "Nibbler stopped, but only $(gb "$back") of the about $(gb "$held") GB it held came back within $MEM_WAIT_SEC s; the rest may still follow. A start now may get less memory: start-nibbler.sh --plan shows what it would take and get."
            say "Memory available now: $(gb "$now") of $(gb "$total") GB"
            return 0
        fi
        if [ "$waited" = 0 ]; then
            say "Nibbler has ended; waiting up to $MEM_WAIT_SEC s for the memory it held (about $(gb "$held") GB) to be free again ..."
            waited=1
        fi
        sleep 0.5
    done
}

main() {
    local PORT='' FORCE=0
    while [ $# -gt 0 ]; do
        case $1 in
            --force) FORCE=1; shift ;;
            --port)
                if [ $# -lt 2 ]; then bad '--port needs a value'; exit 2; fi
                PORT=$2; shift 2 ;;
            --mem-wait)
                if [ $# -lt 2 ]; then bad '--mem-wait needs a value'; exit 2; fi
                case $2 in '' | *[!0-9]*) bad "--mem-wait: $2 is not a number of seconds"; exit 2 ;; esac
                MEM_WAIT_SEC=$((10#$2)); shift 2 ;;
            -h | --help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
            *) bad "stop-nibbler.sh: unknown option $1"; exit 2 ;;
        esac
    done
    if [ -z "$PORT" ] && [ -f "$HERE/settings.json" ]; then
        PORT=$(python3 -I -c 'import json, sys; print(int(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("port") or 0) or "")' "$HERE/settings.json" 2> /dev/null) || PORT=''
    fi
    PORT=${PORT:-8085}
    case $PORT in *[!0-9]*) bad "--port: $PORT is not a port number"; exit 2 ;; esac

    local owner pid name
    owner=$(listener "$PORT") || exit 1
    pid=${owner%% *} name=${owner#* }
    if [ -z "$owner" ]; then note "Nibbler is not running on port $PORT."; exit 0; fi
    if [ "$name" != nibbler ]; then
        if [ "$pid" = 0 ]; then note "Port $PORT belongs to another user's program, not to your Nibbler."
        else note "Port $PORT belongs to $name (PID $pid), not to Nibbler."; fi
        exit 0
    fi

    # Requests in progress?
    if [ "$FORCE" = 0 ]; then
        local busy
        busy=$(slots_json "$PORT" "$HERE/settings.json" 2> /dev/null | python3 -I -c '
import json, sys
try: slots = json.load(sys.stdin)
except Exception: slots = []
for s in slots if isinstance(slots, list) else []:
    if isinstance(s, dict) and s.get("is_processing"):
        print("  slot %s: %s, %s tokens written" % (s.get("id"), s.get("state"), s.get("generated")))
' 2> /dev/null) || busy=''
        if [ -n "$busy" ]; then
            note "Nibbler is working on $(printf '%s\n' "$busy" | wc -l) request(s); it keeps running. Use --force to stop it anyway."
            say "$busy"
            exit 1
        fi
    fi

    # What it holds, and the memory available while it does: its end should give back the one to the other
    local held before
    held=$(held_ram "$PORT" "$pid")
    before=$(mem_bytes MemAvailable: /proc/meminfo)

    # The service's own server is stopped by systemd (it sends SIGTERM and waits), so the service does not count as
    # failed and is not started again; any other server gets the signal directly.
    local main_pid=''
    if command -v systemctl > /dev/null 2>&1; then
        main_pid=$(systemctl --user show nibbler.service -p MainPID --value 2> /dev/null) || main_pid=''
    fi
    if [ -n "$main_pid" ] && [ "$main_pid" = "$pid" ]; then
        say "Stopping nibbler.service (Nibbler on port $PORT, PID $pid) ..."
        systemctl --user stop nibbler.service || true
    else
        say "Stopping Nibbler on port $PORT (PID $pid) ..."
        kill -TERM "$pid" 2> /dev/null || true
    fi
    if ! wait_gone "$pid" "$STOP_SEC"; then
        note "Nibbler did not end within $STOP_SEC s of SIGTERM; killing it."
        kill -KILL "$pid" 2> /dev/null || true
        if ! wait_gone "$pid" 5; then bad 'Nibbler is still running.'; exit 1; fi
    fi
    wait_memory "$held" "$before"
}

main "$@"
