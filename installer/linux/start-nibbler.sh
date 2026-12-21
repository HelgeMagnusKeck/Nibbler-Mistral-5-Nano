#!/bin/bash
# start-nibbler.sh - starts the installed Nibbler server (bin/nibbler next to this script) with the settings of
# settings.json: in this terminal until Ctrl+C, or with --service in the background as the systemd user service.
# The Linux twin of start-nibbler.ps1: the same settings.json keys become the same options of the server.
#   start-nibbler.sh                 in the foreground: the script replaces itself with the server, whose output
#                                    goes to this terminal (or wherever the script's was sent); Ctrl+C stops it
#   start-nibbler.sh --service       start nibbler.service (systemctl --user) and wait until the server answers
#   start-nibbler.sh --port 8086     another port than settings.json's (one server per port)
#   start-nibbler.sh --plan          what a start would take, as "nibbler --plan" prints it (one line of JSON: the GPU
#                                    and pinned memory, and why it would not fit); starts nothing
#   start-nibbler.sh --print-only    print the server's command line and start nothing (for tests)
#   start-nibbler.sh --fake          tests only: the fake engine (no GPU, no weights; it still reads the tokenizer)
#   start-nibbler.sh -- <options>    more options for nibbler itself, after those from the settings ("bin/nibbler
#                                    --help" lists them); not with --service, which starts with settings.json alone
# settings.json keys, the same as on Windows: port, ctx, slots, listen, apiKey, kvGib, w4File, modelDir (the folder
# that holds the checkpoint's files when they are not in models/qwen4-nvfp4: --model-dir), promptK8 ("on"/"off":
# NIBBLER_PROMPT_K8), alias, images (false: --no-vision), imageMaxPixels, imageCacheMib, imageFetch (false:
# --no-image-fetch), thinkingLoop, answerRoom, lateSystemAsUser, allowedHosts and trustedOrigins (lists), buildInfo,
# promptChunk, kv8, promptR16, promptHc2, promptGdnc, promptK4x2, promptA16 and qsaKey16 (false: --no-prompt-r16 ..
# --no-qsa-key16; the server's default is on for all six since 2026-12-20), promptK8Min, copyWide and snapStride (0:
# off; absent: the server's 128 rows and 8,192 tokens), promptSliceMs, hostCacheGib, tablesGpu (experimental, for 64 GB
# machines), ngramSsd (true: --ngram-ssd, the n-gram table on the SSD) and ngramCacheMib (MiB, with ngramSsd), snapshots (entries; absent: auto), w4 (false: --no-w4, the dense W4 side file is not read; absent or true:
# it is used). A key that is absent leaves the server's default.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXE=$HERE/bin/nibbler
WAIT_SEC=90   # --service: how long to wait for /health (on Windows the model loads in 10-15 s)

if [ -t 1 ]; then
    C_RED=$'\e[31m' C_GREEN=$'\e[32m' C_YELLOW=$'\e[33m' C_OFF=$'\e[0m'
else
    C_RED='' C_GREEN='' C_YELLOW='' C_OFF=''
fi
say() { printf '%s\n' "$*"; }
good() { printf '%s%s%s\n' "$C_GREEN" "$*" "$C_OFF"; }
note() { printf '%s%s%s\n' "$C_YELLOW" "$*" "$C_OFF" >&2; }
die() { printf '%s%s%s\n' "$C_RED" "$*" "$C_OFF" >&2; exit 1; }

# settings.json as the server's command line, in the order start-nibbler.ps1 builds it. Prints records ended by a
# zero byte: "ok" or "error", a message (notes, or the error), the port, context, slots, listen address, promptK8,
# then one record per argument.
PY=$(cat <<'PYEOF'
import json, os, sys

here, fake, port_opt = sys.argv[1], sys.argv[2] == '1', sys.argv[3]
def out(*records): sys.stdout.write(''.join(str(r) + '\0' for r in records))
def number(v, kind):   # a JSON number, or a string that holds one; None otherwise (true and false are no numbers)
    if isinstance(v, bool) or v is None: return None
    try: return kind(float(v)) if kind is int else kind(v)
    except (TypeError, ValueError): return None
def text(v):   # 4.0 as 4, as the Windows script writes it
    return str(int(v)) if float(v) == int(v) else repr(float(v))

s = {}
path = os.path.join(here, 'settings.json')
if os.path.exists(path):
    try:
        with open(path, encoding='utf-8-sig') as f: s = json.load(f)
        if not isinstance(s, dict): raise ValueError('it is not an object')
    except Exception as e:
        out('error', 'settings.json is not valid JSON: %s' % e); sys.exit(0)
notes = []
models = os.path.join(here, 'models')
port = int(port_opt) if port_opt else (number(s.get('port'), int) or 8085)
ctx = number(s.get('ctx'), int) or 196608
slots = number(s.get('slots'), int) or 8
listen = str(s.get('listen') or '127.0.0.1')
model_dir = str(s.get('modelDir') or '')
w4 = str(s.get('w4File') or '')
k8 = s.get('promptK8') if s.get('promptK8') in ('on', 'off') else ''
# The model folder holds the checkpoint; without it there is nothing to load, and the copy in models/ was removed
# when the folder was chosen: say so instead of starting a server that fails
if model_dir and not os.path.isdir(model_dir):
    out('error', 'The model folder %s was not found.\nConnect its drive, or choose the model\'s folder again: the '
        'installer with --model-dir <folder> (--no-model-dir puts the model back into %s).' % (model_dir, models))
    sys.exit(0)

a = ['--port', port, '--ctx', ctx, '--slots', slots, '--host', listen]
if s.get('apiKey'): a += ['--api-key', s['apiKey']]
kv = number(s.get('kvGib'), float)
if kv and kv > 0: a += ['--kv-gib', text(kv)]
chunk = number(s.get('promptChunk'), int)
if chunk and chunk > 0: a += ['--prompt-chunk', chunk]
# on by default since 2026-12-20 (as promptK4x2 since 0.4.2): true says so, false turns it off
def switch(key, flag):
    global a
    if s.get(key) is True: a += [flag]
    elif s.get(key) is False: a += [flag.replace('--', '--no-', 1)]
switch('kv8', '--kv8')
switch('promptR16', '--prompt-r16')
switch('promptHc2', '--prompt-hc2')
switch('promptGdnc', '--prompt-gdnc')
if s.get('promptK4x2') is False: a += ['--no-prompt-k4x2']
switch('promptA16', '--prompt-a16')
wide = number(s.get('copyWide'), int)
if wide is not None and wide >= 0: a += ['--copy-wide', wide]
stride = number(s.get('snapStride'), int)
if stride is not None and stride >= 0: a += ['--snap-stride', stride]
slice_ms = number(s.get('promptSliceMs'), float)
if slice_ms and slice_ms > 0: a += ['--prompt-slice-ms', text(slice_ms)]
switch('qsaKey16', '--qsa-key16')
if s.get('tablesGpu') is True: a += ['--tables-gpu']
if s.get('ngramSsd') is True:
    a += ['--ngram-ssd']
    cache_mib = number(s.get('ngramCacheMib'), int)
    if cache_mib and cache_mib > 0: a += ['--ngram-cache-mib', cache_mib]
snaps = number(s.get('snapshots'), int)
if snaps is not None and snaps >= 0: a += ['--snapshots', snaps]
k8min = number(s.get('promptK8Min'), int)
if k8min is not None and k8min >= 0: a += ['--prompt-k8-min', k8min]
host_cache = number(s.get('hostCacheGib'), float)
if host_cache and host_cache > 0: a += ['--host-cache-gib', text(host_cache)]
# the fake engine takes only the tokenizer's folder (the checkpoint's: the model folder when there is one); the real
# one the models root (qwen4-nvfp4, dflash2, w4)
if fake:
    a = ['--fake'] + a + ['--model-dir', model_dir or os.path.join(models, 'qwen4-nvfp4')]
else:
    a += ['--models', models]
    if model_dir: a += ['--model-dir', model_dir]
    # without the side file on purpose (install.sh --no-w4, the app's setup): no --w4-file, no note about it
    if s.get('w4') is False: a += ['--no-w4']
    # a missing side file is not fatal: the server then reads the models root's own W4 file
    elif w4:
        if os.path.isfile(w4): a += ['--w4-file', w4]
        else: notes.append('Note: the W4 file %s does not exist; the server uses the one in its models folder.' % w4)
# the rest of nibbler's options; a key that is absent leaves the server's default (0 is a value: thinkingLoop 0 and
# answerRoom 0 turn those off)
if s.get('alias'): a += ['--alias', s['alias']]
if s.get('images') is False: a += ['--no-vision']
for key, flag in (('imageMaxPixels', '--image-max-pixels'), ('imageCacheMib', '--image-cache-mib')):
    v = number(s.get(key), int)
    if v is not None: a += [flag, v]
if s.get('imageFetch') is False: a += ['--no-image-fetch']
for key, flag in (('thinkingLoop', '--thinking-loop'), ('answerRoom', '--answer-room')):
    v = number(s.get(key), int)
    if v is not None: a += [flag, v]
if s.get('lateSystemAsUser') is True: a += ['--late-system-as-user']
for key, flag in (('allowedHosts', '--allowed-host'), ('trustedOrigins', '--trusted-origin')):
    v = s.get(key)
    for item in (v if isinstance(v, list) else [v]):
        if item: a += [flag, item]
if s.get('buildInfo'): a += ['--build-info', s['buildInfo']]
out('ok', '\n'.join(notes), port, ctx, slots, listen, k8, *a)
PYEOF
)

# The program that listens on a TCP port, as "pid name"; "0 ?" when it is another user's (ss names no process
# then); nothing when the port is free. Without ss (a container without iproute2) it says so and fails: an empty
# answer would pass a running server for a free port.
listener() {
    local line
    command -v ss > /dev/null 2>&1 || die "start-nibbler.sh needs ss to see whether Nibbler already runs on port $1 (sudo apt install iproute2)."
    line=$(ss -ltnpH "sport = :$1" 2> /dev/null | head -n 1) || true
    if [ -z "$line" ]; then return 0; fi
    if [[ $line =~ users:\(\(\"([^\"]*)\",pid=([0-9]+) ]]; then echo "${BASH_REMATCH[2]} ${BASH_REMATCH[1]}"; else echo '0 ?'; fi
}
# A path as one word of a systemd unit's ExecStart, as install.sh writes it
unit_word() {
    local s=$1
    s=${s//\\/\\\\}; s=${s//\"/\\\"}; s=${s//%/%%}; s=${s//\$/\$\$}
    printf '"%s"' "$s"
}
# The listen address as the host of a URL on this machine: the loopback for the addresses that take every interface
# (0.0.0.0, "::") and for localhost; any other address is the only one the server answers on, so it is used itself
local_host() {
    case $1 in
        '' | 0.0.0.0 | :: | '*' | localhost) printf '127.0.0.1' ;;
        *:*) printf '[%s]' "$1" ;;
        *) printf '%s' "$1" ;;
    esac
}
# This machine's address for other machines (the first IPv4 address of "hostname -I", else its first address): an IP,
# not the host name, because without an API key the server answers host names only through allowedHosts
lan_url_host() {
    local all a
    all=$(hostname -I 2> /dev/null) || all=''
    for a in $all; do
        case $a in *:*) ;; *) printf '%s' "$a"; return 0 ;; esac
    done
    a=${all%% *}
    if [ -n "$a" ]; then printf '[%s]' "$a"; fi
}
# The lines that say where the dashboard is: on this machine, from other machines when the server listens on every
# interface, and a reminder of the API key when the server can be reached from the network without one
where_lines() {   # listen address, port, 1 when an API key is set
    local lan
    say "Dashboard: http://$(local_host "$1"):$2/"
    case $1 in
        0.0.0.0 | ::)
            lan=$(lan_url_host)
            if [ -n "$lan" ]; then say "From other machines: http://$lan:$2/"; fi ;;
    esac
    case $1 in
        '' | localhost | ::1 | 127.*) ;;
        *) if [ "$3" != 1 ]; then note 'No API key is set: anyone on your network can use this server. Set "apiKey" in settings.json.'; fi ;;
    esac
}

# One argument as a shell would need it typed
shell_word() {
    case $1 in
        '' | *[!A-Za-z0-9_./:=,@%+-]*) printf "'%s'" "${1//\'/\'\\\'\'}" ;;
        *) printf '%s' "$1" ;;
    esac
}

main() {
    local SERVICE=0 PLAN=0 PRINT_ONLY=0 FAKE=0 PORT='' MORE=()
    while [ $# -gt 0 ]; do
        case $1 in
            --service) SERVICE=1; shift ;;
            --plan) PLAN=1; shift ;;
            --print-only) PRINT_ONLY=1; shift ;;
            --fake) FAKE=1; shift ;;
            --port)
                if [ $# -lt 2 ]; then die '--port needs a value'; fi
                PORT=$2; shift 2
                case $PORT in '' | *[!0-9]*) die "--port: $PORT is not a port number" ;; esac ;;
            --) shift; MORE=("$@"); break ;;
            -h | --help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
            *) die "start-nibbler.sh: unknown option $1 (--help lists the options; options for nibbler itself go after --)" ;;
        esac
    done
    if [ ! -x "$EXE" ]; then
        die "No bin/nibbler next to this script ($HERE): this is the start script of an installation (install.sh). A build from the repository is started directly, see docs/linux.md."
    fi
    command -v python3 > /dev/null 2>&1 || die 'start-nibbler.sh needs python3 to read settings.json (sudo apt install python3).'

    local R=() status message k8 ARGS
    mapfile -d '' -t R < <(python3 -I -c "$PY" "$HERE" "$FAKE" "$PORT")
    status=${R[0]:-error} message=${R[1]-}
    if [ "$status" != ok ]; then die "${message:-settings.json could not be read}"; fi
    if [ -n "$message" ]; then note "$message"; fi
    PORT=${R[2]}
    local CTX=${R[3]} SLOTS=${R[4]} LISTEN=${R[5]}
    k8=${R[6]}
    ARGS=("${R[@]:7}" "${MORE[@]}")
    local KEYED=0 w
    for w in "${ARGS[@]}"; do if [ "$w" = --api-key ]; then KEYED=1; fi; done
    case $k8 in
        on) export NIBBLER_PROMPT_K8=1 ;;
        off) export NIBBLER_PROMPT_K8=0 ;;
    esac

    if [ "$PRINT_ONLY" = 1 ]; then
        local line=nibbler w
        for w in "${ARGS[@]}"; do line+=" $(shell_word "$w")"; done
        say "$line"
        exit 0
    fi
    if [ "$PLAN" = 1 ]; then exec "$EXE" --plan "${ARGS[@]}"; fi

    # ---- Already running? ----------------------------------------------------------------------------------------
    local owner pid name
    owner=$(listener "$PORT") || exit 1
    if [ -n "$owner" ]; then
        pid=${owner%% *} name=${owner#* }
        if [ "$name" = nibbler ]; then
            note "Nibbler is already running on port $PORT (PID $pid)."
            exit 0
        fi
        if [ "$pid" = 0 ]; then die "Port $PORT is in use by another user's program."; fi
        die "Port $PORT is in use by $name (PID $pid)."
    fi

    # ---- Through the service -------------------------------------------------------------------------------------
    if [ "$SERVICE" = 1 ]; then
        if [ ${#MORE[@]} -gt 0 ] || [ "$FAKE" = 1 ]; then die '--service starts the server with settings.json alone: put the options there.'; fi
        local unit=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/nibbler.service
        if [ ! -f "$unit" ] || ! grep -qF -- "ExecStart=$(unit_word "$HERE/start-nibbler.sh")" "$unit"; then
            die "There is no nibbler.service for this installation ($unit). Run the installer again, or start Nibbler in the terminal: start-nibbler.sh"
        fi
        if ! systemctl --user show-environment > /dev/null 2>&1; then
            die 'Your systemd user session cannot be reached from this shell (systemctl --user). Log in normally (not through su or sudo), or start Nibbler in the terminal: start-nibbler.sh'
        fi
        say "Starting nibbler.service: port $PORT, context $CTX, $SLOTS slots, listening on $LISTEN"
        systemctl --user start nibbler.service || die 'systemctl --user start nibbler.service failed; see: journalctl --user -u nibbler.service'
        local t0=$SECONDS state
        while [ $((SECONDS - t0)) -lt "$WAIT_SEC" ]; do
            sleep 0.5
            if curl -fsS -m 2 -o /dev/null "http://$(local_host "$LISTEN"):$PORT/health" 2> /dev/null; then
                good "Nibbler is ready on port $PORT after $((SECONDS - t0)) s."
                where_lines "$LISTEN" "$PORT" "$KEYED"
                say 'Its output: journalctl --user -u nibbler.service -f'
                exit 0
            fi
            state=$(systemctl --user is-active nibbler.service 2> /dev/null || true)
            if [ "$state" != active ] && [ "$state" != activating ] && [ $((SECONDS - t0)) -ge 2 ]; then
                printf '%s%s%s\n' "$C_RED" 'Nibbler ended while starting. The last lines of its output:' "$C_OFF" >&2
                journalctl --user -u nibbler.service -n 15 --no-pager 2> /dev/null | sed 's/^/  /' >&2 || true
                exit 1
            fi
        done
        die "Nibbler did not answer within $WAIT_SEC s; see: journalctl --user -u nibbler.service"
    fi

    # ---- In the foreground ---------------------------------------------------------------------------------------
    # The server takes this process's place: Ctrl+C and the service's stop signal reach it directly, and its output
    # goes where this script's went (the terminal, the service's journal, a file the caller named).
    cd "$HERE/bin"
    if [ -t 1 ]; then
        say "Starting Nibbler: port $PORT, context $CTX, $SLOTS slots, listening on $LISTEN. Ctrl+C stops it."
        where_lines "$LISTEN" "$PORT" "$KEYED"
    fi
    exec "$EXE" "${ARGS[@]}"
}

main "$@"
