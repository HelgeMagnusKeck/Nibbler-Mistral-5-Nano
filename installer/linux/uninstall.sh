#!/bin/bash
# uninstall.sh - removes Nibbler: stops its server, removes the systemd user service and the program files, and the
# model files too if asked (they are kept by default, so a new install needs no download). It removes only what the
# installer put there, and only in the install folder: a model folder outside it (settings.json "modelDir") is never
# touched. The Linux twin of uninstall.ps1.
#   uninstall.sh                        the installation this script is in, else ~/.local/share/nibbler; asks
#   uninstall.sh --target /data/nibbler another installation
#   uninstall.sh --keep-models          keep the model files without asking; --remove-models: remove them too
#   uninstall.sh --unattended           ask nothing (keeps the models, leaves a busy server running)
#   uninstall.sh --force                stop the server even when it is working on requests
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STOP_SEC=15
# What install.sh copies to the install folder, besides bin/
PROGRAM_FILES=(start-nibbler.sh stop-nibbler.sh uninstall.sh models.json LICENSE THIRD-PARTY-NOTICES.md package.json
               INSTALL.txt settings.json settings.json.bad)

if [ -t 1 ]; then
    C_RED=$'\e[31m' C_GREEN=$'\e[32m' C_YELLOW=$'\e[33m' C_BOLD=$'\e[1m' C_OFF=$'\e[0m'
else
    C_RED='' C_GREEN='' C_YELLOW='' C_BOLD='' C_OFF=''
fi
say() { printf '%s\n' "$*"; }
good() { printf '%s%s%s\n' "$C_GREEN" "$*" "$C_OFF"; }
note() { printf '%s%s%s\n' "$C_YELLOW" "$*" "$C_OFF"; }
bad() { printf '%s%s%s\n' "$C_RED" "$*" "$C_OFF" >&2; }
gb() { awk -v b="$1" 'BEGIN { printf "%.1f GB", b / 1073741824 }'; }
trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; s=${s%"${s##*[![:space:]]}"}; printf '%s' "$s"; }

CAN_ASK=1
ask() {   # question, default (1 yes, 0 no); returns 0 for yes
    local a hint='[y/N]'
    if [ "$2" = 1 ]; then hint='[Y/n]'; fi
    if [ "$CAN_ASK" = 1 ] && read -r -p "$1 $hint " a && [ -n "$(trim "$a")" ]; then
        case $(trim "$a") in [yY]*) return 0 ;; *) return 1 ;; esac
    fi
    [ "$2" = 1 ]
}
is_install() { [ -f "$1/settings.json" ] || [ -f "$1/bin/nibbler" ]; }
alive() { kill -0 "$1" 2> /dev/null; }
# A path as one word of a systemd unit's ExecStart, as install.sh writes it
unit_word() {
    local s=$1
    s=${s//\\/\\\\}; s=${s//\"/\\\"}; s=${s//%/%%}; s=${s//\$/\$\$}
    printf '"%s"' "$s"
}
# Every process named nibbler (its comm), as pgrep -x nibbler lists them, from /proc alone: pgrep (procps) is not on
# every machine, and without it the old "pgrep ... || true" found no server, and the uninstall went on under it.
nibbler_pids() {
    local d c
    for d in /proc/[0-9]*; do
        c=''
        { IFS= read -r c < "$d/comm"; } 2> /dev/null || continue   # a process that ended in between
        if [ "$c" = nibbler ]; then echo "${d#/proc/}"; fi
    done
}
# Every running nibbler whose program is <target>/bin/nibbler (as install.sh finds them)
pids_of_install() {
    local exe=$1 p link a0 a1
    for p in $(nibbler_pids); do
        link=$(readlink "/proc/$p/exe" 2> /dev/null || true)
        if [ "${link% (deleted)}" = "$exe" ]; then echo "$p"; continue; fi
        a0='' a1=''
        { IFS= read -r -d '' a0 && IFS= read -r -d '' a1; } 2> /dev/null < "/proc/$p/cmdline" || true
        if [ "$a0" = "$exe" ] || [ "$a1" = "$exe" ]; then echo "$p"; fi
    done
}
# The ports a process listens on
ports_of() { ss -ltnpH 2> /dev/null | sed -n "s/.*:\([0-9][0-9]*\) .*pid=$1,.*/\1/p" | sort -un | tr '\n' ' '; }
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
# How many requests the server on a port is working on
busy_on() {   # port, settings.json
    slots_json "$1" "$2" 2> /dev/null | python3 -I -c '
import json, sys
try: slots = json.load(sys.stdin)
except Exception: slots = []
print(sum(1 for s in (slots if isinstance(slots, list) else []) if isinstance(s, dict) and s.get("is_processing")))
' 2> /dev/null || echo 0
}
# Every model file models.json names ("files", and each checkpoint it offers, whichever one is installed), as
# "dir/name" lines, then the model folder of settings.json as "modelDir=<folder>"
PY=$(cat <<'PYEOF'
import json, os, re, sys
target = sys.argv[1]
def load(name):
    with open(os.path.join(target, name), encoding='utf-8-sig') as f: return json.load(f)
try:
    m = load('models.json')
    files = list(m.get('files') or [])
    for c in (m.get('checkpoints') or {}).get('choices') or []: files += c.get('files') or []
    seen = set()
    for f in files:
        key = '%s/%s' % (f['dir'], f['name'])
        if key not in seen and '..' not in key.split('/') and not key.startswith('/'):
            seen.add(key); print(key)
    # RadixArk's checkpoint (11 shards), which earlier versions installed: models.json no longer names its shards, so
    # the ones still in the install folder (a switch to NVIDIA's that did not finish) are told by their names
    cp = (m.get('checkpoints') or {}).get('dir') or 'qwen4-nvfp4'
    if '/' not in cp and cp not in ('', '.', '..') and os.path.isdir(os.path.join(target, 'models', cp)):
        for n in sorted(os.listdir(os.path.join(target, 'models', cp))):
            b = n[:-5] if n.endswith('.part') else n
            if re.fullmatch(r'model-\d{5}-of-00011\.safetensors', b) and '%s/%s' % (cp, b) not in seen:
                seen.add('%s/%s' % (cp, b)); print('%s/%s' % (cp, b))
except Exception: pass
try: print('modelDir=%s' % (load('settings.json').get('modelDir') or ''))
except Exception: pass
PYEOF
)

main() {
    local TARGET='' KEEP=0 REMOVE=0 FORCE=0
    while [ $# -gt 0 ]; do
        case $1 in
            --target)
                if [ $# -lt 2 ]; then bad '--target needs a value'; exit 2; fi
                TARGET=$2; shift 2 ;;
            --keep-models) KEEP=1; shift ;;
            --remove-models) REMOVE=1; shift ;;
            --unattended) CAN_ASK=0; shift ;;
            --force) FORCE=1; shift ;;
            -h | --help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
            *) bad "uninstall.sh: unknown option $1"; exit 2 ;;
        esac
    done
    if [ ! -t 0 ]; then CAN_ASK=0; fi
    if [ -z "$TARGET" ]; then
        if is_install "$HERE"; then TARGET=$HERE; else TARGET=${XDG_DATA_HOME:-$HOME/.local/share}/nibbler; fi
    fi
    TARGET=$(realpath -m -- "$TARGET")
    if [ "$TARGET" = / ] || ! is_install "$TARGET"; then
        bad "No Nibbler installation in $TARGET (no settings.json, no bin/nibbler)."
        exit 1
    fi
    cd /   # a shell sitting in the folder would keep it from being removed
    say ''
    printf '%s%s%s\n' "$C_BOLD" "Removing Nibbler from $TARGET" "$C_OFF"

    # ---- Stop the server (every nibbler of this installation) ----------------------------------------------------
    local exe=$TARGET/bin/nibbler unit=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/nibbler.service
    local unit_mine=0 reachable=0 p port ports busy n
    if [ -f "$unit" ] && grep -qF -- "ExecStart=$(unit_word "$TARGET/start-nibbler.sh")" "$unit"; then unit_mine=1; fi
    if command -v systemctl > /dev/null 2>&1 && systemctl --user show-environment > /dev/null 2>&1; then reachable=1; fi
    for p in $(pids_of_install "$exe"); do
        # without ss the ports, and so the requests in progress, are unknown: a busy server would be stopped unasked
        if [ "$FORCE" = 0 ] && ! command -v ss > /dev/null 2>&1; then
            bad "uninstall.sh needs ss to see whether Nibbler (PID $p) is working on requests (sudo apt install iproute2), or --force to stop it anyway. Nothing was removed."
            exit 1
        fi
        ports=$(ports_of "$p"); busy=0
        for port in $ports; do
            n=$(busy_on "$port" "$TARGET/settings.json"); busy=$((busy + ${n:-0}))
        done
        if [ "$busy" -gt 0 ] && [ "$FORCE" = 0 ]; then
            if ! ask "Nibbler (PID $p) is working on $busy request(s). Stop it anyway?" 0; then
                note 'Nothing was removed. Stop Nibbler when it is idle (or use --force), then uninstall again.'
                exit 1
            fi
        fi
        say "  stopping Nibbler (PID $p, port ${ports% })"
        # the service's server through systemd, so it is not started again; any other by its own stop signal
        if [ "$unit_mine" = 1 ] && [ "$reachable" = 1 ] &&
            [ "$(systemctl --user show nibbler.service -p MainPID --value 2> /dev/null || true)" = "$p" ]; then
            systemctl --user stop nibbler.service || true
        else
            kill -TERM "$p" 2> /dev/null || true
        fi
        local t0=$SECONDS
        while alive "$p" && [ $((SECONDS - t0)) -lt "$STOP_SEC" ]; do sleep 0.2; done
        if alive "$p"; then kill -KILL "$p" 2> /dev/null || true; sleep 1; fi
    done
    if [ -n "$(pids_of_install "$exe")" ]; then
        bad 'Nibbler is still running; nothing was removed.'
        exit 1
    fi

    # ---- Keep the models? ----------------------------------------------------------------------------------------
    local files=() model_folder='' line models_dir=$TARGET/models model_bytes=0 remove=0 f
    while IFS= read -r line; do
        case $line in
            modelDir=*) model_folder=${line#modelDir=} ;;
            ?*) files+=("$line") ;;
        esac
    done < <(python3 -I -c "$PY" "$TARGET" 2> /dev/null || true)
    for f in "${files[@]}"; do
        if [ -f "$models_dir/$f" ]; then model_bytes=$((model_bytes + $(stat -c %s -- "$models_dir/$f"))); fi
    done
    if [ "$REMOVE" = 1 ] && [ "$KEEP" = 0 ]; then
        remove=1
    elif [ "$KEEP" = 0 ] && [ "$model_bytes" -gt 0 ]; then
        if ask "Remove the model files too ($(gb "$model_bytes"))? Kept, a new install takes them without downloading." 0; then remove=1; fi
    fi

    # ---- The service (only a unit that starts this installation) -------------------------------------------------
    if [ "$unit_mine" = 1 ]; then
        if [ "$reachable" = 1 ]; then systemctl --user disable --now nibbler.service > /dev/null 2>&1 || true; fi
        rm -f -- "$unit"
        # without the user session the link "enable" made is removed by hand
        rm -f -- "$(dirname "$unit")/default.target.wants/nibbler.service"
        if [ "$reachable" = 1 ]; then systemctl --user daemon-reload || true; fi
        say "  removed  $unit"
    fi

    # ---- Program files -------------------------------------------------------------------------------------------
    rm -rf -- "$TARGET/bin"
    for f in "${PROGRAM_FILES[@]}"; do rm -f -- "$TARGET/$f"; done
    say '  removed  the program files'

    # ---- Model files ---------------------------------------------------------------------------------------------
    if [ "$remove" = 1 ]; then
        local -A dirs=()
        for f in "${files[@]}"; do
            rm -f -- "$models_dir/$f" "$models_dir/$f.part"
            dirs[${f%/*}]=1
        done
        rm -f -- "$models_dir/.verified.json"
        for f in "${!dirs[@]}"; do rmdir -- "$models_dir/$f" 2> /dev/null || true; done
        rmdir -- "$models_dir" 2> /dev/null || true
        say "  removed  the model files ($(gb "$model_bytes"))"
    elif [ "$model_bytes" -gt 0 ]; then
        say "  kept     the model files in $models_dir ($(gb "$model_bytes"))"
    fi
    if [ -n "$model_folder" ] && [ -d "$model_folder" ]; then
        say "  kept     the model folder $model_folder: it is outside the installation; delete it yourself if you no longer need it"
    fi

    rmdir -- "$TARGET" 2> /dev/null || true
    say ''
    if [ -d "$TARGET" ]; then
        local left
        left=$(ls -A -- "$TARGET" | tr '\n' ' ')
        good "Nibbler is removed; $TARGET keeps: ${left% }"
    else
        good 'Nibbler is removed.'
    fi
    exit 0
}

main "$@"
