#!/bin/bash
# install.sh - installs Nibbler for this Linux user on an NVIDIA DGX Spark (aarch64): checks the machine, copies the
# program, fetches the model files (from Hugging Face, or from a folder with --source) and checks every file's sha256,
# then writes the systemd user service. Rerun it to repair or update: files that are already right are kept.
# The Linux twin of install.ps1: the same layout, the same settings.json, the same models.json.
# Needs bash, curl, sha256sum and python3 (standard library only); nothing is installed system-wide, no sudo.
#   ./install.sh                           to ~/.local/share/nibbler, the model files from Hugging Face (45 GB)
#   ./install.sh --target /data/nibbler    another folder
#   ./install.sh --source /mnt/usb [--link]  model files from a folder (found by file name, also behind symbolic
#                                          links such as a Hugging Face cache; checked by sha256); --link: hard links
#                                          instead of copies when the folder is on the same file system
#   ./install.sh --model-dir /data/qwen4   the model folder: keep the checkpoint (43.7 GB of the 45) in this folder
#                                          instead of the install folder. Files already there are used where they are
#                                          (checked by sha256), missing ones are fetched into it, and a copy in the
#                                          install folder is removed. Nothing else in the folder is ever deleted. Kept
#                                          in settings.json ("modelDir"), so a rerun keeps it; --no-model-dir puts the
#                                          checkpoint back in the install folder (taken from the model folder, whose
#                                          files stay)
#   The checkpoint is NVIDIA's (models.json "checkpoints"). RadixArk's, which earlier versions could install (11
#   shards, model-000NN-of-00011.safetensors), is no longer supported: in the install folder NVIDIA's is fetched in
#   its place (asked first; --unattended takes yes) and RadixArk's files go once NVIDIA's are all there; a model folder
#   that holds it is refused, and nothing in it is touched
#   ./install.sh --no-w4                   without the dense W4 side file (models/w4, 0.8 GB): it is not downloaded,
#                                          and settings.json says "w4": false (the server starts with --no-w4: the
#                                          dense matrices in 8-bit, slower writing). A side file already there stays
#                                          where it is. --w4 turns it on again (downloads it if missing or wrong,
#                                          "w4": true). Without either the setting is kept (absent: on); asked once
#                                          when it is not set yet
#   ./install.sh --port 8086               the server's port (kept in settings.json)
#   ./install.sh --autostart               enable the systemd user service: Nibbler starts with your user session
#                                          (asked otherwise); --no-autostart: disable it
#   ./install.sh --unattended              ask nothing, take the defaults
#   ./install.sh --verify                  hash every model file again (a rerun trusts files it checked before)
#   ./install.sh --force                   install even when a check of this machine fails
#   --min-ram-gb / --min-disk-gb / --min-driver   the limits of the checks (for tests)
#   NIBBLER_HF_BASE (environment)          another host for the downloads than https://huggingface.co (for tests)
# The memory here is one pool for Linux and the GPU: there is no GPU share to set. At the end the installed
# nibbler --plan says what a start with the settings would take. tests/installer/linux tests this script.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HF_BASE=${NIBBLER_HF_BASE:-https://huggingface.co}
HF_BASE=${HF_BASE%/}
GIB=1073741824
# Copied to the install folder (uninstall.sh removes the same list). The first ones must be in the package.
REQUIRED=(start-nibbler.sh stop-nibbler.sh uninstall.sh models.json LICENSE THIRD-PARTY-NOTICES.md)
OPTIONAL=(package.json INSTALL.txt)
# What a start with the installer's defaults takes (192K context, 8 slots; nibbler.exe --plan on Windows, 2026-12-18,
# installer/install.ps1): about 27 GiB on the GPU and 22.75 GiB of pinned memory; since 2026-12-20 (wide copy rounds on
# by default) 27.6 and 22.83. Here both come out of the same memory. Only for the warning before the install; the
# installed nibbler --plan gives this machine's own numbers.
NEED_NOW_GIB=51

if [ -t 1 ]; then
    C_RED=$'\e[31m' C_GREEN=$'\e[32m' C_YELLOW=$'\e[33m' C_BOLD=$'\e[1m' C_OFF=$'\e[0m'
else
    C_RED='' C_GREEN='' C_YELLOW='' C_BOLD='' C_OFF=''
fi
say() { printf '%s\n' "$*"; }
good() { printf '%s%s%s\n' "$C_GREEN" "$*" "$C_OFF"; }
note() { printf '%s%s%s\n' "$C_YELLOW" "$*" "$C_OFF"; }
bad() { printf '%s%s%s\n' "$C_RED" "$*" "$C_OFF"; }
title() { printf '%s%s%s\n' "$C_BOLD" "$*" "$C_OFF"; }
die() { bad "$*"; exit 1; }
gb() { awk -v b="$1" 'BEGIN { printf "%.1f GB", b / 1073741824 }'; }
to_bytes() { awk -v g="$1" 'BEGIN { printf "%.0f", g * 1073741824 }'; }
trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; s=${s%"${s##*[![:space:]]}"}; printf '%s' "$s"; }
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" = "$2" ]; }
folder() { realpath -m -- "$1"; }
# The nearest folder that exists: a folder that is still to be made has its file system and free space from it
existing_dir() { local p=$1; while [ ! -d "$p" ]; do p=$(dirname "$p"); done; printf '%s' "$p"; }
fs_id() { stat -c %d -- "$(existing_dir "$1")"; }
free_bytes() { df -B1 --output=avail -- "$(existing_dir "$1")" 2>/dev/null | tail -n 1 | tr -d ' '; }
sha_of() { sha256sum < "$1" | cut -d ' ' -f 1; }

CAN_ASK=1
ask() {   # question, default (1 yes, 0 no); returns 0 for yes
    local a hint='[y/N]'
    if [ "$2" = 1 ]; then hint='[Y/n]'; fi
    if [ "$CAN_ASK" = 1 ] && read -r -p "$1 $hint " a && [ -n "$(trim "$a")" ]; then
        case $(trim "$a") in [yY]*) return 0 ;; *) return 1 ;; esac
    fi
    [ "$2" = 1 ]
}

# ---- JSON: models.json, settings.json, the cache of checked files, nibbler --plan's answer (python3, no packages) --
# Fields are separated by the unit separator (0x1f): a tab would let bash's read skip empty fields.
PY=$(cat <<'PYEOF'
import json, os, shutil, sys

SEP = '\x1f'
def out(*fields): sys.stdout.write(SEP.join(str(f) for f in fields) + '\n')
def load(path):
    with open(path, encoding='utf-8-sig') as f: return json.load(f)
def bad_part(s):   # a folder or file name that could leave the models folder
    return (not isinstance(s, str) or not s or s.startswith('/') or '\\' in s or any(ord(c) < 32 for c in s)
            or any(p in ('', '.', '..') for p in s.split('/')))

def cpdir(path):
    cp = load(path).get('checkpoints')
    out(cp['dir'] if cp else '')

# The files to install: "files", with those of the checkpoint's folder replaced by the chosen checkpoint's. The
# choice: the first whose files are complete in one of the folders ("complete"), else the default (since RadixArk's
# checkpoint is no longer offered, the one choice is NVIDIA's).
def manifest(path, *folders):
    m = load(path)
    files = list(m.get('files') or [])
    cp = m.get('checkpoints')
    if cp:
        choices = list(cp.get('choices') or [])
        def complete(folder):
            for c in choices:
                if all(os.path.isfile(os.path.join(folder, f['name'])) and
                       os.path.getsize(os.path.join(folder, f['name'])) == int(f['size']) for f in c['files']):
                    return c
            return None
        choice = None
        for folder in folders:
            if folder and not choice: choice = complete(folder)
        if choice: out('complete')
        else: choice = next((c for c in choices if c['id'] == cp.get('default')), None)
        if choice:
            files = [f for f in files if f['dir'] != cp['dir']] + list(choice['files'])
            out('choice', choice['id'], choice.get('name') or choice['id'], choice.get('repo') or '')
        for name in sorted({f['name'] for c in choices for f in c['files']}): out('cpname', name)
    for f in files:
        src = f.get('source')
        if isinstance(src, str): kind, repo, commit, where = src, '-', '-', '-'
        else: kind, repo, commit, where = 'url', src['repo'], src['commit'], src['path']
        if bad_part(f['dir']) or bad_part(f['name']) or '/' in f['name']:
            out('error', 'models.json: not a file name: %r in %r' % (f['name'], f['dir'])); return
        out('file', f['dir'], f['name'], int(f['size']), str(f['sha256']).lower(), kind, repo, commit, where)

def setting(path, key):
    v = load(path).get(key)
    out('' if v is None else v)
def flag(path, key):   # a true / false setting: "true", "false", or "" for anything else
    v = load(path).get(key)
    out('true' if v is True else 'false' if v is False else '')

# settings.json: the defaults, then what the file held (a rerun keeps it), then the port, the model folder and w4
def settings_write(path, port, model_dir, w4):
    s = {'port': 8085, 'ctx': 196608, 'slots': 8, 'listen': '127.0.0.1', 'apiKey': ''}
    state = 'ok'
    if os.path.exists(path):
        try:
            old = load(path)
            if not isinstance(old, dict): raise ValueError('not an object')
            s.update(old)
        except Exception:
            shutil.copyfile(path, path + '.bad'); state = 'bad'
    if int(port) > 0: s['port'] = int(port)
    if model_dir: s['modelDir'] = model_dir
    else: s.pop('modelDir', None)
    s['w4'] = w4 == '1'
    with open(path + '.new', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(s, f, indent=2); f.write('\n')
    os.replace(path + '.new', path)
    out(state, s.get('port'), s.get('ctx'), s.get('slots'), s.get('listen'), 'key' if s.get('apiKey') else 'nokey')

def cache_read(path):
    try: c = load(path)
    except Exception: return
    for k, v in c.items():
        if isinstance(v, dict): out(k, v.get('size', ''), v.get('mtime', ''), v.get('sha256', ''))
def cache_write(path):
    c = {}
    for line in sys.stdin.read().split('\n'):
        p = line.split(SEP)
        if len(p) == 4: c[p[0]] = {'size': p[1], 'mtime': p[2], 'sha256': p[3]}
    with open(path + '.new', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(dict(sorted(c.items())), f, indent=2); f.write('\n')
    os.replace(path + '.new', path)

# nibbler --plan prints one line of JSON (src/server/main.cpp): ok, error, and what a start takes
def plan(code):
    text = sys.stdin.read()
    lines = [l for l in text.splitlines() if l.lstrip().startswith('{')]
    p = None
    if lines:
        try: p = json.loads(lines[-1])
        except Exception: p = None
    if not isinstance(p, dict) or p.get('format') != 1:
        first = next((l.strip() for l in text.splitlines() if l.strip()), '')
        out('none', ('exit code %s: %s' % (code, first)).rstrip(': ')); return
    gib = 1024.0 ** 3
    if p.get('ok'):
        t = 'the server would start'
        need, pl = p.get('need') or {}, p.get('plan') or {}
        try:
            if need.get('device') is not None and need.get('pinned') is not None:
                t += '; it takes %.1f GB of GPU memory and %.1f GB of pinned memory' % (
                    float(need['device']) / gib, float(need['pinned']) / gib)
                if pl.get('kvGib') is not None: t += ' (a %.1f GB conversation cache)' % float(pl['kvGib'])
        except (TypeError, ValueError): pass
        out('ok', t, '')
    else:
        advice = (p.get('advice') or {}).get('text') or ''
        out('warn', 'the server would not start now', ' '.join(x for x in (str(p.get('error') or '').strip(), advice) if x))

def pkg(path, key):
    try: v = load(path).get(key)
    except Exception: v = None
    out('' if v is None else v)

globals()[sys.argv[1]](*sys.argv[2:])
PYEOF
)
py() { python3 -I -c "$PY" "$@"; }

# ---- This installation's server processes -------------------------------------------------------------------------
# Every running nibbler whose program is <target>/bin/nibbler (a replaced file shows as "(deleted)"); a stand-in that
# is a script (the tests') has the program as its interpreter's first argument.
# Every process named nibbler (its comm), as pgrep -x nibbler lists them, from /proc alone: pgrep (procps) is not on
# every machine, and without it the old "pgrep ... || true" found no server, so the checks went on under a running one.
nibbler_pids() {
    local d c
    for d in /proc/[0-9]*; do
        c=''
        { IFS= read -r c < "$d/comm"; } 2> /dev/null || continue   # a process that ended in between
        if [ "$c" = nibbler ]; then echo "${d#/proc/}"; fi
    done
}
pids_of_install() {
    local exe=$1 p link a0 a1
    for p in $(nibbler_pids); do
        link=$(readlink "/proc/$p/exe" 2>/dev/null || true)
        if [ "${link% (deleted)}" = "$exe" ]; then echo "$p"; continue; fi
        a0='' a1=''
        { IFS= read -r -d '' a0 && IFS= read -r -d '' a1; } 2>/dev/null < "/proc/$p/cmdline" || true
        if [ "$a0" = "$exe" ] || [ "$a1" = "$exe" ]; then echo "$p"; fi
    done
}

# ---- The checks' lines -------------------------------------------------------------------------------------------
FAILED=0
WARNED=0
check() {   # ok|warn|fail, name, value, fix
    case $1 in
        ok) good "  [ok]   $2: $3" ;;
        warn) WARNED=$((WARNED + 1)); note "  [warn] $2: $3"; note "         fix: $4" ;;
        fail) FAILED=$((FAILED + 1)); bad "  [FAIL] $2: $3"; note "         fix: $4" ;;
    esac
}

# ---- The cache of files whose sha256 was checked: models/.verified.json, as install.ps1 keeps it -------------------
declare -A CACHE_SIZE=() CACHE_MTIME=() CACHE_SHA=()
cache_load() {
    local k s m h
    [ -f "$CACHE_FILE" ] || return 0
    while IFS=$'\x1f' read -r k s m h; do
        if [ -n "$k" ]; then CACHE_SIZE[$k]=$s; CACHE_MTIME[$k]=$m; CACHE_SHA[$k]=$h; fi
    done < <(py cache_read "$CACHE_FILE")
}
cache_save() {
    local k
    for k in "${!CACHE_SHA[@]}"; do
        printf '%s\x1f%s\x1f%s\x1f%s\n' "$k" "${CACHE_SIZE[$k]}" "${CACHE_MTIME[$k]}" "${CACHE_SHA[$k]}"
    done | py cache_write "$CACHE_FILE"
}
is_cached() {   # key, path, sha256
    [ "${CACHE_SHA[$1]:-}" = "$3" ] && [ "${CACHE_SIZE[$1]:-}" = "$(stat -L -c %s -- "$2")" ] &&
        [ "${CACHE_MTIME[$1]:-}" = "$(stat -L -c %.9Y -- "$2")" ]
}
set_cached() {   # key, path, sha256
    CACHE_SIZE[$1]=$(stat -L -c %s -- "$2")
    CACHE_MTIME[$1]=$(stat -L -c %.9Y -- "$2")
    CACHE_SHA[$1]=$3
}
drop_cached() { unset "CACHE_SIZE[$1]" "CACHE_MTIME[$1]" "CACHE_SHA[$1]"; }

# ---- The model files' list (filled from models.json in main) ------------------------------------------------------
F_DIR=() F_NAME=() F_SIZE=() F_SHA=() F_KIND=() F_REPO=() F_COMMIT=() F_PATH=()
CP_NAMES=()                 # every file name of every checkpoint models.json offers
declare -A SRC_CANDS=()     # file name -> lines "size<TAB>path" found under --source
MOVED_FROM=()               # where the checkpoint's files were before the model folder changed

# Where a model file is, or goes
model_path() {
    if [ -n "$MODEL_FOLDER" ] && [ "${F_DIR[$1]}" = "$CP_DIR" ]; then printf '%s/%s' "$MODEL_FOLDER" "${F_NAME[$1]}"
    else printf '%s/%s/%s' "$MODELS_DIR" "${F_DIR[$1]}" "${F_NAME[$1]}"; fi
}
# Files on disk that may be this model file (the right name and size), one per line: the package's own (bundled),
# those under --source, and for the checkpoint the folders it was in before
candidates() {
    local i=$1 b sz p from
    if [ "${F_KIND[$i]}" = bundled ]; then
        b=$HERE/models/${F_DIR[$i]}/${F_NAME[$i]}
        if [ -f "$b" ]; then printf '%s\n' "$b"; fi
    fi
    if [ -n "${SRC_CANDS[${F_NAME[$i]}]:-}" ]; then
        while IFS=$'\t' read -r sz p; do
            if [ "$sz" = "${F_SIZE[$i]}" ]; then printf '%s\n' "$p"; fi
        done <<< "${SRC_CANDS[${F_NAME[$i]}]}"
    fi
    if [ "${F_DIR[$i]}" = "$CP_DIR" ]; then
        for from in "${MOVED_FROM[@]}"; do
            p=$from/${F_NAME[$i]}
            if [ -f "$p" ] && [ "$(stat -L -c %s -- "$p")" = "${F_SIZE[$i]}" ]; then printf '%s\n' "$p"; fi
        done
    fi
}

# A file from disk: a hard link (--link, same file system) or a copy, hashed on the way; fails if its sha256 differs
from_file() {   # from, destination, sha256, key
    local from=$1 dest=$2 sha=$3 key=$4 linked=0 h part="$2.part"
    if [ "$LINK" = 1 ]; then
        if [ "$(stat -L -c %d -- "$from")" = "$(fs_id "$dest")" ]; then
            if ln -L -- "$from" "$dest" 2>/dev/null; then linked=1; else note "  note     hard link failed for $key; copying"; fi
        else
            note "  note     $from is on another file system; copying"
        fi
    fi
    if [ "$linked" = 1 ]; then
        h=$(sha_of "$dest") || h=''
    else
        # one read: tee writes the copy while sha256sum hashes it
        h=$(tee -- "$part" < "$from" | sha256sum | cut -d ' ' -f 1) || h=''
    fi
    if [ "$h" != "$sha" ]; then
        if [ -z "$h" ]; then bad "  error    $key from $from: could not be read or written"
        else note "  skip     $from (sha256 differs)"; fi
        if [ "$linked" = 1 ]; then rm -f -- "$dest"; else rm -f -- "$part"; fi
        return 1
    fi
    if [ "$linked" = 1 ]; then good "  linked   $key"; else mv -f -- "$part" "$dest"; good "  copied   $key"; fi
}

# curl into <file>.part; -C - continues a partial file with a range request. A server that cannot continue it
# (no byte ranges: curl's exit 33; another file there: 22) gets one new download from the start.
download() {   # url, part, key, size
    local url=$1 part=$2 key=$3 size=$4 have=0 before=0 rc=0 try
    if [ "$size" = 0 ]; then : > "$part"; return 0; fi
    for try in 1 2; do
        have=0
        if [ -f "$part" ]; then have=$(stat -c %s -- "$part"); fi
        if [ "$have" -gt "$size" ]; then rm -f -- "$part"; have=0; fi
        if [ "$have" = "$size" ]; then return 0; fi
        before=$have
        if [ "$have" -gt 0 ]; then say "  resume   $key ($(gb "$have") of $(gb "$size") there)"
        else say "  download $key ($(gb "$size"))"; fi
        rc=0
        curl "${CURL_OPTS[@]}" -C - -o "$part" "$url" || rc=$?
        have=0
        if [ -f "$part" ]; then have=$(stat -c %s -- "$part"); fi
        if [ "$have" = "$size" ]; then return 0; fi
        if [ "$try" = 1 ] && [ "$before" -gt 0 ] && { [ "$rc" = 33 ] || [ "$rc" = 22 ]; }; then
            note "  note     $key: the server does not continue the partial download (curl exit $rc); starting it again"
            rm -f -- "$part"
            continue
        fi
        break
    done
    bad "  error    $key: curl stopped (exit $rc) with $have of $size bytes; run the installer again to resume"
    return 1
}
from_web() {   # index, destination, sha256, key
    local i=$1 dest=$2 sha=$3 key=$4 url part h
    url=$HF_BASE/${F_REPO[$i]}/resolve/${F_COMMIT[$i]}/${F_PATH[$i]}
    part=$dest.part
    download "$url" "$part" "$key" "${F_SIZE[$i]}" || return 1
    h=$(sha_of "$part")
    if [ "$h" != "$sha" ]; then
        bad "  BAD      $key: the download has sha256 $h, expected $sha; deleted it"
        rm -f -- "$part"
        return 1
    fi
    mv -f -- "$part" "$dest"
    good "  fetched  $key"
}

# A program file: written beside the old one and renamed over it, so a running server keeps the file it started from
copy_program_file() {   # from, to, mode
    cp -f -- "$1" "$2.new" && chmod "$3" "$2.new" && mv -f -- "$2.new" "$2" ||
        die "Could not write $2. Check the folder's permissions and free space, then run the installer again."
}

# A path as one word of a systemd unit's ExecStart: in double quotes, with \ and " escaped, % and $ doubled
unit_word() {
    local s=$1
    s=${s//\\/\\\\}; s=${s//\"/\\\"}; s=${s//%/%%}; s=${s//\$/\$\$}
    printf '"%s"' "$s"
}
# The listen address as the host of a URL on this machine, and this machine's address for other machines: as
# start-nibbler.sh has them (local_host, lan_url_host)
local_host() {
    case $1 in
        '' | 0.0.0.0 | :: | '*' | localhost) printf '127.0.0.1' ;;
        *:*) printf '[%s]' "$1" ;;
        *) printf '%s' "$1" ;;
    esac
}
lan_url_host() {
    local all a
    all=$(hostname -I 2> /dev/null) || all=''
    for a in $all; do
        case $a in *:*) ;; *) printf '%s' "$a"; return 0 ;; esac
    done
    a=${all%% *}
    if [ -n "$a" ]; then printf '[%s]' "$a"; fi
}
systemd_user() { command -v systemctl > /dev/null 2>&1 && systemctl --user show-environment > /dev/null 2>&1; }

main() {
    local TARGET='' SOURCE='' MODEL_DIR='' NO_MODEL_DIR=0 PORT=0 AUTOSTART='' UNATTENDED=0 VERIFY=0 FORCE=0
    local W4_OPT=''   # --w4 yes, --no-w4 no, else the setting
    local MIN_RAM_GB=100 MIN_DISK_GB=50 MIN_DRIVER=''
    LINK=0
    while [ $# -gt 0 ]; do
        case $1 in
            --target | --source | --model-dir | --port | --min-ram-gb | --min-disk-gb | --min-driver)
                if [ $# -lt 2 ]; then die "$1 needs a value"; fi
                case $1 in
                    --target) TARGET=$2 ;; --source) SOURCE=$2 ;;
                    --model-dir) MODEL_DIR=$2 ;; --port) PORT=$2 ;; --min-ram-gb) MIN_RAM_GB=$2 ;;
                    --min-disk-gb) MIN_DISK_GB=$2 ;; --min-driver) MIN_DRIVER=$2 ;;
                esac
                shift 2 ;;
            --link) LINK=1; shift ;;
            --no-model-dir) NO_MODEL_DIR=1; shift ;;
            --w4) if [ "$W4_OPT" = no ]; then die '--w4 and --no-w4: give one of them'; fi; W4_OPT=yes; shift ;;
            --no-w4) if [ "$W4_OPT" = yes ]; then die '--w4 and --no-w4: give one of them'; fi; W4_OPT=no; shift ;;
            --autostart) AUTOSTART=yes; shift ;;
            --no-autostart) AUTOSTART=no; shift ;;
            --unattended) UNATTENDED=1; shift ;;
            --verify) VERIFY=1; shift ;;
            --force) FORCE=1; shift ;;
            -h | --help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
            *) die "install.sh: unknown option $1 (--help lists the options)" ;;
        esac
    done
    case $PORT in '' | *[!0-9]*) die "--port: $PORT is not a port number" ;; esac
    if [ "$UNATTENDED" = 1 ] || [ ! -t 0 ]; then CAN_ASK=0; fi
    if [ -t 1 ]; then CURL_OPTS=(-fL -#); else CURL_OPTS=(-fL -sS); fi
    # a connection that stays below 1 KB/s for two minutes is given up, and tried again like a timeout
    CURL_OPTS+=(--retry 5 --retry-delay 5 --connect-timeout 30 --speed-limit 1024 --speed-time 120)

    # ---- The package ---------------------------------------------------------------------------------------------
    say ''
    title 'Nibbler setup'
    # ss: start-nibbler.sh and stop-nibbler.sh find the running server with it (minimal containers lack iproute2)
    local t missing=() pkgs=()
    for t in python3 curl sha256sum ss; do
        if ! command -v "$t" > /dev/null 2>&1; then
            missing+=("$t")
            case $t in sha256sum) pkgs+=(coreutils) ;; ss) pkgs+=(iproute2) ;; *) pkgs+=("$t") ;; esac
        fi
    done
    if [ ${#missing[@]} -gt 0 ]; then
        die "The installer needs ${missing[*]}; nothing was changed. On DGX OS and Ubuntu: sudo apt install ${pkgs[*]}"
    fi
    missing=()
    for t in "${REQUIRED[@]}"; do
        if [ ! -f "$HERE/$t" ]; then missing+=("$t"); fi
    done
    if [ ! -f "$HERE/bin/nibbler" ]; then missing+=(bin/nibbler); fi
    if [ ${#missing[@]} -gt 0 ]; then
        die "This folder is not a complete Nibbler package; missing: ${missing[*]}. Unpack the whole archive and run install.sh from it."
    fi
    local VERSION=''
    if [ -f "$HERE/package.json" ]; then VERSION=$(py pkg "$HERE/package.json" version); fi
    if [ -z "$TARGET" ]; then TARGET=${XDG_DATA_HOME:-$HOME/.local/share}/nibbler; fi
    TARGET=$(folder "$TARGET")
    if [ "$TARGET" = / ]; then die '--target: not the root folder'; fi
    MODELS_DIR=$TARGET/models
    local EXE=$TARGET/bin/nibbler

    # The model folder: where the files of the checkpoint (models.json's checkpoints.dir) are kept when not in the
    # install folder: --model-dir, else the "modelDir" an earlier run left in settings.json. Its files are treated as
    # those in the install folder are (kept when right, replaced when wrong, fetched when missing), but nothing else
    # in it is ever deleted. The drafter and the side file stay in the install folder.
    CP_DIR=$(py cpdir "$HERE/models.json") || die 'models.json cannot be read'
    local OWN_CP_DIR='' OLD_MODEL_FOLDER='' om=''
    if [ -n "$CP_DIR" ]; then OWN_CP_DIR=$MODELS_DIR/$CP_DIR; fi
    if [ -f "$TARGET/settings.json" ] && [ -n "$CP_DIR" ]; then
        om=$(py setting "$TARGET/settings.json" modelDir 2> /dev/null) || om=''
        if [ -n "$om" ]; then
            OLD_MODEL_FOLDER=$(folder "$om")
            if [ "$OLD_MODEL_FOLDER" = "$OWN_CP_DIR" ]; then OLD_MODEL_FOLDER=''; fi
        fi
    fi
    MODEL_FOLDER=$OLD_MODEL_FOLDER
    if [ "$NO_MODEL_DIR" = 1 ]; then
        if [ -n "$MODEL_DIR" ]; then die '--model-dir and --no-model-dir: give one of them'; fi
        MODEL_FOLDER=''
    elif [ -n "$MODEL_DIR" ]; then
        if [ -z "$CP_DIR" ]; then die "--model-dir: this package's models.json names no checkpoint folder"; fi
        MODEL_FOLDER=$(folder "$MODEL_DIR")
        if [ "$MODEL_FOLDER" = "$OWN_CP_DIR" ]; then MODEL_FOLDER=''; fi
        if [ -n "$MODEL_FOLDER" ] && { [ "$MODEL_FOLDER" = "$TARGET" ] || [[ $MODEL_FOLDER == "$TARGET"/* ]]; }; then
            die "--model-dir: $MODEL_FOLDER is inside the install folder. Give a folder outside it, or --no-model-dir for the install folder's own."
        fi
    elif [ -n "$MODEL_FOLDER" ] && [ ! -d "$MODEL_FOLDER" ]; then
        die "The model folder $MODEL_FOLDER (settings.json \"modelDir\") was not found; nothing was changed. Connect its drive, or give the folder again: install.sh --model-dir <folder> (--no-model-dir for the install folder)."
    fi
    local MODEL_FOLDER_CHANGED=0
    if [ "$MODEL_FOLDER" != "$OLD_MODEL_FOLDER" ]; then
        MODEL_FOLDER_CHANGED=1
        # the checkpoint's files are taken from where they were rather than fetched again
        if [ -n "$MODEL_FOLDER" ] && [ -n "$OWN_CP_DIR" ]; then MOVED_FROM+=("$OWN_CP_DIR"); fi
        if [ -n "$OLD_MODEL_FOLDER" ]; then MOVED_FROM+=("$OLD_MODEL_FOLDER"); fi
    fi

    # The checkpoint: models.json's "checkpoints" names it for the folder checkpoints.dir: the choice whose files are
    # already there (in the model folder; else, when that is new, where they were), else checkpoints.default. Its
    # files replace those of checkpoints.dir in "files".
    local CHOICE_ID='' CHOICE_NAME='' CHOICE_REPO='' CHOICE_COMPLETE=0 kind a b c d e f g h
    while IFS=$'\x1f' read -r kind a b c d e f g h; do
        case $kind in
            error) die "$a" ;;
            complete) CHOICE_COMPLETE=1 ;;
            choice) CHOICE_ID=$a; CHOICE_NAME=$b; CHOICE_REPO=$c ;;
            cpname) CP_NAMES+=("$a") ;;
            file) F_DIR+=("$a"); F_NAME+=("$b"); F_SIZE+=("$c"); F_SHA+=("$d"); F_KIND+=("$e"); F_REPO+=("$f"); F_COMMIT+=("$g"); F_PATH+=("$h") ;;
        esac
    done < <(py manifest "$HERE/models.json" "${MODEL_FOLDER:-$OWN_CP_DIR}" "${MOVED_FROM[@]}" || printf 'error\x1f%s\n' 'models.json cannot be read')
    if [ ${#F_NAME[@]} -eq 0 ]; then die 'models.json lists no model files'; fi
    # The server loads every *.safetensors of the checkpoint's folder. In the install folder whatever is not this
    # checkpoint's is removed at the end; a model folder is the user's, so one that holds other model files is refused
    local i x base mine foreign=() old_shards=() old_bytes=0 cp_bytes=0
    for i in "${!F_NAME[@]}"; do
        if [ "${F_DIR[$i]}" = "$CP_DIR" ]; then cp_bytes=$((cp_bytes + F_SIZE[i])); fi
    done
    # RadixArk's checkpoint (11 shards), which earlier versions could install, is no longer supported. Its shards are
    # told by their names, as models.json no longer lists them.
    old_shards_in() {
        local y
        old_shards=()
        if [ -z "$1" ] || [ ! -d "$1" ]; then return; fi
        for y in "$1"/model-?????-of-00011.safetensors "$1"/model-?????-of-00011.safetensors.part; do
            if [ -e "$y" ] || [ -L "$y" ]; then old_shards+=("$y"); fi
        done
    }
    if [ -n "$MODEL_FOLDER" ] && [ -n "$CHOICE_ID" ] && [ -d "$MODEL_FOLDER" ]; then
        old_shards_in "$MODEL_FOLDER"
        if [ ${#old_shards[@]} -gt 0 ]; then
            die "The model folder $MODEL_FOLDER holds RadixArk's checkpoint (11 shards, model-00001-of-00011.safetensors ...), which this version of Nibbler no longer supports: it runs NVIDIA's checkpoint ($(gb "$cp_bytes")). Nothing was changed, and the files in $MODEL_FOLDER are yours: Nibbler never deletes them. Give an empty folder for NVIDIA's checkpoint (--model-dir <folder>), or --no-model-dir for the install folder."
        fi
        for x in "$MODEL_FOLDER"/*.safetensors "$MODEL_FOLDER"/*.safetensors.part; do
            if [ ! -e "$x" ] && [ ! -L "$x" ]; then continue; fi
            base=$(basename "$x"); base=${base%.part}; mine=0
            for i in "${!F_NAME[@]}"; do
                if [ "${F_DIR[$i]}" = "$CP_DIR" ] && [ "${F_NAME[$i]}" = "$base" ]; then mine=1; fi
            done
            if [ "$mine" = 0 ]; then foreign+=("$(basename "$x")"); fi
        done
        if [ ${#foreign[@]} -gt 0 ]; then
            local shown="${foreign[*]:0:3}"
            if [ ${#foreign[@]} -gt 3 ]; then shown+=' ...'; fi
            die "The model folder $MODEL_FOLDER holds model files that are not the $CHOICE_NAME checkpoint's (${shown// /, }): the server would load them too. Nothing was changed. Give a folder that is empty or holds only that checkpoint (--model-dir <folder>), or --no-model-dir for the install folder."
        fi
    fi
    # RadixArk's checkpoint in the install folder: this installer's own files. NVIDIA's takes its place (a download of
    # its size unless --source has it), and RadixArk's files go once NVIDIA's are all there (below).
    old_shards_in "$OWN_CP_DIR"
    if [ ${#old_shards[@]} -gt 0 ] && [ -n "$CHOICE_ID" ] && [ "$CHOICE_COMPLETE" = 0 ]; then
        for x in "${old_shards[@]}"; do old_bytes=$((old_bytes + $(stat -c %s -- "$x"))); done
        note "RadixArk's checkpoint in $OWN_CP_DIR (${#old_shards[@]} files, $(gb "$old_bytes")) is no longer supported: this version of Nibbler runs NVIDIA's checkpoint ($(gb "$cp_bytes"))."
        if ! ask "  Fetch NVIDIA's checkpoint now? RadixArk's files are removed once it is complete." 1; then
            die "Nothing was changed. Run the installer again to switch to NVIDIA's checkpoint."
        fi
    fi
    # The dense W4 side file (models.json's file in "w4"): settings.json "w4", which the Nibbler app's setup writes
    # too. --w4 / --no-w4 set it; without either the setting is kept (absent: on), and when it is not set yet and the
    # file is not there, the user is asked once (the answer is kept). Off: the file is not fetched, one already there
    # is left where it is (turning it on again needs no download; the server does not read it with --no-w4), and the
    # totals leave it out.
    local W4_DIR=w4 USE_W4=1 old_w4='' side_bytes=0 side_there=1 SIDE_KEYS=()
    for i in "${!F_NAME[@]}"; do
        if [ "${F_DIR[$i]}" = "$W4_DIR" ]; then
            SIDE_KEYS+=("${F_DIR[$i]}/${F_NAME[$i]}")
            side_bytes=$((side_bytes + F_SIZE[i]))
            x=$MODELS_DIR/${F_DIR[$i]}/${F_NAME[$i]}
            if [ ! -f "$x" ] || [ "$(stat -L -c %s -- "$x")" != "${F_SIZE[$i]}" ]; then side_there=0; fi
        fi
    done
    if [ -f "$TARGET/settings.json" ]; then old_w4=$(py flag "$TARGET/settings.json" w4 2> /dev/null) || old_w4=''; fi
    case $W4_OPT in
        yes) USE_W4=1 ;;
        no) USE_W4=0 ;;
        *)
            if [ "$old_w4" = false ]; then USE_W4=0
            elif [ -z "$old_w4" ] && [ ${#SIDE_KEYS[@]} -gt 0 ] && [ "$side_there" = 0 ]; then
                # the number: src/kern/prod/README.md "W4 defaults" (2026-12-09, A B B A, on the laptop): one request
                # 154.5 -> 186.0 tok/s (+20 %), four at once 350 -> 394 (+13 %)
                if ! ask "Download the dense W4 side file ($(gb "$side_bytes"))? Writing is 13-20 % faster with it (measured 2026-12-09); without it the dense matrices run in 8-bit and long prompts read without the prompt options, more slowly." 1; then USE_W4=0; fi
            fi ;;
    esac
    if [ "$USE_W4" = 0 ]; then
        local K_DIR=() K_NAME=() K_SIZE=() K_SHA=() K_KIND=() K_REPO=() K_COMMIT=() K_PATH=()
        for i in "${!F_NAME[@]}"; do
            if [ "${F_DIR[$i]}" = "$W4_DIR" ]; then continue; fi
            K_DIR+=("${F_DIR[$i]}"); K_NAME+=("${F_NAME[$i]}"); K_SIZE+=("${F_SIZE[$i]}"); K_SHA+=("${F_SHA[$i]}")
            K_KIND+=("${F_KIND[$i]}"); K_REPO+=("${F_REPO[$i]}"); K_COMMIT+=("${F_COMMIT[$i]}"); K_PATH+=("${F_PATH[$i]}")
        done
        F_DIR=("${K_DIR[@]}"); F_NAME=("${K_NAME[@]}"); F_SIZE=("${K_SIZE[@]}"); F_SHA=("${K_SHA[@]}")
        F_KIND=("${K_KIND[@]}"); F_REPO=("${K_REPO[@]}"); F_COMMIT=("${K_COMMIT[@]}"); F_PATH=("${K_PATH[@]}")
    fi
    local TOTAL_BYTES=0
    for i in "${!F_NAME[@]}"; do TOTAL_BYTES=$((TOTAL_BYTES + F_SIZE[i])); done
    if [ -n "$VERSION" ]; then say "Version $VERSION, into $TARGET"; else say "Into $TARGET"; fi
    if [ "$(id -u)" = 0 ]; then note 'You run the installer as root: it installs for the user root. Run it without sudo to install for yourself.'; fi

    # Model files in --source, by file name (links are followed: a Hugging Face cache holds links to its blobs)
    if [ -n "$SOURCE" ]; then
        if [ ! -d "$SOURCE" ]; then die "--source: no folder $SOURCE"; fi
        SOURCE=$(folder "$SOURCE")
        say "Looking for the model files under $SOURCE ..."
        local -A wanted=()
        for i in "${!F_NAME[@]}"; do wanted[${F_NAME[$i]}]=1; done
        local sz p name
        while IFS=$'\t' read -r -d '' sz p; do
            name=${p##*/}
            if [ -z "${wanted[$name]:-}" ]; then continue; fi
            if [[ $p == "$TARGET"/* ]]; then continue; fi
            if [ -n "$MODEL_FOLDER" ] && [ "${p%/*}" = "$MODEL_FOLDER" ]; then continue; fi
            SRC_CANDS[$name]+="$sz"$'\t'"$p"$'\n'
        done < <(find -L "$SOURCE" -type f -printf '%s\t%p\0' 2> /dev/null || true)
    fi

    # ---- Checks of this machine (nothing is written before they pass) --------------------------------------------
    say ''
    title 'Checking this machine'
    local wsl=0
    if [ -e /proc/sys/fs/binfmt_misc/WSLInterop ] || grep -qi microsoft /proc/version 2> /dev/null; then wsl=1; fi

    local arch
    arch=$(uname -m)
    if [ "$arch" = aarch64 ]; then check ok 'Arm Linux' "$arch"
    else check fail 'Arm Linux' "$arch" 'Nibbler for Linux runs on the NVIDIA DGX Spark (aarch64, the GB10 chip). There is no build for other processors.'; fi

    # The GPU and its driver, from nvidia-smi. On the DGX Spark it reports no memory size (the memory is the
    # system's), so only the name, the compute capability and the versions are read.
    local smi rows line gpu_name='' gpu_cap='' gpu_driver='' seen='' cuda='' n cap drv
    # The driver must know the CUDA version the program was built with (package.json; 13.0 today, which DGX OS 7's
    # stock driver 580 runs)
    local want_cuda=''
    if [ -f "$HERE/package.json" ]; then want_cuda=$(py pkg "$HERE/package.json" cuda); fi
    want_cuda=${want_cuda:-13.0}
    # The server refuses to start on a driver for an older CUDA (src/gpu/device.cpp), so that is a failed check.
    # CUDA 13.0 comes with driver branch 580, what DGX OS 7 ships; a build made with CUDA 13.5 needs R620, which the
    # DGX Dashboard does not offer (issue #5: 0.4.5 was such a build).
    local want_branch="for CUDA $want_cuda or newer"
    local driver_old_fix="Install an NVIDIA driver for CUDA $want_cuda or newer and restart. nvidia-smi shows the driver's CUDA version. Under WSL the driver is the Windows one."
    case $want_cuda in
        13.0)
            want_branch='580 or newer (CUDA 13.0)'
            driver_old_fix="Install the NVIDIA driver 580 or newer (CUDA 13.0) and restart. DGX OS 7 already ships it: no manual driver upgrade is needed there. Under WSL the driver is the Windows one." ;;
        13.5)
            want_branch='R620 or newer (CUDA 13.5)'
            driver_old_fix="Install the NVIDIA driver R620 or newer (CUDA 13.5) and restart. This package was built with CUDA 13.5; DGX OS 7 ships driver 580 (CUDA 13.0), and R620 comes from NVIDIA's CUDA apt repository (nvidia-driver-620-open). Under WSL the driver is the Windows one." ;;
    esac
    local driver_fix="nvidia-smi must work. $driver_old_fix"
    smi=$(command -v nvidia-smi || true)
    if [ -n "$smi" ]; then
        rows=$("$smi" --query-gpu=name,compute_cap,driver_version --format=csv,noheader,nounits 2> /dev/null || true)
        while IFS= read -r line; do
            if [[ $line =~ ^(.*),[[:space:]]*([^,]*),[[:space:]]*([^,]*)$ ]]; then
                n=$(trim "${BASH_REMATCH[1]}"); cap=$(trim "${BASH_REMATCH[2]}"); drv=$(trim "${BASH_REMATCH[3]}")
                seen+="${seen:+; }$n ($cap)"
                if [ -z "$gpu_name" ] && [ "$cap" = 12.1 ]; then gpu_name=$n; gpu_cap=$cap; gpu_driver=$drv; fi
            fi
        done <<< "$rows"
        cuda=$("$smi" 2> /dev/null | sed -n 's/.*CUDA\( UMD\)\{0,1\} Version: *\([0-9][0-9.]*\).*/\2/p' | head -n 1 || true)
    fi
    if [ -z "$smi" ]; then
        check fail 'NVIDIA GPU' 'nvidia-smi not found' "$driver_fix"
    elif [ -z "$gpu_name" ]; then
        check fail 'NVIDIA GPU' "${seen:+found: }${seen:-nvidia-smi lists no GPU}" 'Nibbler needs the GB10 or N1X GPU (compute capability 12.1): the NVIDIA DGX Spark.'
    else
        check ok 'NVIDIA GPU' "$gpu_name, compute capability $gpu_cap"
        local driver_text="$gpu_driver${cuda:+, CUDA $cuda}"
        if [ -n "$MIN_DRIVER" ] && ! version_ge "$gpu_driver" "$MIN_DRIVER"; then
            check fail 'NVIDIA driver' "$driver_text (needs $MIN_DRIVER or newer)" "$driver_fix"
        elif [ -z "$cuda" ]; then
            check warn 'NVIDIA driver' "$driver_text; nvidia-smi does not say which CUDA version it supports (Nibbler is built with CUDA $want_cuda)" "If Nibbler does not start: $driver_old_fix"
        elif ! version_ge "$cuda" "$want_cuda"; then
            check fail 'NVIDIA driver' "$driver_text; Nibbler is built with CUDA $want_cuda and needs the NVIDIA driver $want_branch" "$driver_old_fix"
        else
            check ok 'NVIDIA driver' "$driver_text (Nibbler is built with CUDA $want_cuda)"
        fi
        # libcuda.so.1 is the driver's library the program loads at start
        local ldconfig
        ldconfig=$(command -v ldconfig || true)
        if [ -z "$ldconfig" ] && [ -x /sbin/ldconfig ]; then ldconfig=/sbin/ldconfig; fi
        if [ -n "$ldconfig" ] && ! "$ldconfig" -p 2> /dev/null | grep -q 'libcuda\.so\.1'; then
            check fail 'CUDA driver library' 'libcuda.so.1 is not among the system'"'"'s libraries' "It is part of NVIDIA's driver packages. $driver_fix"
        fi
    fi

    # The program's own needs: the C library's version (package.json says which) and its shared libraries
    local need_glibc='' have_glibc=''
    if [ -f "$HERE/package.json" ]; then need_glibc=$(py pkg "$HERE/package.json" glibc); fi
    if [ -n "$need_glibc" ]; then
        have_glibc=$(getconf GNU_LIBC_VERSION 2> /dev/null | awk '{ print $2 }' || true)
        if [ -n "$have_glibc" ] && version_ge "$have_glibc" "$need_glibc"; then check ok 'C library' "glibc $have_glibc (needs $need_glibc or newer)"
        else check fail 'C library' "glibc ${have_glibc:-not found} (needs $need_glibc or newer)" 'This Nibbler was built for DGX OS 7 / Ubuntu 24.04 or newer. Update the system, or build Nibbler from source on this machine (docs/linux.md).'; fi
    fi
    local lacking=''
    if [ "$arch" = aarch64 ] && command -v ldd > /dev/null 2>&1; then
        lacking=$(ldd "$HERE/bin/nibbler" 2>&1 | grep 'not found' | sed 's/^[[:space:]]*//' | tr '\n' ';' || true)
    fi
    if [ -n "$lacking" ]; then
        check fail 'Libraries' "nibbler needs: ${lacking%;}" 'libcurl comes with curl: sudo apt install libcurl4t64 (Ubuntu 24.04, DGX OS 7). Everything else it needs is part of the base system.'
    fi

    # Memory: one pool for Linux and the GPU. MemTotal is a few GB less than the modules (firmware and the kernel
    # keep some), so the limit only tells the 128 GB machine from smaller ones.
    local mem_total mem_avail running
    mem_total=$(($(awk '/^MemTotal:/ { print $2 }' /proc/meminfo) * 1024))
    mem_avail=$(($(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo) * 1024))
    local mem_note='Linux and the GPU share it: there is no GPU memory share to set'
    if [ "$wsl" = 1 ]; then mem_note='WSL: this is what Windows gives Linux; the GPU share is set in Windows (NVIDIA app)'; fi
    if [ "$mem_total" -ge "$(to_bytes "$MIN_RAM_GB")" ]; then
        check ok 'Memory' "$(gb "$mem_total") (needs $MIN_RAM_GB GB); $mem_note"
    else
        check fail 'Memory' "$(gb "$mem_total") (needs $MIN_RAM_GB GB); $mem_note" "Nibbler needs a machine with 128 GB of memory (the DGX Spark); this one has $(gb "$mem_total")."
    fi
    # What is free now: a warning, since programs can be stopped after the install. A running Nibbler holds that
    # memory itself, so the number would be wrong; the server checks again at every start.
    running=$(nibbler_pids | head -n 1 || true)
    if [ -n "$running" ]; then
        check ok 'Memory free now' "not checked while Nibbler runs (PID $running): it holds part of that memory; the server checks it at every start"
    elif [ "$mem_avail" -ge $((NEED_NOW_GIB * GIB)) ]; then
        check ok 'Memory free now' "$(gb "$mem_avail") available (a start takes about $NEED_NOW_GIB GB)"
    else
        check warn 'Memory free now' "$(gb "$mem_avail") available; a start takes about $NEED_NOW_GIB GB (the model on the GPU and the server's pinned memory come out of the same memory)" 'Before you start Nibbler, stop programs that hold memory, other model servers above all. start-nibbler.sh --plan says whether a start fits.'
    fi

    # Free disk space on the target's file system, minus what is already there (or will be a hard link). A model
    # folder on another file system takes the checkpoint's bytes, and is checked for what it still has to hold.
    local present=0 cp_elsewhere=0 cp_total=0 cp_missing=0 dest have part_size cand linkable
    if [ -n "$MODEL_FOLDER" ] && [ "$(fs_id "$MODEL_FOLDER")" != "$(fs_id "$TARGET")" ]; then cp_elsewhere=1; fi
    for i in "${!F_NAME[@]}"; do
        dest=$(model_path "$i"); have=0
        if [ -f "$dest" ] && [ "$(stat -L -c %s -- "$dest")" = "${F_SIZE[$i]}" ]; then
            have=${F_SIZE[$i]}
        else
            linkable=0
            if [ "$LINK" = 1 ]; then
                while IFS= read -r cand; do
                    if [ -n "$cand" ] && [ "$(stat -L -c %d -- "$cand")" = "$(fs_id "$dest")" ]; then linkable=1; fi
                done < <(candidates "$i")
            fi
            if [ "$linkable" = 1 ]; then
                have=${F_SIZE[$i]}
            elif [ -f "$dest.part" ]; then
                part_size=$(stat -c %s -- "$dest.part")
                have=$((part_size < F_SIZE[i] ? part_size : F_SIZE[i]))
            fi
        fi
        if [ "$cp_elsewhere" = 1 ] && [ "${F_DIR[$i]}" = "$CP_DIR" ]; then
            cp_total=$((cp_total + F_SIZE[i])); cp_missing=$((cp_missing + F_SIZE[i] - have))
        else
            present=$((present + have))
        fi
    done
    local need_bytes free
    need_bytes=$(($(to_bytes "$MIN_DISK_GB") - cp_total - present))
    if [ "$need_bytes" -lt 0 ]; then need_bytes=0; fi
    if [ "$cp_elsewhere" = 1 ]; then
        free=$(free_bytes "$MODEL_FOLDER")
        if [ -z "$free" ]; then
            check fail 'Free disk space (model folder)' "the file system of $MODEL_FOLDER cannot be read" 'Connect the drive, or give another folder: install.sh --model-dir <folder>'
        elif [ "$free" -ge "$cp_missing" ]; then
            check ok 'Free disk space (model folder)' "$(gb "$free") free (needs $(gb "$cp_missing") for the checkpoint in $MODEL_FOLDER)"
        else
            check fail 'Free disk space (model folder)' "$(gb "$free") free (needs $(gb "$cp_missing") for the checkpoint in $MODEL_FOLDER)" "Free $(gb $((cp_missing - free))) there, or give another folder: install.sh --model-dir <folder>"
        fi
    fi
    free=$(free_bytes "$TARGET")
    if [ -z "$free" ]; then
        check ok 'Free disk space' "could not read the free space of $TARGET"
    elif [ "$free" -ge "$need_bytes" ]; then
        check ok 'Free disk space' "$(gb "$free") free (needs $(gb "$need_bytes"); $(gb "$present") of model files already there)"
    else
        check fail 'Free disk space' "$(gb "$free") free (needs $(gb "$need_bytes"); $(gb "$present") of model files already there)" "Free $(gb $((need_bytes - free))), or install to another disk (install.sh --target <folder>), or keep the checkpoint on one (install.sh --model-dir <folder>)"
    fi

    if [ "$FAILED" -gt 0 ]; then
        if [ "$FORCE" = 0 ]; then die "$FAILED check(s) failed; nothing was changed. (--force installs anyway.)"; fi
        note "$FAILED check(s) failed; going on because of --force."
    fi
    if [ "$WARNED" -gt 0 ]; then note 'The install goes on; Nibbler may not start until the warning above is fixed (the installer checks again at the end).'; fi

    # ---- The program ---------------------------------------------------------------------------------------------
    say ''
    title 'Program'
    # A running server keeps the program file it was started from (the new one is renamed over it), so the files can
    # be replaced under it; it runs the old version until it is started again. But not when the model's folder
    # changes: the files it was started on are about to be removed.
    local pids
    pids=$(pids_of_install "$EXE" | tr '\n' ' ')
    pids=${pids% }
    if [ -n "$pids" ] && [ "$MODEL_FOLDER_CHANGED" = 1 ]; then
        die "Nibbler is running from $TARGET (PID $pids). Stop it first ($TARGET/stop-nibbler.sh): the model's folder changes."
    fi
    mkdir -p -- "$TARGET/bin" "$MODELS_DIR" || die "Could not make $TARGET."
    local copied=0 keep
    for x in "$HERE"/bin/*; do
        if [ -f "$x" ]; then copy_program_file "$x" "$TARGET/bin/$(basename "$x")" 755; copied=$((copied + 1)); fi
    done
    # bin/ holds this version's files only
    for x in "$TARGET"/bin/*; do
        if [ -f "$x" ] && [ ! -e "$HERE/bin/$(basename "$x")" ]; then
            rm -f -- "$x"
            say "  removed  bin/$(basename "$x") (not part of this version)"
        fi
    done
    for t in "${REQUIRED[@]}" "${OPTIONAL[@]}"; do
        if [ ! -f "$HERE/$t" ]; then continue; fi
        keep=644
        case $t in *.sh) keep=755 ;; esac
        copy_program_file "$HERE/$t" "$TARGET/$t" "$keep"
        copied=$((copied + 1))
    done
    say "  $copied files in $TARGET"
    if [ -n "$pids" ]; then note "  Nibbler is running (PID $pids) and goes on with the version it was started from: stop and start it to run this one."; fi

    # settings.json: the server's settings for start-nibbler.sh, the same keys as on Windows; a rerun keeps what is
    # there and adds what is missing
    local s_state s_port s_ctx s_slots s_listen s_key
    IFS=$'\x1f' read -r s_state s_port s_ctx s_slots s_listen s_key < <(py settings_write "$TARGET/settings.json" "$PORT" "$MODEL_FOLDER" "$USE_W4") ||
        die "Could not write $TARGET/settings.json."
    if [ "$s_state" = bad ]; then note '  settings.json was not valid JSON (kept as settings.json.bad); writing the defaults'; fi
    if [ "$s_key" = key ]; then s_key=', with an API key'; else s_key=''; fi
    say "  settings.json: port $s_port, context $s_ctx, $s_slots slots, listening on $s_listen$s_key"

    # ---- The model files -----------------------------------------------------------------------------------------
    say ''
    title "Model files (${#F_NAME[@]} files, $(gb "$TOTAL_BYTES"))"
    if [ -n "$CHOICE_ID" ]; then say "  checkpoint $CHOICE_NAME ($CHOICE_REPO)"; fi
    if [ -n "$MODEL_FOLDER" ]; then say "  model folder $MODEL_FOLDER: the checkpoint's files are kept there (settings.json \"modelDir\"; --no-model-dir for the install folder)"; fi
    if [ "$USE_W4" = 0 ] && [ ${#SIDE_KEYS[@]} -gt 0 ]; then say '  without the dense W4 side file (settings.json "w4": false; the server starts with --no-w4): writing is about 13-20 % slower and long prompts read more slowly; install.sh --w4 fetches it'; fi
    CACHE_FILE=$MODELS_DIR/.verified.json
    cache_load
    local BAD=() KEPT=0 GOT=0 key sha size got ncand name d
    for i in "${!F_NAME[@]}"; do
        key=${F_DIR[$i]}/${F_NAME[$i]}; sha=${F_SHA[$i]}; size=${F_SIZE[$i]}
        dest=$(model_path "$i")
        mkdir -p -- "$(dirname "$dest")"
        if [ -e "$dest" ] || [ -L "$dest" ]; then
            have=$(stat -L -c %s -- "$dest" 2> /dev/null || echo -1)
            if [ "$have" = "$size" ]; then
                if [ "$VERIFY" = 0 ] && is_cached "$key" "$dest" "$sha"; then
                    good "  ok       $key (checked before)"; KEPT=$((KEPT + 1)); continue
                fi
                if [ "$size" -ge $((GIB / 4)) ]; then say "  checking $key ($(gb "$size")) ..."; fi
                if [ "$(sha_of "$dest")" = "$sha" ]; then
                    set_cached "$key" "$dest" "$sha"; good "  ok       $key"; KEPT=$((KEPT + 1)); continue
                fi
                note "  replace  $key (sha256 differs from this version's file)"
            else
                note "  replace  $key ($have bytes, this version's file has $size)"
            fi
            rm -f -- "$dest"
            drop_cached "$key"
        fi
        got=0; ncand=0
        while IFS= read -r cand; do
            if [ -z "$cand" ]; then continue; fi
            ncand=$((ncand + 1))
            if from_file "$cand" "$dest" "$sha" "$key"; then got=1; break; fi
        done < <(candidates "$i")
        if [ "$got" = 0 ]; then
            if [ "${F_KIND[$i]}" != url ]; then
                bad "  MISSING  $key: not in this package's models folder${SOURCE:+ nor under --source}"
            else
                if [ -n "$SOURCE" ]; then
                    if [ "$ncand" -gt 0 ]; then note "  note     $key: no good copy under --source; downloading it"
                    else note "  note     $key: not under --source; downloading it"; fi
                fi
                if from_web "$i" "$dest" "$sha" "$key"; then got=1; fi
            fi
        fi
        if [ "$got" = 1 ]; then set_cached "$key" "$dest" "$sha"; GOT=$((GOT + 1)); else BAD+=("$key"); fi
        cache_save
    done
    # The server loads every *.safetensors in these folders: anything else there (an older version's file, the other
    # checkpoint's shards) must go, but only once every file of this one is in place, so a failed download or switch
    # leaves the files that worked.
    # With a model folder the checkpoint's copy in the install folder is no longer read: every checkpoint's files
    # there and any other *.safetensors go. The files of a model folder that is given up stay.
    if [ -n "$MODEL_FOLDER" ] && [ ${#BAD[@]} -eq 0 ] && [ -d "$OWN_CP_DIR" ]; then
        local gone=0 gone_bytes=0 is_cp
        for x in "$OWN_CP_DIR"/* "$OWN_CP_DIR"/.[!.]*; do
            if [ ! -f "$x" ] && [ ! -L "$x" ]; then continue; fi
            base=$(basename "$x"); base=${base%.part}; is_cp=0
            case $base in *.safetensors) is_cp=1 ;; esac
            for name in "${CP_NAMES[@]}"; do
                if [ "$name" = "$base" ]; then is_cp=1; fi
            done
            if [ "$is_cp" = 1 ]; then
                gone_bytes=$((gone_bytes + $(stat -c %s -- "$x" 2> /dev/null || echo 0)))
                rm -f -- "$x"; gone=$((gone + 1))
            fi
        done
        rmdir -- "$OWN_CP_DIR" 2> /dev/null || true
        if [ "$gone" -gt 0 ]; then note "  removed  the copy in $OWN_CP_DIR ($gone files, $(gb "$gone_bytes")): the checkpoint is read from $MODEL_FOLDER"; fi
    fi
    local -A known=()
    for i in "${!F_NAME[@]}"; do known[${F_DIR[$i]}/${F_NAME[$i]}]=1; done
    # a side file that is off stays checked in the cache: turning it on again needs no new hash
    for key in "${SIDE_KEYS[@]}"; do known[$key]=1; done
    if [ ${#BAD[@]} -eq 0 ]; then
        local -A dirs=()
        for i in "${!F_NAME[@]}"; do
            if [ -n "$MODEL_FOLDER" ] && [ "${F_DIR[$i]}" = "$CP_DIR" ]; then continue; fi
            dirs[${F_DIR[$i]}]=1
        done
        for d in "${!dirs[@]}"; do
            for x in "$MODELS_DIR/$d"/*.safetensors "$MODELS_DIR/$d"/*.safetensors.part; do
                if [ ! -f "$x" ] && [ ! -L "$x" ]; then continue; fi
                base=$(basename "$x")
                if [ -z "${known[$d/$base]:-}" ] && [ -z "${known[$d/${base%.part}]:-}" ]; then
                    rm -f -- "$x"
                    note "  removed  $d/$base (not part of this version; the server would load it)"
                fi
            done
        done
        for key in "${!CACHE_SHA[@]}"; do
            if [ -z "${known[$key]:-}" ]; then drop_cached "$key"; fi
        done
    fi
    cache_save

    # ---- The service ---------------------------------------------------------------------------------------------
    # A systemd user service, nibbler.service: start-nibbler.sh --service and stop-nibbler.sh use it, and enabled it
    # starts Nibbler with the user's session. Only a unit that starts this installation counts as its own; one of
    # another installation is replaced only when the user says yes or gives --autostart. A rerun keeps what was
    # chosen before.
    say ''
    title 'Service'
    local unit_dir=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
    local unit=$unit_dir/nibbler.service start_word autostart_on=0
    start_word=$(unit_word "$TARGET/start-nibbler.sh")
    if ! command -v systemctl > /dev/null 2>&1; then
        say '  no systemd on this machine: no service. Start Nibbler with start-nibbler.sh.'
    else
        local reachable=0 mine=0 had=0 want=0 other=''
        if systemd_user; then reachable=1; fi
        if [ -f "$unit" ]; then
            if grep -qF -- "ExecStart=$start_word" "$unit"; then mine=1; else other=$(sed -n 's/^ExecStart=//p' "$unit" | head -n 1); fi
        fi
        if [ "$mine" = 1 ] && [ "$reachable" = 1 ] && [ "$(systemctl --user is-enabled nibbler.service 2> /dev/null || true)" = enabled ]; then had=1; fi
        case $AUTOSTART in
            yes) want=1 ;;
            no) want=0 ;;
            *) if ask '  Start Nibbler by itself with your user session (a systemd user service)? It then keeps the model in memory until you stop it.' "$had"; then want=1; fi ;;
        esac
        if [ -n "$other" ] && [ "$want" = 0 ]; then
            note "  $unit starts another installation ($other); left as it is. start-nibbler.sh --service will not work here; --autostart makes the service this installation's."
        else
            mkdir -p -- "$unit_dir"
            cat > "$unit.new" <<UNIT
# nibbler.service - the Nibbler server as a service of this user. Written by Nibbler's install.sh, and written again
# when the installer runs again: put changes of your own in a drop-in (systemctl --user edit nibbler.service).
[Unit]
Description=Nibbler server (Qwen4-35B-A3B, 4-bit NVFP4)
Documentation=https://github.com/HelgeMagnusKeck/Nibbler
# at most 5 starts in 5 minutes: a server that keeps crashing is left stopped
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=exec
# start-nibbler.sh reads settings.json and replaces itself with bin/nibbler, so the server is the service's main
# process: systemd's stop signal (SIGTERM) reaches it directly, and its output is in the journal.
ExecStart=$start_word
KillSignal=SIGTERM
TimeoutStopSec=30
# A crash is followed by a new start; an error at start (exit 1: a missing model file, too little memory, the port
# in use) or a wrong option (exit 2) is not, it would only fail again.
Restart=on-failure
RestartSec=10
RestartPreventExitStatus=1 2

[Install]
WantedBy=default.target
UNIT
            mv -f -- "$unit.new" "$unit"
            say "  $unit"
            if [ "$reachable" = 1 ]; then
                systemctl --user daemon-reload || true
                if [ "$want" = 1 ]; then
                    if systemctl --user enable nibbler.service > /dev/null 2>&1; then autostart_on=1; say '  enabled: Nibbler starts with your user session'
                    else note '  systemctl --user enable nibbler.service failed; run it yourself to start Nibbler with your session'; fi
                else
                    if [ "$had" = 1 ]; then
                        systemctl --user disable nibbler.service > /dev/null 2>&1 || true
                        say '  disabled: Nibbler no longer starts with your user session'
                    fi
                    say '  not enabled: start it with start-nibbler.sh --service (in the background) or start-nibbler.sh (in this terminal)'
                fi
            else
                note '  Your systemd user session cannot be reached from this shell (systemctl --user), so the service was not'
                note '  enabled or disabled. From a normal login: systemctl --user daemon-reload'
                if [ "$want" = 1 ]; then note '  and: systemctl --user enable nibbler.service'; fi
            fi
            if [ "$autostart_on" = 1 ]; then
                # Lingering decides when a user's services run; the installer only says so, it does not change it
                local linger me
                me=$(id -un)
                linger=$(loginctl show-user "$me" -p Linger --value 2> /dev/null || true)
                if [ "$linger" = yes ]; then
                    say "  Lingering is on for $me: your services start when the machine starts and keep running after you log out."
                else
                    say '  It starts when you log in, and stops when your last session ends (an SSH session too).'
                    say '  For a machine nobody logs in to, lingering makes systemd start your services when the machine starts'
                    say '  and keep them running after you log out:  sudo loginctl enable-linger $USER'
                    say '  The installer does not change that setting.'
                fi
            fi
        fi
    fi

    # ---- Memory: the server's own plan ---------------------------------------------------------------------------
    # The installed nibbler --plan with the settings (through start-nibbler.sh, which builds the server's command
    # line): no GPU work, it reads the model files' headers. Not while a Nibbler runs: it holds that memory itself.
    local memory_warn=0
    if [ ${#BAD[@]} -eq 0 ]; then
        say ''
        title 'Memory'
        running=$(nibbler_pids | head -n 1 || true)
        if [ -n "$running" ]; then
            good "  [ok]   not checked while Nibbler runs (PID $running); the server checks it at every start"
        else
            local plan_out plan_code=0 verdict text fix
            plan_out=$(timeout 60 "$TARGET/start-nibbler.sh" --plan 2>&1) || plan_code=$?
            IFS=$'\x1f' read -r verdict text fix < <(printf '%s\n' "$plan_out" | py plan "$plan_code") || verdict=none
            case $verdict in
                ok) good "  [ok]   nibbler --plan: $text" ;;
                warn) note "  [warn] nibbler --plan: $text"; note "         fix: ${fix:-see the message of start-nibbler.sh --plan}"; memory_warn=1 ;;
                *) say "  note   not checked: nibbler --plan: ${text:-no answer}" ;;
            esac
        fi
    fi

    # ---- Done ----------------------------------------------------------------------------------------------------
    say ''
    if [ ${#BAD[@]} -gt 0 ]; then
        local list="${BAD[*]}"
        bad "${#BAD[@]} model file(s) are missing or wrong: ${list// /, }"
        note 'Run the installer again to retry: finished files are kept, and downloads resume.'
        if [ "$MODEL_FOLDER_CHANGED" = 1 ] && [ -n "$MODEL_FOLDER" ]; then note "The model folder $MODEL_FOLDER is kept in settings.json; the copy in the install folder was not removed."; fi
        exit 1
    fi
    good "Nibbler is installed in $TARGET ($KEPT model files kept, $GOT fetched)."
    if [ -n "$MODEL_FOLDER" ]; then good "The checkpoint is read from $MODEL_FOLDER."; fi
    say "Start it: $TARGET/start-nibbler.sh (in this terminal) or $TARGET/start-nibbler.sh --service (in the background). Dashboard: http://$(local_host "$s_listen"):$s_port/"
    case $s_listen in
        0.0.0.0 | ::)
            local lan
            lan=$(lan_url_host)
            if [ -n "$lan" ]; then say "From other machines: http://$lan:$s_port/"; fi ;;
    esac
    case $s_listen in
        '' | localhost | ::1 | 127.*) ;;
        *) if [ -z "$s_key" ]; then note 'No API key is set: anyone on your network can use this server. Set "apiKey" in settings.json.'; fi ;;
    esac
    if [ "$autostart_on" = 1 ]; then say 'It also starts by itself with your user session.'; fi
    if [ "$memory_warn" = 1 ]; then note 'Before you start it: fix the memory warning above, or Nibbler may not start.'; fi
    exit 0
}

main "$@"
