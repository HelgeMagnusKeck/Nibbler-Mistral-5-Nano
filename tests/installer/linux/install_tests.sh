#!/bin/bash
# install_tests.sh - the Linux installer end to end: the real scripts of installer/linux install a stand-in package
# (a script as bin/nibbler, model files of a few KB) into folders under /tmp, start, stop and remove it. No GPU and
# no network: the downloads come from fake_hub.py on 127.0.0.1 (NIBBLER_HF_BASE), and nvidia-smi, systemctl,
# loginctl and hostname -I are stand-ins on the PATH, so no real service is touched. HOME is a folder of the test.
#   bash tests/installer/linux/install_tests.sh [--keep]      (--keep: leave the work folder for a look)
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
TESTS=$REPO/tests/installer/linux
KEEP=0
if [ "${1:-}" = --keep ]; then KEEP=1; fi
WORK=$(mktemp -d "${TMPDIR:-/tmp}/nibbler-install-XXXXXXXX")
CHECKS=0 FAILS=0 OUT='' CODE=0 HUB_PID='' HUB_LOG='' HUB_N=0 SERVER=''
CP=qwen4-nvfp4

cleanup() {
    if [ -n "$HUB_PID" ]; then kill "$HUB_PID" 2> /dev/null || true; fi
    if [ -n "$SERVER" ]; then kill -KILL "$SERVER" 2> /dev/null || true; fi
    if [ "$KEEP" = 1 ]; then echo "kept $WORK"; else rm -rf -- "$WORK"; fi
}
trap cleanup EXIT

expect() {   # what, a condition as bash code
    CHECKS=$((CHECKS + 1))
    if eval "$2"; then
        echo "  ok    $1"
    else
        FAILS=$((FAILS + 1))
        echo "  FAIL  $1"
        echo "        the script's output (exit $CODE):"
        printf '%s\n' "$OUT" | sed 's/^/        | /'
    fi
}
has() { [[ $1 == *"$2"* ]]; }
same() { cmp -s -- "$1" "$2"; }
run() { CODE=0; OUT=$("$@" 2>&1) || CODE=$?; }
body() { local i; for ((i = 0; i < $2; i++)); do printf '%s' "$1"; done; }
put() { mkdir -p -- "$(dirname "$1")"; cat > "$1"; }
spoil() { printf 'X' | dd of="$1" bs=1 seek=10 conv=notrunc status=none; }   # one byte changed, the size kept
setting() { python3 -I -c 'import json, sys; v = json.load(open(sys.argv[1])).get(sys.argv[2]); print("" if v is None else v)' "$1/settings.json" "$2"; }
own_files() { find "$1/models/$CP" -maxdepth 1 -type f 2> /dev/null | wc -l; }
free_port() { python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
stop_hub() {
    if [ -n "$HUB_PID" ]; then kill "$HUB_PID" 2> /dev/null || true; wait "$HUB_PID" 2> /dev/null || true; HUB_PID=''; fi
    export NIBBLER_HF_BASE=http://127.0.0.1:9   # nothing listens there: a download that is tried fails at once
}
start_hub() {   # root, then fake_hub.py's options
    local root=$1 port_file
    shift
    stop_hub
    HUB_N=$((HUB_N + 1)); HUB_LOG=$WORK/hub-$HUB_N.log; port_file=$WORK/hub-$HUB_N.port
    : > "$HUB_LOG"
    python3 -I "$TESTS/fake_hub.py" "$root" "$HUB_LOG" "$port_file" "$@" &
    HUB_PID=$!
    for _ in $(seq 100); do
        if [ -f "$port_file" ]; then break; fi
        sleep 0.05
    done
    NIBBLER_HF_BASE=http://127.0.0.1:$(cat "$port_file")
    export NIBBLER_HF_BASE
}
# A PATH without the given programs: a folder of links to every other program of PATH (the first of a name wins, as
# PATH has it), for a machine that lacks a package (procps: pgrep, pidof, ps, free)
path_without() {
    local dir=$WORK/path-without-${1:-none} d f n skip t
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        local IFS=:
        for d in $PATH; do
            case $d in /mnt/[a-z]/*) continue ;; esac   # WSL's Windows folders: thousands of .exe through 9P, 17 s
            for f in "$d"/*; do
                n=${f##*/}; skip=0
                for t in "$@"; do if [ "$n" = "$t" ]; then skip=1; fi; done
                if [ "$skip" = 0 ] && [ -x "$f" ] && [ ! -e "$dir/$n" ]; then ln -s "$f" "$dir/$n"; fi
            done
        done
    fi
    printf '%s' "$dir"
}
NO_PROCPS=''   # path_without procps' programs, made when J starts
wait_health() {   # port, the address (127.0.0.1); 0 when the server answers within 10 s
    for _ in $(seq 100); do
        if curl -fsS -m 2 -o /dev/null "http://${2:-127.0.0.1}:$1/health" 2> /dev/null; then return 0; fi
        sleep 0.1
    done
    return 1
}

echo "the Linux installer, bash $BASH_VERSION, $(uname -m)"

# ---- Stand-ins on the PATH, and a HOME of the test's own --------------------------------------------------------------
export HOME=$WORK/home
unset XDG_CONFIG_HOME XDG_DATA_HOME
mkdir -p "$HOME" "$WORK/fakebin"
export FAKE_LOG=$WORK/systemctl.log
: > "$FAKE_LOG"
UNIT=$HOME/.config/systemd/user/nibbler.service
cat > "$WORK/fakebin/nvidia-smi" <<'EOF'
#!/bin/bash
# a GPU as nvidia-smi names one (DGX OS 7's stock driver 580, CUDA 13.0); FAKE_GPU, FAKE_DRIVER and FAKE_CUDA for
# another machine
drv=${FAKE_DRIVER:-580.95.05}
case "$*" in
    *--query-gpu=*) echo "${FAKE_GPU:-NVIDIA GB10, 12.1, $drv}" ;;
    *) echo "| NVIDIA-SMI $drv    Driver Version: $drv    CUDA Version: ${FAKE_CUDA:-13.0}     |" ;;
esac
EOF
cat > "$WORK/fakebin/systemctl" <<'EOF'
#!/bin/bash
# writes down what it is asked and keeps "enabled" as systemd does, as a link in default.target.wants
echo "$*" >> "$FAKE_LOG"
wants=$HOME/.config/systemd/user/default.target.wants
case "$*" in
    '--user is-enabled nibbler.service') if [ -e "$wants/nibbler.service" ]; then echo enabled; else echo disabled; exit 1; fi ;;
    '--user enable nibbler.service') mkdir -p "$wants"; ln -sf ../nibbler.service "$wants/nibbler.service" ;;
    '--user disable nibbler.service' | '--user disable --now nibbler.service') rm -f "$wants/nibbler.service" ;;
    '--user show nibbler.service -p MainPID --value') echo 0 ;;
    # with FAKE_SERVICE (a start script) "start" runs it in the background as systemd would, its PID in
    # FAKE_SERVICE_PID; the service is active while that process lives
    '--user start nibbler.service')
        if [ -n "${FAKE_SERVICE:-}" ]; then
            setsid "$FAKE_SERVICE" > "$FAKE_SERVICE_PID.out" 2>&1 < /dev/null &
            echo $! > "$FAKE_SERVICE_PID"
        fi ;;
    '--user is-active nibbler.service')
        if [ -n "${FAKE_SERVICE_PID:-}" ] && kill -0 "$(cat "$FAKE_SERVICE_PID" 2> /dev/null)" 2> /dev/null; then echo active; exit 0; fi
        echo inactive; exit 3 ;;
esac
exit 0
EOF
cat > "$WORK/fakebin/loginctl" <<'EOF'
#!/bin/bash
echo "${FAKE_LINGER:-no}"
EOF
cat > "$WORK/fakebin/hostname" <<'EOF'
#!/bin/bash
# this machine's addresses as "hostname -I" lists them (documentation addresses, an IPv6 one first); else the real one
if [ "$*" = -I ]; then echo "${FAKE_IPS:-2001:db8::7 192.0.2.7 }"; exit 0; fi
exec /bin/hostname "$@"
EOF
chmod +x "$WORK/fakebin"/*
export PATH=$WORK/fakebin:$PATH
# The system's programs without ss, as in a container without iproute2: PATH=$NOSS for the cases that need it
mkdir -p "$WORK/noss"
for f in /usr/bin/* /usr/sbin/*; do
    if [ "${f##*/}" != ss ] && [ ! -e "$WORK/noss/${f##*/}" ]; then ln -s "$f" "$WORK/noss/${f##*/}"; fi
done
NOSS=$WORK/fakebin:$WORK/noss

# ---- Model files of a few KB, as the hub has them ----------------------------------------------------------------------
HUB=$WORK/hub
body 'drafter config ' 3 | put "$HUB/example/drafter/config.json"
body 'drafter weights ' 400 | put "$HUB/example/drafter/model.safetensors"
body 'side file ' 300 | put "$HUB/example/side/dense-nvfp4.safetensors"
body 'tokenizer ' 50 | put "$HUB/example/nvidia/tiktoken.model"          # the same file in both checkpoints
body 'nvidia config ' 5 | put "$HUB/example/nvidia/config.json"
body 'nvidia shard ' 900 | put "$HUB/example/nvidia/model-00001-of-00001.safetensors"
# RadixArk's checkpoint, which earlier versions installed and this one no longer offers (not on the hub: its files as
# an earlier installation left them); told by its shards' names
OLD=$WORK/radixark
body 'tokenizer ' 50 | put "$OLD/tiktoken.model"
body 'radixark config ' 6 | put "$OLD/config.json"
body 'radixark shard one ' 500 | put "$OLD/model-00001-of-00011.safetensors"
body 'radixark shard two ' 500 | put "$OLD/model-00002-of-00011.safetensors"
NV=$HUB/example/nvidia
SHARD=model-00001-of-00001.safetensors

# ---- The package: the repository's scripts, a stand-in program, a manifest of the files above --------------------------
PKG=$WORK/package
mkdir -p "$PKG/bin"
cp "$REPO"/installer/linux/{install.sh,uninstall.sh,start-nibbler.sh,stop-nibbler.sh,INSTALL.txt} "$PKG/"
cp "$REPO/installer/THIRD-PARTY-NOTICES.md" "$REPO/LICENSE" "$PKG/"
echo '{"name": "Nibbler", "version": "0.0.0", "commit": "test", "glibc": "2.17", "cuda": "13.0", "bin": ["nibbler"]}' > "$PKG/package.json"
python3 -I - "$HUB" > "$PKG/models.json" <<'EOF'
import hashlib, json, os, sys
hub = sys.argv[1]
def entry(folder, repo, name):
    data = open(os.path.join(hub, 'example', repo, name), 'rb').read()
    return {'dir': folder, 'name': name, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
            'source': {'repo': 'example/' + repo, 'commit': '0000000', 'path': name}}
cp = 'qwen4-nvfp4'
others = [entry('dflash2', 'drafter', 'config.json'), entry('dflash2', 'drafter', 'model.safetensors'),
          entry('w4', 'side', 'dense-nvfp4.safetensors')]
nvidia = [entry(cp, 'nvidia', n) for n in ('config.json', 'tiktoken.model', 'model-00001-of-00001.safetensors')]
# as installer/models.json: NVIDIA's checkpoint in "files" and as the one choice
json.dump({'format': 1, 'files': nvidia + others, 'checkpoints': {'dir': cp, 'default': 'nvidia', 'choices': [
    {'id': 'nvidia', 'name': 'NVIDIA', 'repo': 'example/nvidia', 'detail': '', 'files': nvidia}]}}, sys.stdout, indent=1)
EOF
# bin/nibbler: answers --plan, else serves /health and /slots on --host and --port until SIGTERM, which it says and
# obeys; with --api-key, /slots wants the key as the real server does. A file "held" in the install folder ("<bytes>
# <seconds>") makes it hold that much memory, name it as pinned memory in /health as the real server does, and keep
# it for that many seconds after its end (in a child), as a DGX Spark has been seen to give a GPU program's memory back
cat > "$PKG/bin/nibbler" <<'EOF'
#!/usr/bin/python3
import http.server, json, os, signal, sys, time
args = sys.argv[1:]
if '--plan' in args:
    print(json.dumps({'format': 1, 'ok': True, 'need': {'device': 27 * 2**30, 'pinned': 22.75 * 2**30}, 'plan': {'kvGib': 4.0}}))
    sys.exit(0)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
busy = os.path.join(root, 'busy')
hold, late = None, 0
if os.path.exists(os.path.join(root, 'held')):
    n, late = (int(x) for x in open(os.path.join(root, 'held')).read().split())
    hold = b'\x01' * n   # written, so resident
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == '/health' and hold is not None: data = json.dumps({'status': 'ok', 'memory': {'device': 0, 'pinned': len(hold)}}).encode()
        elif self.path == '/health': data = b'{"status":"ok"}'
        elif self.path == '/slots' and '--api-key' in args and self.headers.get('Authorization') != 'Bearer ' + args[args.index('--api-key') + 1]:
            self.send_response(401); self.send_header('Content-Length', '0'); self.end_headers(); return
        elif self.path == '/slots':
            data = json.dumps([{'id': 0, 'is_processing': os.path.exists(busy), 'state': 'decode', 'generated': 12},
                               {'id': 1, 'is_processing': False, 'state': 'idle', 'generated': 0}]).encode()
        else: data = b'{}'
        self.send_response(200); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
def stop(signum, frame):
    print('nibbler: stopping (signal %d)' % signum, flush=True)
    if hold is not None and late > 0 and os.fork() == 0:   # the child: the memory, without the port, a while longer
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        httpd.socket.close()
        with open(os.path.join(root, 'held.pid'), 'w') as f: f.write(str(os.getpid()))
        time.sleep(late)
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
print('nibbler: stand-in, NIBBLER_PROMPT_K8=%s, arguments: %s' % (os.environ.get('NIBBLER_PROMPT_K8'), ' '.join(args)), flush=True)
httpd = http.server.HTTPServer((args[args.index('--host') + 1], int(args[args.index('--port') + 1])), Handler)
httpd.serve_forever()
EOF
chmod +x "$PKG/bin/nibbler"

install() {   # target, then install.sh's options
    local target=$1
    shift
    run bash "$PKG/install.sh" --target "$target" --unattended --force --min-disk-gb 0.001 --min-ram-gb 1 "$@"
}
A="$WORK/install a"   # a space in the path: the scripts and the service file must quote it
Q="'"                 # start-nibbler.sh --print-only puts such a path in single quotes

# ---- A: the checks of the machine ---------------------------------------------------------------------------------------
echo 'A: the checks of the machine'
stop_hub
FAKE_GPU='NVIDIA GeForce RTX 5090, 12.0, 580.95.05' run bash "$PKG/install.sh" --target "$A" --unattended --min-disk-gb 0.001 --min-ram-gb 1
expect 'another GPU than the GB10 or N1X stops the install' '[ "$CODE" = 1 ] && has "$OUT" "[FAIL] NVIDIA GPU: found: NVIDIA GeForce RTX 5090 (12.0)"'
expect 'and nothing was written' 'has "$OUT" "nothing was changed" && [ ! -e "$A" ]'
FAKE_DRIVER=575.57.08 FAKE_CUDA=12.9 run bash "$PKG/install.sh" --target "$A" --unattended --min-disk-gb 0.001 --min-ram-gb 1
expect 'a driver for an older CUDA than the build'"'"'s 13.0 stops it too; the line names 580' '[ "$CODE" = 1 ] && has "$OUT" "[FAIL] NVIDIA driver: 575.57.08, CUDA 12.9; Nibbler is built with CUDA 13.0 and needs the NVIDIA driver 580 or newer (CUDA 13.0)" && has "$OUT" "DGX OS 7 already ships it" && [ ! -e "$A" ]'
# a package built with CUDA 13.5 (CUDA_DIR) needs R620: the stock driver 580 fails its check
PKG135=$WORK/package-cuda135
cp -r "$PKG" "$PKG135"
sed 's/"cuda": "13.0"/"cuda": "13.5"/' "$PKG/package.json" > "$PKG135/package.json"
run bash "$PKG135/install.sh" --target "$A" --unattended --min-disk-gb 0.001 --min-ram-gb 1
expect 'a build made with CUDA 13.5 fails on driver 580 and names R620' '[ "$CODE" = 1 ] && has "$OUT" "[FAIL] NVIDIA driver: 580.95.05, CUDA 13.0; Nibbler is built with CUDA 13.5 and needs the NVIDIA driver R620 or newer (CUDA 13.5)" && has "$OUT" "nvidia-driver-620-open" && [ ! -e "$A" ]'
run bash "$PKG/install.sh" --target "$A" --unattended --min-disk-gb 0.001 --min-ram-gb 100000
expect 'too little memory stops it; the line says where the GPU'"'"'s memory comes from' '[ "$CODE" = 1 ] && has "$OUT" "[FAIL] Memory:" && { has "$OUT" "no GPU memory share to set" || has "$OUT" "WSL:"; }'
expect 'DGX OS 7'"'"'s stock driver 580 (CUDA 13.0) passes the driver check of a CUDA 13.0 build' 'has "$OUT" "[ok]   NVIDIA driver: 580.95.05, CUDA 13.0 (Nibbler is built with CUDA 13.0)"'
run bash "$PKG/install.sh" --target "$A" --unattended --min-ram-gb 1 --min-disk-gb 100000000
expect 'too little disk space stops it' '[ "$CODE" = 1 ] && has "$OUT" "[FAIL] Free disk space:" && has "$OUT" "--target <folder>"'
PATH=$NOSS run bash "$PKG/install.sh" --target "$A" --unattended --min-disk-gb 0.001 --min-ram-gb 1
expect 'without ss the install stops and names its package, iproute2' '[ ! -e "$WORK/noss/ss" ] && [ "$CODE" = 1 ] && has "$OUT" "The installer needs ss; nothing was changed" && has "$OUT" "sudo apt install iproute2" && [ ! -e "$A" ]'
run bash "$PKG/install.sh" --help
expect '--help prints the options' '[ "$CODE" = 0 ] && has "$OUT" "--model-dir" && has "$OUT" "NIBBLER_HF_BASE"'

# ---- B: a first install from the hub, with a download that breaks off ----------------------------------------------------
echo 'B: a first install; the download of the shard breaks off after 1000 bytes'
start_hub "$HUB" --cut "example/nvidia/$SHARD:1000"
FAKE_DRIVER=575.57.08 FAKE_CUDA=12.9 install "$A"
expect 'the installer ends with 1 and names the file' '[ "$CODE" = 1 ] && has "$OUT" "1 model file(s) are missing or wrong: $CP/$SHARD"'
expect 'it says how to go on' 'has "$OUT" "curl stopped (exit 18) with 1000 of 11700 bytes; run the installer again to resume"'
expect 'the part that came is kept' '[ "$(stat -c %s "$A/models/$CP/$SHARD.part")" = 1000 ] && [ ! -e "$A/models/$CP/$SHARD" ]'
expect 'the other files are in place' 'same "$A/models/dflash2/model.safetensors" "$HUB/example/drafter/model.safetensors" && same "$A/models/$CP/tiktoken.model" "$NV/tiktoken.model"'
expect 'the checks name the GPU; an older CUDA fails the driver check, and --force goes on' 'has "$OUT" "[ok]   NVIDIA GPU: NVIDIA GB10, compute capability 12.1" && has "$OUT" "[FAIL] NVIDIA driver: 575.57.08, CUDA 12.9" && has "$OUT" "going on because of --force"'
expect 'the checkpoint is NVIDIA'"'"'s, its repository named' 'has "$OUT" "checkpoint NVIDIA (example/nvidia)"'
install "$A"
expect 'the next run ends with 0' '[ "$CODE" = 0 ] && has "$OUT" "5 model files kept, 1 fetched"'
expect 'it went on where the download stopped (a range request)' 'has "$OUT" "resume   $CP/$SHARD" && grep -q "GET /cdn/example/nvidia/$SHARD range=bytes=1000-" "$HUB_LOG"'
expect 'the shard is whole and no .part is left' 'same "$A/models/$CP/$SHARD" "$NV/$SHARD" && [ ! -e "$A/models/$CP/$SHARD.part" ]'
expect 'the redirect of the hub was followed' 'grep -q "GET /example/nvidia/resolve/0000000/$SHARD" "$HUB_LOG"'
# a Nibbler outside this test (a developer's server in WSL) makes install.sh skip its plan, as it should
OTHER_NIBBLER=$(for d in /proc/[0-9]*; do if [ "$(cat "$d/comm" 2> /dev/null || true)" = nibbler ]; then echo "${d#/proc/}"; fi; done | head -n 1 || true)
if [ -n "$OTHER_NIBBLER" ]; then
    expect 'a Nibbler outside the test runs (PID '"$OTHER_NIBBLER"'): the plan is not asked' 'has "$OUT" "[ok]   not checked while Nibbler runs (PID $OTHER_NIBBLER)"'
else
    expect 'the installed program'"'"'s --plan is asked at the end' 'has "$OUT" "[ok]   nibbler --plan: the server would start; it takes 27.0 GB of GPU memory and 22.8 GB of pinned memory (a 4.0 GB conversation cache)"'
fi
expect 'the program and the scripts are in place and can be run' '[ -x "$A/bin/nibbler" ] && [ -x "$A/start-nibbler.sh" ] && [ -x "$A/stop-nibbler.sh" ] && [ -x "$A/uninstall.sh" ] && [ -f "$A/models.json" ] && [ -f "$A/LICENSE" ]'
expect 'the last lines name the dashboard on this machine, and nothing else for a server on the loopback' 'has "$OUT" "Dashboard: http://127.0.0.1:8085/" && ! has "$OUT" "From other machines" && ! has "$OUT" "No API key is set"'
expect 'settings.json holds the defaults, the keys Windows has' '[ "$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])) == {\"port\": 8085, \"ctx\": 196608, \"slots\": 8, \"listen\": \"127.0.0.1\", \"apiKey\": \"\", \"w4\": True})" "$A/settings.json")" = True ]'

# ---- C: a rerun keeps what is right ---------------------------------------------------------------------------------------
echo 'C: a rerun, with no hub to reach'
stop_hub
install "$A"
expect 'every file is kept, none fetched' '[ "$CODE" = 0 ] && has "$OUT" "6 model files kept, 0 fetched"'
expect 'and none is hashed again' 'has "$OUT" "ok       $CP/$SHARD (checked before)" && has "$OUT" "ok       w4/dense-nvfp4.safetensors (checked before)"'

# ---- D: files with a wrong sha256 -------------------------------------------------------------------------------------------
echo 'D: wrong files'
start_hub "$HUB"
spoil "$A/models/$CP/$SHARD"
install "$A"
expect 'a changed file is found (same size, another sha256) and fetched again' '[ "$CODE" = 0 ] && has "$OUT" "replace  $CP/$SHARD (sha256 differs" && has "$OUT" "fetched  $CP/$SHARD" && same "$A/models/$CP/$SHARD" "$NV/$SHARD"'
cp -p "$A/models/w4/dense-nvfp4.safetensors" "$WORK/stamp"
spoil "$A/models/w4/dense-nvfp4.safetensors"
touch -r "$WORK/stamp" "$A/models/w4/dense-nvfp4.safetensors"
install "$A"
expect 'a file changed under its old time stamp is trusted by a plain rerun' '[ "$CODE" = 0 ] && has "$OUT" "ok       w4/dense-nvfp4.safetensors (checked before)"'
install "$A" --verify
expect '--verify hashes it again and replaces it' '[ "$CODE" = 0 ] && has "$OUT" "replace  w4/dense-nvfp4.safetensors" && same "$A/models/w4/dense-nvfp4.safetensors" "$HUB/example/side/dense-nvfp4.safetensors"'
cp -r "$HUB" "$WORK/hub-wrong"
spoil "$WORK/hub-wrong/example/drafter/model.safetensors"
start_hub "$WORK/hub-wrong"
rm "$A/models/dflash2/model.safetensors"
install "$A"
expect 'a download with the wrong sha256 is refused and deleted' '[ "$CODE" = 1 ] && has "$OUT" "BAD      dflash2/model.safetensors: the download has sha256" && [ ! -e "$A/models/dflash2/model.safetensors" ] && [ ! -e "$A/models/dflash2/model.safetensors.part" ]'

# ---- E: a server without byte ranges ----------------------------------------------------------------------------------------
echo 'E: a partial download and a server that cannot continue it'
head -c 500 "$HUB/example/drafter/model.safetensors" > "$A/models/dflash2/model.safetensors.part"
start_hub "$HUB" --no-ranges
install "$A"
expect 'the download starts again from the first byte' '[ "$CODE" = 0 ] && has "$OUT" "does not continue the partial download" && same "$A/models/dflash2/model.safetensors" "$HUB/example/drafter/model.safetensors"'

# ---- F: model files from a folder ---------------------------------------------------------------------------------------------
echo 'F: --source'
stop_hub
SRC=$WORK/source
mkdir -p "$SRC/deep/nvidia" "$SRC/blobs" "$SRC/snapshots/side"
cp "$NV"/* "$SRC/deep/nvidia/"
cp "$HUB"/example/drafter/* "$SRC/"
cp "$HUB/example/side/dense-nvfp4.safetensors" "$SRC/blobs/0123abcd"                 # as a Hugging Face cache keeps it:
ln -s ../../blobs/0123abcd "$SRC/snapshots/side/dense-nvfp4.safetensors"            # the name is a link to a blob
F=$WORK/install-f
install "$F" --source "$SRC"
expect 'every file comes from the folder, none from the hub' '[ "$CODE" = 0 ] && has "$OUT" "0 model files kept, 6 fetched" && ! has "$OUT" "download"'
expect 'copied, found by name in subfolders and behind a link' 'has "$OUT" "copied   $CP/$SHARD" && same "$F/models/w4/dense-nvfp4.safetensors" "$HUB/example/side/dense-nvfp4.safetensors" && [ ! -L "$F/models/w4/dense-nvfp4.safetensors" ]'
L=$WORK/install-l
install "$L" --source "$SRC" --link
expect '--link makes hard links on the same file system' '[ "$CODE" = 0 ] && has "$OUT" "linked   $CP/$SHARD" && [ "$L/models/$CP/$SHARD" -ef "$SRC/deep/nvidia/$SHARD" ] && [ "$L/models/w4/dense-nvfp4.safetensors" -ef "$SRC/blobs/0123abcd" ]'
start_hub "$HUB"
SRC2=$WORK/source-wrong
mkdir -p "$SRC2"
cp "$NV"/* "$HUB/example/drafter/model.safetensors" "$HUB/example/side/dense-nvfp4.safetensors" "$SRC2/"
spoil "$SRC2/dense-nvfp4.safetensors"
W=$WORK/install-w
install "$W" --source "$SRC2"
expect 'a wrong copy in the folder is skipped and the file downloaded; so is one the folder lacks' '[ "$CODE" = 0 ] && has "$OUT" "skip     $SRC2/dense-nvfp4.safetensors (sha256 differs)" && has "$OUT" "w4/dense-nvfp4.safetensors: no good copy under --source; downloading it" && has "$OUT" "dflash2/config.json: not under --source; downloading it" && same "$W/models/w4/dense-nvfp4.safetensors" "$HUB/example/side/dense-nvfp4.safetensors"'

# ---- G: the checkpoint in a folder of the user's own ---------------------------------------------------------------------------
echo 'G: --model-dir'
stop_hub
MINE="$WORK/My models/nvidia"
mkdir -p "$MINE"
cp "$NV"/* "$MINE/"
echo readme > "$MINE/README.md"
STAMP=$(stat -c %.9Y "$MINE/$SHARD")
M=$WORK/install-m
install "$M" --model-dir "$MINE" --source "$SRC"
expect 'the installer ends with 0 and takes the checkpoint the folder holds' '[ "$CODE" = 0 ] && has "$OUT" "checkpoint NVIDIA (example/nvidia)"'
expect 'settings.json names the folder ("modelDir")' '[ "$(setting "$M" modelDir)" = "$MINE" ]'
expect 'no copy of the checkpoint in the install folder' '[ "$(own_files "$M")" = 0 ]'
expect 'the folder'"'"'s shard is as it was, and its other file too' 'same "$MINE/$SHARD" "$NV/$SHARD" && [ "$(stat -c %.9Y "$MINE/$SHARD")" = "$STAMP" ] && [ -f "$MINE/README.md" ]'
expect 'the drafter and the side file are in the install folder' 'same "$M/models/dflash2/model.safetensors" "$HUB/example/drafter/model.safetensors" && same "$M/models/w4/dense-nvfp4.safetensors" "$HUB/example/side/dense-nvfp4.safetensors"'
expect 'the checked-files cache holds the folder'"'"'s shard under its usual key' '[ "$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][\"mtime\"])" "$M/models/.verified.json" "$CP/$SHARD")" = "$STAMP" ]'
expect 'the last lines say where the checkpoint is read from' 'has "$OUT" "The checkpoint is read from $MINE."'
run bash "$M/start-nibbler.sh" --print-only
expect 'start-nibbler.sh starts the server with --models and --model-dir' '[ "$CODE" = 0 ] && has "$OUT" "--models $M/models --model-dir $Q$MINE$Q"'
run bash "$M/start-nibbler.sh" --print-only --fake
expect 'the fake engine reads its tokenizer from the model folder too' '[ "$CODE" = 0 ] && has "$OUT" "nibbler --fake " && has "$OUT" "--model-dir $Q$MINE$Q" && ! has "$OUT" "--models"'
install "$M"
expect 'a rerun keeps the folder and hashes nothing again' '[ "$CODE" = 0 ] && has "$OUT" "6 model files kept, 0 fetched" && has "$OUT" "ok       $CP/$SHARD (checked before)" && [ "$(setting "$M" modelDir)" = "$MINE" ]'
N=$WORK/install-n
install "$N" --source "$SRC"
expect 'an installation with its own copy' '[ "$CODE" = 0 ] && [ "$(own_files "$N")" = 3 ] && [ -z "$(setting "$N" modelDir)" ]'
install "$N" --model-dir "$MINE"
expect 'goes over to the folder: nothing copied, its own copy removed' '[ "$CODE" = 0 ] && ! has "$OUT" "copied   $CP/" && has "$OUT" "removed  the copy in" && [ "$(own_files "$N")" = 0 ] && [ "$(setting "$N" modelDir)" = "$MINE" ]'
EMPTY=$WORK/elsewhere/qwen
install "$N" --model-dir "$EMPTY"
expect 'another, empty folder gets the checkpoint from the old one, which keeps its files' '[ "$CODE" = 0 ] && [ "$(setting "$N" modelDir)" = "$EMPTY" ] && same "$EMPTY/$SHARD" "$NV/$SHARD" && same "$EMPTY/config.json" "$NV/config.json" && ! has "$OUT" "download" && same "$MINE/$SHARD" "$NV/$SHARD"'
start_hub "$HUB"
DOWN=$WORK/downloads/qwen
D=$WORK/install-d
install "$D" --model-dir "$DOWN"
expect 'missing files are downloaded into the model folder' '[ "$CODE" = 0 ] && has "$OUT" "fetched  $CP/$SHARD" && same "$DOWN/$SHARD" "$NV/$SHARD" && [ "$(own_files "$D")" = 0 ] && ! ls "$DOWN"/*.part > /dev/null 2>&1'
stop_hub
FOREIGN=$WORK/foreign
mkdir -p "$FOREIGN"
cp "$NV"/* "$FOREIGN/"
body 'another model ' 20 > "$FOREIGN/another-model.safetensors"
BEFORE=$(cat "$M/settings.json")
install "$M" --model-dir "$FOREIGN"
expect 'a folder with another *.safetensors is refused, the file named' '[ "$CODE" = 1 ] && has "$OUT" "another-model.safetensors" && has "$OUT" "the server would load them too"'
expect 'and nothing was changed' '[ "$(cat "$M/settings.json")" = "$BEFORE" ] && [ -f "$FOREIGN/another-model.safetensors" ]'
OLDMINE=$WORK/mine-radixark
mkdir -p "$OLDMINE"
cp "$OLD"/* "$OLDMINE/"
install "$M" --model-dir "$OLDMINE"
expect 'a folder with RadixArk'"'"'s checkpoint is refused, and says why' '[ "$CODE" = 1 ] && has "$OUT" "holds RadixArk${Q}s checkpoint" && has "$OUT" "no longer supports" && has "$OUT" "Nothing was changed"'
expect 'and nothing was changed: settings.json and that folder are as they were' '[ "$(cat "$M/settings.json")" = "$BEFORE" ] && [ "$(ls -A "$OLDMINE" | wc -l)" = 4 ] && same "$OLDMINE/model-00001-of-00011.safetensors" "$OLD/model-00001-of-00011.safetensors"'
install "$M" --model-dir "$M/models/dflash2"
expect 'a folder inside the install folder is refused' '[ "$CODE" = 1 ] && has "$OUT" "inside the install folder"'
install "$M" --model-dir "$MINE" --no-model-dir
expect '--model-dir with --no-model-dir is refused' '[ "$CODE" = 1 ] && has "$OUT" "give one of them"'
mv "$MINE" "$MINE-away"
install "$M"
expect 'a model folder that is gone stops the installer, which says how to go on' '[ "$CODE" = 1 ] && has "$OUT" "was not found; nothing was changed" && has "$OUT" "--no-model-dir"'
run bash "$M/start-nibbler.sh" --print-only
expect 'and start-nibbler.sh says so instead of starting a server without a model' '[ "$CODE" = 1 ] && has "$OUT" "The model folder $MINE was not found"'
mv "$MINE-away" "$MINE"
install "$M" --no-model-dir
expect '--no-model-dir puts the checkpoint back, taken from the folder, which keeps its files' '[ "$CODE" = 0 ] && [ -z "$(setting "$M" modelDir)" ] && [ "$(own_files "$M")" = 3 ] && same "$M/models/$CP/$SHARD" "$NV/$SHARD" && ! has "$OUT" "download" && same "$MINE/$SHARD" "$NV/$SHARD" && [ -f "$MINE/README.md" ]'
run bash "$M/start-nibbler.sh" --print-only
expect 'start-nibbler.sh then starts the server without --model-dir' '[ "$CODE" = 0 ] && ! has "$OUT" "--model-dir"'
# an installation with RadixArk's checkpoint, from an earlier version: NVIDIA's takes its place (--unattended: yes)
R=$WORK/install-r
mkdir -p "$R/models/$CP"
cp "$OLD"/* "$R/models/$CP/"
install "$R" --source "$SRC"
expect 'RadixArk'"'"'s checkpoint in the install folder: the installer says it is no longer supported' '[ "$CODE" = 0 ] && has "$OUT" "RadixArk${Q}s checkpoint in $R/models/$CP" && has "$OUT" "is no longer supported"'
expect 'NVIDIA'"'"'s checkpoint is in its place, RadixArk'"'"'s shards are removed' '[ "$(own_files "$R")" = 3 ] && same "$R/models/$CP/$SHARD" "$NV/$SHARD" && same "$R/models/$CP/config.json" "$NV/config.json" && has "$OUT" "removed  $CP/model-00001-of-00011.safetensors" && [ ! -e "$R/models/$CP/model-00002-of-00011.safetensors" ]'
install "$R"
expect 'a rerun says nothing of it and keeps every file' '[ "$CODE" = 0 ] && ! has "$OUT" "RadixArk" && has "$OUT" "6 model files kept, 0 fetched"'

# ---- H: settings.json and the server's command line --------------------------------------------------------------------------
echo 'H: settings.json'
run bash "$A/start-nibbler.sh" --print-only
expect 'the defaults as the server'"'"'s command line' '[ "$CODE" = 0 ] && [ "$OUT" = "nibbler --port 8085 --ctx 196608 --slots 8 --host 127.0.0.1 --models $Q$A/models$Q" ]'
install "$A" --port 9000
run bash "$A/start-nibbler.sh" --print-only -- --kv8
expect '--port is kept in settings.json; options after -- go to the server' '[ "$(setting "$A" port)" = 9000 ] && [ "$OUT" = "nibbler --port 9000 --ctx 196608 --slots 8 --host 127.0.0.1 --models $Q$A/models$Q --kv8" ]'
cat > "$A/settings.json" <<'EOF'
{"port": 8123, "ctx": 524288, "slots": 4, "listen": "0.0.0.0", "apiKey": "se cret", "kvGib": 12.5, "promptK8": "off",
 "alias": "my model", "images": false, "imageMaxPixels": 1048576, "imageCacheMib": 64, "imageFetch": false,
 "thinkingLoop": 0, "answerRoom": -1, "lateSystemAsUser": true, "allowedHosts": ["spark.local", "*"],
 "trustedOrigins": ["http://a"], "buildInfo": "x y", "promptChunk": 16384, "kv8": true, "promptR16": true,
 "promptHc2": true, "promptGdnc": true, "promptK4x2": false, "promptA16": true, "promptK8Min": 0, "copyWide": 128,
 "snapStride": 8192, "promptSliceMs": 600, "hostCacheGib": 8, "qsaKey16": true, "tablesGpu": true, "snapshots": 8, "w4File": "/nowhere/dense.safetensors"}
EOF
run bash "$A/start-nibbler.sh" --print-only
WANT="nibbler --port 8123 --ctx 524288 --slots 4 --host 0.0.0.0 --api-key 'se cret' --kv-gib 12.5 --prompt-chunk 16384 --kv8 --prompt-r16 --prompt-hc2 --prompt-gdnc --no-prompt-k4x2 --prompt-a16 --copy-wide 128 --snap-stride 8192 --prompt-slice-ms 600 --qsa-key16 --tables-gpu --snapshots 8 --prompt-k8-min 0 --host-cache-gib 8 --models '$A/models' --alias 'my model' --no-vision --image-max-pixels 1048576 --image-cache-mib 64 --no-image-fetch --thinking-loop 0 --answer-room -1 --late-system-as-user --allowed-host spark.local --allowed-host '*' --trusted-origin http://a --build-info 'x y'"
expect 'every key of settings.json becomes the option start-nibbler.ps1 gives it, in its order' '[ "$CODE" = 0 ] && [ "$(printf "%s\n" "$OUT" | tail -n 1)" = "$WANT" ]'
expect 'a W4 file that does not exist is a note, not an option' 'has "$OUT" "the W4 file /nowhere/dense.safetensors does not exist" && ! has "$OUT" "--w4-file"'
SAVED=$(cat "$A/settings.json")
cat > "$A/settings.json" <<'EOF'
{"port": 8123, "promptR16": false, "promptHc2": false, "promptGdnc": false, "promptA16": false, "qsaKey16": false,
 "copyWide": 0, "snapStride": 0}
EOF
run bash "$A/start-nibbler.sh" --print-only
expect 'false and 0 turn off the options that are on by default (2026-12-20)' '[ "$CODE" = 0 ] && [ "$OUT" = "nibbler --port 8123 --ctx 196608 --slots 8 --host 127.0.0.1 --no-prompt-r16 --no-prompt-hc2 --no-prompt-gdnc --no-prompt-a16 --copy-wide 0 --snap-stride 0 --no-qsa-key16 --models $Q$A/models$Q" ]'
printf '%s\n' "$SAVED" > "$A/settings.json"
install "$A"
expect 'a rerun of the installer keeps the keys it does not know' '[ "$CODE" = 0 ] && [ "$(setting "$A" copyWide)" = 128 ] && [ "$(setting "$A" port)" = 8123 ] && has "$OUT" "settings.json: port 8123, context 524288, 4 slots, listening on 0.0.0.0, with an API key"'
expect 'listening on 0.0.0.0, the last lines also give the address for other machines (the first IPv4 address)' 'has "$OUT" "Dashboard: http://127.0.0.1:8123/" && has "$OUT" "From other machines: http://192.0.2.7:8123/" && ! has "$OUT" "No API key is set"'
python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1])); s["apiKey"] = ""; json.dump(s, open(sys.argv[1], "w"))' "$A/settings.json"
install "$A"
expect 'without an API key they remind of it' '[ "$CODE" = 0 ] && has "$OUT" "From other machines: http://192.0.2.7:8123/" && has "$OUT" "No API key is set: anyone on your network can use this server. Set \"apiKey\" in settings.json."'
echo '{"port": 80' > "$A/settings.json"
run bash "$A/start-nibbler.sh" --print-only
expect 'start-nibbler.sh refuses a settings.json that is not JSON' '[ "$CODE" = 1 ] && has "$OUT" "settings.json is not valid JSON"'
install "$A"
expect 'the installer keeps it as settings.json.bad and writes the defaults' '[ "$CODE" = 0 ] && has "$OUT" "kept as settings.json.bad" && [ "$(setting "$A" port)" = 8085 ] && [ "$(cat "$A/settings.json.bad")" = "{\"port\": 80" ]'

# ---- I: the systemd user service ---------------------------------------------------------------------------------------------
echo 'I: the service'
expect 'the service file is in the user'"'"'s systemd folder' '[ -f "$UNIT" ]'
expect 'it starts this installation'"'"'s start script, the path in quotes' 'grep -qxF "ExecStart=\"$A/start-nibbler.sh\"" "$UNIT"'
expect 'it stops with SIGTERM, restarts after a crash only, and belongs to default.target' 'grep -qx "KillSignal=SIGTERM" "$UNIT" && grep -qx "Restart=on-failure" "$UNIT" && grep -qx "RestartPreventExitStatus=1 2" "$UNIT" && grep -qx "WantedBy=default.target" "$UNIT"'
expect 'unattended, it is not enabled' '! grep -q -- "--user enable" "$FAKE_LOG" && has "$OUT" "not enabled: start it with start-nibbler.sh --service"'
if command -v systemd-analyze > /dev/null 2>&1; then
    run systemd-analyze --user verify "$UNIT"
    expect 'systemd-analyze verify accepts the file' '[ "$CODE" = 0 ] && ! has "$OUT" "nibbler.service:"'
else
    echo '  skip  systemd-analyze is not installed: the service file was not verified'
fi
install "$A" --autostart
expect '--autostart enables it' '[ "$CODE" = 0 ] && grep -qx -- "--user enable nibbler.service" "$FAKE_LOG" && grep -qx -- "--user daemon-reload" "$FAKE_LOG" && has "$OUT" "enabled: Nibbler starts with your user session"'
expect 'and says what lingering does and the command for it, without turning it on' 'has "$OUT" "sudo loginctl enable-linger \$USER" && has "$OUT" "The installer does not change that setting" && ! grep -q linger "$FAKE_LOG"'
FAKE_LINGER=yes install "$A"
expect 'a rerun keeps it enabled, and says so when lingering is on' '[ "$CODE" = 0 ] && has "$OUT" "enabled: Nibbler starts with your user session" && has "$OUT" "Lingering is on for"'
install "$A" --no-autostart
expect '--no-autostart disables it' '[ "$CODE" = 0 ] && grep -qx -- "--user disable nibbler.service" "$FAKE_LOG" && has "$OUT" "disabled: Nibbler no longer starts"'
install "$F"
expect 'another installation leaves the service file as it is' '[ "$CODE" = 0 ] && has "$OUT" "starts another installation" && grep -qxF "ExecStart=\"$A/start-nibbler.sh\"" "$UNIT"'
run bash "$F/start-nibbler.sh" --service
expect 'and its start-nibbler.sh --service says there is no service for it' '[ "$CODE" = 1 ] && has "$OUT" "There is no nibbler.service for this installation"'

# ---- J: start and stop ---------------------------------------------------------------------------------------------------------
echo 'J: start and stop'
PORT=$(free_port)
install "$A" --port "$PORT"
python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1])); s["promptK8"] = "off"; json.dump(s, open(sys.argv[1], "w"))' "$A/settings.json"
bash "$A/start-nibbler.sh" > "$WORK/server.out" 2>&1 &
SERVER=$!
READY=0
if wait_health "$PORT"; then READY=1; fi
OUT=$(cat "$WORK/server.out") CODE=0
expect 'start-nibbler.sh starts the server, which answers /health' '[ "$READY" = 1 ]'
expect 'the script became the server (one process: a signal reaches the server itself)' '[ "$(ps -o comm= -p "$SERVER" | tr -d " ")" = nibbler ]'
expect 'the server got the settings and the environment' 'has "$OUT" "--port $PORT --ctx 196608 --slots 8 --host 127.0.0.1 --models $A/models" && has "$OUT" "NIBBLER_PROMPT_K8=0"'
run bash "$A/start-nibbler.sh"
expect 'a second start says it is running already' '[ "$CODE" = 0 ] && has "$OUT" "Nibbler is already running on port $PORT (PID $SERVER)"'
PATH=$NOSS run bash "$A/start-nibbler.sh"
expect 'without ss, a start says it needs ss (iproute2) and does not guess' '[ "$CODE" = 1 ] && has "$OUT" "start-nibbler.sh needs ss to see whether Nibbler already runs on port $PORT (sudo apt install iproute2)." && ! has "$OUT" "already running"'
PATH=$NOSS run bash "$A/stop-nibbler.sh"
expect 'without ss, stop-nibbler.sh says it needs ss, not "not running", and the server runs on' '[ "$CODE" = 1 ] && has "$OUT" "stop-nibbler.sh needs ss to find the server on port $PORT (sudo apt install iproute2)." && ! has "$OUT" "not running" && kill -0 "$SERVER"'
# a machine without procps (no pgrep): install.sh still sees the running server (it reads /proc itself)
NO_PROCPS=$(path_without pgrep pidof ps free)
PATH=$NO_PROCPS install "$A" --port "$PORT"
expect 'without pgrep (procps), a rerun of install.sh sees the running server' '[ "$CODE" = 0 ] && [ ! -e "$NO_PROCPS/pgrep" ] && has "$OUT" "not checked while Nibbler runs (PID $SERVER)" && has "$OUT" "Nibbler is running (PID $SERVER) and goes on"'
touch "$A/busy"
run bash "$A/stop-nibbler.sh"
expect 'stop-nibbler.sh leaves a server that is working on a request' '[ "$CODE" = 1 ] && has "$OUT" "working on 1 request(s)" && has "$OUT" "slot 0: decode, 12 tokens written" && kill -0 "$SERVER"'
rm "$A/busy"
run bash "$A/stop-nibbler.sh"
SERVER_CODE=0
wait "$SERVER" || SERVER_CODE=$?
expect 'idle, it is stopped' '[ "$CODE" = 0 ] && has "$OUT" "Stopping Nibbler on port $PORT (PID $SERVER)" && has "$OUT" "Nibbler stopped; its memory is free." && has "$OUT" "Memory available now:"'
expect 'by SIGTERM, which the server obeyed (exit code 0)' '[ "$SERVER_CODE" = 0 ] && grep -q "nibbler: stopping (signal 15)" "$WORK/server.out"'
SERVER=''
run bash "$A/stop-nibbler.sh"
expect 'stopping again says it is not running' '[ "$CODE" = 0 ] && has "$OUT" "Nibbler is not running on port $PORT."'
run bash "$A/start-nibbler.sh" --plan
expect 'start-nibbler.sh --plan prints the server'"'"'s plan and starts nothing' '[ "$CODE" = 0 ] && has "$OUT" "\"ok\": true" && ! curl -fsS -m 1 -o /dev/null "http://127.0.0.1:$PORT/health" 2> /dev/null'

# the memory the server held: stop-nibbler.sh waits until MemAvailable has it back. The stand-in holds 2 GiB (the
# file "held"), names them in /health, and a child of it keeps them some seconds past its end
start_holding() {   # seconds the memory stays held after the end
    echo "$((2 << 30)) $1" > "$A/held"
    bash "$A/start-nibbler.sh" > "$WORK/server.out" 2>&1 &
    SERVER=$!
    wait_health "$PORT" || true
}
stop_timed() {   # stop-nibbler.sh's options; ELAPSED: its seconds
    local t0=$SECONDS
    run bash "$A/stop-nibbler.sh" "$@"
    ELAPSED=$((SECONDS - t0))
    wait "$SERVER" 2> /dev/null || true
    SERVER=''
}
held_gone() {   # waits (15 s at most) until the stand-in's child that keeps the memory has ended
    local p
    p=$(cat "$A/held.pid" 2> /dev/null || true)
    for _ in $(seq 150); do if [ -z "$p" ] || ! kill -0 "$p" 2> /dev/null; then break; fi; sleep 0.1; done
    rm -f "$A/held.pid"
}
start_holding 4
stop_timed
expect 'stop-nibbler.sh waits until the memory the server held is free again (2 GiB, 4 s after its end)' '[ "$CODE" = 0 ] && has "$OUT" "waiting up to 60 s for the memory it held (about 2.0 GB)" && has "$OUT" "Nibbler stopped; its memory is free." && has "$OUT" "GB came back" && [ "$ELAPSED" -ge 3 ] && [ "$ELAPSED" -lt 30 ]'
held_gone
start_holding 6
stop_timed --mem-wait 2
expect '--mem-wait 2: after 2 s it says that not all came back yet, and how to see what a start would get' '[ "$CODE" = 0 ] && has "$OUT" "of the about 2.0 GB it held came back within 2 s" && has "$OUT" "start-nibbler.sh --plan" && ! has "$OUT" "its memory is free" && [ "$ELAPSED" -lt 6 ]'
held_gone
start_holding 0
stop_timed
expect 'memory that is free at the end: it says so at once' '[ "$CODE" = 0 ] && has "$OUT" "Nibbler stopped; its memory is free." && [ "$ELAPSED" -lt 10 ]'
run bash "$A/stop-nibbler.sh" --mem-wait x
expect '--mem-wait wants a number of seconds' '[ "$CODE" = 2 ] && has "$OUT" "--mem-wait: x is not a number of seconds"'
rm -f "$A/held"

# a server on a specific address (127.0.0.2 stands for a LAN address) does not answer on 127.0.0.1: stop-nibbler.sh
# asks it where it listens
set_listen() { python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1])); s["listen"] = sys.argv[2]; json.dump(s, open(sys.argv[1], "w"))' "$A/settings.json" "$1"; }
set_listen 127.0.0.2
bash "$A/start-nibbler.sh" > "$WORK/server.out" 2>&1 &
SERVER=$!
READY=0
if wait_health "$PORT" 127.0.0.2; then READY=1; fi
expect 'listening on 127.0.0.2, the server answers there' '[ "$READY" = 1 ] && ! curl -fsS -m 1 -o /dev/null "http://127.0.0.1:$PORT/health" 2> /dev/null'
touch "$A/busy"
run bash "$A/stop-nibbler.sh"
expect 'stop-nibbler.sh asks /slots on 127.0.0.2 and leaves the busy server' '[ "$CODE" = 1 ] && has "$OUT" "working on 1 request(s)" && kill -0 "$SERVER"'
rm "$A/busy"
run bash "$A/stop-nibbler.sh"
SERVER_CODE=0
wait "$SERVER" || SERVER_CODE=$?
SERVER=''
expect 'idle, it is stopped' '[ "$CODE" = 0 ] && has "$OUT" "Nibbler stopped; its memory is free." && [ "$SERVER_CODE" = 0 ]'
set_listen 127.0.0.1

# --service: the readiness check asks the address the server listens on
service_start() {   # listen address, API key; starts through the stand-in systemctl, the server's PID in SERVER
    python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1])); s["listen"] = sys.argv[2]; s["apiKey"] = sys.argv[3]; json.dump(s, open(sys.argv[1], "w"))' "$A/settings.json" "$1" "$2"
    FAKE_SERVICE=$A/start-nibbler.sh FAKE_SERVICE_PID=$WORK/service.pid run bash "$A/start-nibbler.sh" --service
    SERVER=$(cat "$WORK/service.pid" 2> /dev/null || true)
}
service_stop() {   # the server of service_start, stopped by stop-nibbler.sh
    local saved_out=$OUT saved_code=$CODE
    bash "$A/stop-nibbler.sh" --force > /dev/null 2>&1 || true
    for _ in $(seq 50); do if ! kill -0 "$SERVER" 2> /dev/null; then break; fi; sleep 0.1; done
    SERVER='' OUT=$saved_out CODE=$saved_code
}
service_start 127.0.0.2 ''
expect '--service with a specific address (127.0.0.2) waits for the server there and finds it ready' '[ "$CODE" = 0 ] && has "$OUT" "Nibbler is ready on port $PORT after" && has "$OUT" "Dashboard: http://127.0.0.2:$PORT/" && ! has "$OUT" "From other machines"'
expect 'no API key reminder: 127.0.0.2 is on the loopback too' '! has "$OUT" "No API key is set"'
service_stop
service_start 0.0.0.0 'k'
expect '--service on 0.0.0.0 asks 127.0.0.1 and names the address for other machines; with a key, no reminder' '[ "$CODE" = 0 ] && has "$OUT" "Dashboard: http://127.0.0.1:$PORT/" && has "$OUT" "From other machines: http://192.0.2.7:$PORT/" && ! has "$OUT" "No API key is set"'
service_stop
FAKE_IPS='2001:db8::7' service_start 0.0.0.0 'k'
expect 'a machine with IPv6 addresses only gets the first in brackets' '[ "$CODE" = 0 ] && has "$OUT" "From other machines: http://[2001:db8::7]:$PORT/"'
service_stop

# ---- K: uninstall -------------------------------------------------------------------------------------------------------------
echo 'K: uninstall'
install "$A" --autostart
set_listen 127.0.0.2   # the busy check asks the server on the address it listens on, with the key "k" of above
touch "$A/busy"
bash "$A/start-nibbler.sh" > "$WORK/server.out" 2>&1 &
SERVER=$!
wait_health "$PORT" 127.0.0.2 || true
PATH=$NOSS run bash "$A/uninstall.sh" --unattended
expect 'without ss, uninstall.sh cannot see the requests: it says it needs ss and removes nothing' '[ "$CODE" = 1 ] && has "$OUT" "uninstall.sh needs ss to see whether Nibbler (PID $SERVER) is working on requests (sudo apt install iproute2)" && has "$OUT" "Nothing was removed" && [ -x "$A/bin/nibbler" ] && kill -0 "$SERVER"'
run bash "$A/uninstall.sh" --unattended
expect 'unattended, a busy server (on 127.0.0.2, with an API key) is left and nothing is removed' '[ "$CODE" = 1 ] && has "$OUT" "Nothing was removed" && [ -x "$A/bin/nibbler" ] && kill -0 "$SERVER"'
PATH=$NO_PROCPS run bash "$A/uninstall.sh" --unattended
expect 'without pgrep (procps) too: the busy server is found, nothing is removed' '[ ! -e "$NO_PROCPS/pgrep" ] && [ "$CODE" = 1 ] && has "$OUT" "Nothing was removed" && [ -x "$A/bin/nibbler" ] && kill -0 "$SERVER"'
: > "$FAKE_LOG"
run bash "$A/uninstall.sh" --unattended --force
# at most 10 s: an uninstall that did not find the server (the old pgrep fault) must fail here, not hang the test
for _ in $(seq 100); do if ! kill -0 "$SERVER" 2> /dev/null; then break; fi; sleep 0.1; done
kill -KILL "$SERVER" 2> /dev/null || true
SERVER_CODE=0
wait "$SERVER" || SERVER_CODE=$?
SERVER=''
rm "$A/busy"   # the test's own file: the uninstaller leaves what it did not put there
expect '--force stops it (SIGTERM) and removes the program' '[ "$CODE" = 0 ] && has "$OUT" "stopping Nibbler (PID" && [ "$SERVER_CODE" = 0 ] && [ ! -e "$A/bin" ] && [ ! -e "$A/settings.json" ] && [ ! -e "$A/start-nibbler.sh" ]'
expect 'the service is disabled and its file removed' 'grep -qx -- "--user disable --now nibbler.service" "$FAKE_LOG" && [ ! -e "$UNIT" ] && has "$OUT" "removed  $UNIT"'
expect 'the model files are kept by default' 'has "$OUT" "kept     the model files in $A/models" && same "$A/models/$CP/$SHARD" "$NV/$SHARD" && [ -f "$A/models/.verified.json" ]'
install "$A"
expect 'a new install takes them without a download' '[ "$CODE" = 0 ] && has "$OUT" "6 model files kept, 0 fetched" && has "$OUT" "ok       $CP/$SHARD (checked before)"'
run bash "$A/uninstall.sh" --target "$A" --unattended --remove-models
expect '--remove-models removes them and the folder' '[ "$CODE" = 0 ] && has "$OUT" "removed  the model files" && [ ! -e "$A" ] && has "$OUT" "Nibbler is removed."'
run bash "$N/uninstall.sh" --unattended --remove-models
expect 'a model folder of the user'"'"'s own is never touched' '[ "$CODE" = 0 ] && has "$OUT" "kept     the model folder $EMPTY" && same "$EMPTY/$SHARD" "$NV/$SHARD" && [ ! -e "$N" ]'
run bash "$D/uninstall.sh" --unattended --remove-models
expect 'nor is the one it downloaded into' '[ "$CODE" = 0 ] && same "$DOWN/$SHARD" "$NV/$SHARD" && [ ! -e "$D" ]'
# RadixArk's shards beside the checkpoint, as a switch to NVIDIA's that did not finish leaves them
cp "$OLD/model-00001-of-00011.safetensors" "$M/models/$CP/"
cp "$OLD/model-00002-of-00011.safetensors" "$M/models/$CP/model-00002-of-00011.safetensors.part"
run bash "$M/uninstall.sh" --unattended --remove-models
expect 'with the checkpoint in the install folder, every checkpoint file goes (RadixArk'"'"'s leftovers too)' '[ "$CODE" = 0 ] && [ ! -e "$M" ]'
run bash "$PKG/uninstall.sh" --target "$WORK/nothing" --unattended
expect 'a folder without an installation is refused' '[ "$CODE" = 1 ] && has "$OUT" "No Nibbler installation in $WORK/nothing"'

# ---- L: the dense W4 side file on or off (--w4 / --no-w4, settings.json "w4") -------------------------------------------
echo 'L: the dense W4 side file'
WF="$WORK/install w4"
start_hub "$HUB"
install "$WF" --no-w4
expect '--no-w4: the install ends with 0 and does not download the side file' '[ "$CODE" = 0 ] && [ ! -e "$WF/models/w4/dense-nvfp4.safetensors" ] && ! grep -q dense-nvfp4 "$HUB_LOG"'
expect 'settings.json says "w4": false' '[ "$(setting "$WF" w4)" = False ]'
expect 'the totals leave it out (5 files of 6), and the model files section says so' 'has "$OUT" "Model files (5 files" && has "$OUT" "0 model files kept, 5 fetched" && has "$OUT" "without the dense W4 side file"'
python3 -I -c 'import json, sys; p = sys.argv[1]; s = json.load(open(p)); s["w4File"] = sys.argv[2]; json.dump(s, open(p, "w"))' "$WF/settings.json" "$HUB/example/side/dense-nvfp4.safetensors"
run bash "$WF/start-nibbler.sh" --print-only
expect 'start-nibbler.sh passes --no-w4 and no --w4-file (even with w4File set to a file that is there)' '[ "$CODE" = 0 ] && has "$OUT" " --no-w4" && ! has "$OUT" "--w4-file"'
python3 -I -c 'import json, sys; p = sys.argv[1]; s = json.load(open(p)); s.pop("w4File"); json.dump(s, open(p, "w"))' "$WF/settings.json"
stop_hub
install "$WF"
expect 'a rerun keeps it off, nothing fetched' '[ "$CODE" = 0 ] && [ "$(setting "$WF" w4)" = False ] && has "$OUT" "5 model files kept, 0 fetched" && [ ! -e "$WF/models/w4/dense-nvfp4.safetensors" ]'
start_hub "$HUB"
install "$WF" --w4
expect '--w4 downloads it and writes "w4": true' '[ "$CODE" = 0 ] && has "$OUT" "fetched  w4/dense-nvfp4.safetensors" && same "$WF/models/w4/dense-nvfp4.safetensors" "$HUB/example/side/dense-nvfp4.safetensors" && [ "$(setting "$WF" w4)" = True ]'
run bash "$WF/start-nibbler.sh" --print-only
expect 'start-nibbler.sh then leaves it to the server' '[ "$CODE" = 0 ] && ! has "$OUT" "--no-w4"'
stop_hub
install "$WF" --no-w4
expect 'off again: the side file stays where it is' '[ "$CODE" = 0 ] && [ "$(setting "$WF" w4)" = False ] && has "$OUT" "5 model files kept, 0 fetched" && same "$WF/models/w4/dense-nvfp4.safetensors" "$HUB/example/side/dense-nvfp4.safetensors"'
install "$WF" --w4
expect 'on again: kept as checked before, nothing downloaded' '[ "$CODE" = 0 ] && has "$OUT" "ok       w4/dense-nvfp4.safetensors (checked before)" && has "$OUT" "6 model files kept, 0 fetched"'
python3 -I -c 'import json, sys; p = sys.argv[1]; s = json.load(open(p)); s.pop("w4"); json.dump(s, open(p, "w"))' "$WF/settings.json"
install "$WF"
expect 'settings.json without "w4" (an older installation): on, and written so' '[ "$CODE" = 0 ] && [ "$(setting "$WF" w4)" = True ]'
install "$WF" --w4 --no-w4
expect '--w4 with --no-w4 is refused' '[ "$CODE" = 1 ] && has "$OUT" "give one of them"'

echo "$CHECKS checks, $FAILS failed, $SECONDS s"
if [ "$FAILS" -gt 0 ]; then exit 1; fi
exit 0
