#!/bin/bash
# package.sh - makes the Linux release for the DGX Spark: a staging folder and Nibbler-<version>-linux-arm64.tar.gz
# with bin/nibbler from a build, the installer (install.sh, uninstall.sh, models.json), the start and stop scripts,
# spark-check.py (the first-run check, docs/linux-spark-tests.md),
# the licenses, INSTALL.txt, package.json and SHA256SUMS. It refuses a program that needs a shared library which is
# neither the base system's nor the GPU driver's (readelf, ldd), runs it once with --fake (no GPU) and stops it with
# SIGTERM, and refuses to make the archive when the program or a text file holds a private string. It builds nothing.
# The Linux twin of package.ps1.
#   tools/release/package.sh                     the build relbuild (tools/release/build-release.sh), into
#                                                <build root>/release
#   tools/release/package.sh --build srve --version 0.4.8 --out ~/release
#   --tokenizer-dir <folder>   the checkpoint folder for the smoke test (the fake engine reads tiktoken.model);
#                              default: NIBBLER_MODEL_DIR, else NIBBLER_MODELS/qwen4-nvfp4
#   --smoke-port 8089          the smoke test's port;  --no-smoke: no smoke test;  --no-tar: stage only
#   --allow-private-exe        package a development build anyway (only for tests: it names this machine's folders)
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
build=relbuild version='' out='' tokenizer_dir='' smoke_port=8089 smoke=1 tar=1 allow_private=0
while [ $# -gt 0 ]; do
    case $1 in
        --build | --version | --out | --tokenizer-dir | --smoke-port)
            if [ $# -lt 2 ]; then echo "package.sh: $1 needs a value" >&2; exit 2; fi
            case $1 in
                --build) build=$2 ;; --version) version=$2 ;; --out) out=$2 ;;
                --tokenizer-dir) tokenizer_dir=$2 ;; --smoke-port) smoke_port=$2 ;;
            esac
            shift 2 ;;
        --no-smoke) smoke=0; shift ;;
        --no-tar) tar=0; shift ;;
        --allow-private-exe) allow_private=1; shift ;;
        -h | --help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) echo "package.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
say() { printf '%s\n' "$*"; }
fail() { printf '%s\n' "$*" >&2; exit 1; }

# Where build.sh puts its builds (its own rule)
if [ -n "${NIBBLER_BUILD_ROOT:-}" ]; then
    build_root=$NIBBLER_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/nibbler-build/$(basename "$root")
else
    build_root=$root/build
fi
if [ -d "$build" ]; then bd=$(cd "$build" && pwd); else bd=$build_root/$build; fi
exe=$bd/bin/nibbler
[ -f "$exe" ] || fail "No nibbler in $bd/bin. Build it first: tools/release/build-release.sh"
# The version is the server's kVersion (src/server/server.h), so the two cannot differ
if [ -z "$version" ]; then
    version=$(sed -n 's/.*kVersion = "\([^"]*\)".*/\1/p' "$root/src/server/server.h" | head -n 1)
fi
[ -n "$version" ] || fail 'No version: src/server/server.h has no kVersion (--version).'
out=${out:-$build_root/release}
name=Nibbler-$version-linux-arm64
stage=$out/$name
archive=$stage.tar.gz
say "Packaging $exe as $name"

# Private strings, taken from this machine at run time (this file is published too, so it names none): the user
# names (Linux, and the Windows one when the repository is on a Windows drive under WSL), the home folder, the host
# name, git's user.email and its domain, this machine's network addresses. The scan adds the LAN prefix 192.168.
# A word of less than three letters is left out: it would be found in everything.
words=()
add_word() { if [ ${#1} -ge 3 ]; then words+=("$1"); fi; }
add_word "$(id -un)"
add_word "${SUDO_USER:-}"
add_word "$HOME"
if [[ $root =~ ^/mnt/[a-z]/Users/([^/]+)/ ]]; then add_word "${BASH_REMATCH[1]}"; fi
host=$(uname -n)
add_word "$host"
add_word "${host%%.*}"
email=$(git -C "$root" config user.email 2> /dev/null || git config --global user.email 2> /dev/null || true)
if [ -n "$email" ]; then
    add_word "$email"
    domain=${email##*@}
    domain=${domain%.*}
    if [ ${#domain} -ge 4 ]; then add_word "$domain"; fi
fi
for address in $(hostname -I 2> /dev/null || true); do add_word "$address"; done
# Finds the words. "bin <file>": in a program's bytes, with the text around each. "text <folder>": in the lines of
# the package's text files. Public names that hold a private word (the GitHub and Hugging Face accounts of the
# public repositories) are ignored in exactly this spelling, and so is the copyright line of LICENSE.
SCAN=$(cat <<'PYEOF'
import os, re, sys
mode, target, allowed = sys.argv[1], sys.argv[2], sys.argv[3]
words = sorted({w for w in sys.argv[4:] if w})
public = ('HelgeMagnusKeck', 'HelgeKeck')
rx = re.compile('|'.join([re.escape(w) for w in words] + [r'192\.168\.\d']), re.I)
hits = []
if mode == 'bin':
    with open(target, 'rb') as f: data = f.read().decode('latin-1')
    for p in public: data = data.replace(p, '<public>')
    for m in rx.finditer(data):
        a, b = m.start(), m.end()
        while a > 0 and m.start() - a < 40 and ' ' <= data[a - 1] <= '~': a -= 1
        while b < len(data) and b - m.end() < 40 and ' ' <= data[b] <= '~': b += 1
        hits.append(data[a:b])
    hits = sorted(set(hits))
else:
    for folder, _, names in os.walk(target):
        rel = os.path.relpath(folder, target)
        if rel == 'bin' or rel.startswith('bin' + os.sep) or rel.startswith('models'): continue
        for name in sorted(names):
            with open(os.path.join(folder, name), encoding='latin-1') as f: lines = f.read().split('\n')
            for n, line in enumerate(lines, 1):
                l = line
                for p in public: l = l.replace(p, '<public>')
                if rx.search(l) and not (name == 'LICENSE' and line.strip() == allowed):
                    hits.append('%s:%d: %s' % (os.path.normpath(os.path.join(rel, name)), n, line.strip()))
print(len(hits))
for h in hits[:20]: print(h)
PYEOF
)
allowed=$(grep -m 1 '^Copyright' "$root/LICENSE" || true)
scan() { python3 -I -c "$SCAN" "$1" "$2" "$allowed" "${words[@]}"; }

# ---- The staging folder ---------------------------------------------------------------------------------------------
rm -rf -- "$stage" "$archive"
mkdir -p -- "$stage/bin"
cp -- "$exe" "$stage/bin/nibbler"
chmod 755 "$stage/bin/nibbler"
# repository path -> mode; every one goes to the top of the package under its own name. Plain ASCII with LF line ends.
payload=(installer/linux/install.sh:755 installer/linux/uninstall.sh:755 installer/linux/start-nibbler.sh:755
         installer/linux/stop-nibbler.sh:755 installer/linux/spark-check.py:755 installer/linux/INSTALL.txt:644
         installer/models.json:644
         installer/THIRD-PARTY-NOTICES.md:644 LICENSE:644)
for entry in "${payload[@]}"; do
    from=$root/${entry%:*}
    to=$stage/$(basename "$from")
    [ -f "$from" ] || fail "Missing $from"
    if LC_ALL=C grep -q '[^[:print:][:space:]]' "$from"; then fail "${entry%:*} is not plain ASCII."; fi
    sed 's/\r$//' "$from" > "$to"
    chmod "${entry#*:}" "$to"
done
# The modes must hold: a folder on a Windows drive (WSL's /mnt/c) keeps none, and the scripts would not run
if [ "$(stat -c %a "$stage/install.sh")" != 755 ] || [ "$(stat -c %a "$stage/LICENSE")" != 644 ]; then
    fail "$out does not keep file modes (a Windows drive?): give --out a folder on a Linux file system."
fi
# A side file that models.json marks "bundled" would have to be in the package; none is since 0.1.1
if grep -q '"source"[[:space:]]*:[[:space:]]*"bundled"' "$root/installer/models.json"; then
    fail 'installer/models.json marks a file "bundled": package.sh puts no model file into the archive.'
fi

# ---- The program's shared libraries ---------------------------------------------------------------------------------
# What nibbler names itself (readelf -d, NEEDED) must be one of:
# - glibc's own libraries and the loader: the base system;
# - libcurl.so.4: the system's (install.sh checks that it and what it pulls in are there);
# - libcuda.so.1: the NVIDIA driver's (install.sh checks for the driver).
# Anything else stops the package: nibbler would not start on another machine. The C++ runtime and CUDA's own runtime
# are linked in (the root CMakeLists.txt), so libstdc++ or a libcudart here means a build that is not a release's.
allowed_libs='^(libc\.so\.6|libm\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|libresolv\.so\.2|libutil\.so\.1|ld-linux-aarch64\.so\.1|libcurl\.so\.4|libcuda\.so\.1)$'
command -v readelf > /dev/null 2>&1 || fail 'readelf not found (binutils): the libraries nibbler needs cannot be checked.'
readelf -h "$exe" 2> /dev/null | grep -q 'Machine:.*AArch64' || fail "$exe is not a program for aarch64."
needed=$(readelf -d "$exe" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
say "  nibbler needs: $(echo $needed | sed 's/ /, /g')"
lacking=$(printf '%s\n' "$needed" | grep -Ev "$allowed_libs" || true)
if [ -n "$lacking" ]; then
    fail "  nibbler needs shared libraries that are neither the base system's nor the GPU driver's: $(echo $lacking | sed 's/ /, /g'). Build it with tools/release/build-release.sh."
fi
if readelf -d "$exe" | grep -Eq '\((RPATH|RUNPATH)\)'; then
    fail '  nibbler has a library search path of its own (RPATH/RUNPATH): it names a folder of the build machine.'
fi
if ldd "$exe" 2>&1 | grep -q 'not found'; then
    fail "  a library nibbler needs is not on this machine: $(ldd "$exe" 2>&1 | grep 'not found' | tr -s ' \t\n' ' ')"
fi
# The newest glibc a symbol of nibbler asks for: install.sh checks the machine has it (package.json's glibc)
glibc=$(readelf -V "$exe" | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' | sort -Vu | tail -n 1)
say "  needs glibc $glibc or newer"
# The CUDA version it was built with, from the toolkit the build used: install.sh checks the driver knows it
cuda=''
nvcc=$(sed -n 's/^CMAKE_CUDA_COMPILER:[A-Z]*=//p' "$bd/CMakeCache.txt" 2> /dev/null | head -n 1)
if [ -n "$nvcc" ] && [ -x "$nvcc" ]; then
    cuda=$("$nvcc" --version 2> /dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | head -n 1)
fi

# ---- No private strings in the program ------------------------------------------------------------------------------
found=$(scan bin "$exe")
count=${found%%$'\n'*}
if [ "$count" != 0 ]; then
    # A development build has this machine's folders and the source paths of -lineinfo in it; a release build
    # (tools/release/build-release.sh, NIBBLER_RELEASE) has neither.
    message="nibbler holds $count private strings (development folders, source paths), e.g. $(printf '%s\n' "$found" | sed -n 2p). Build it with tools/release/build-release.sh."
    if [ "$allow_private" = 0 ]; then fail "  $message"; fi
    say "  WARNING: $message"
else
    say '  no private strings in nibbler'
fi

# ---- package.json: what install.sh reads ----------------------------------------------------------------------------
commit=$(git -C "$root" rev-parse --short HEAD 2> /dev/null || true)
# A work tree made by Git for Windows (git worktree add) has a .git file that names its repository by a Windows path
# ("gitdir: C:/..."), which git under WSL cannot follow: the path is mapped to /mnt/c/... and given as --git-dir.
if [ -z "$commit" ] && [ -f "$root/.git" ]; then
    gitdir=$(sed -n 's/^gitdir: //p' "$root/.git" | tr -d '\r')
    case $gitdir in
        [A-Za-z]:/*) gitdir=$(wslpath -u "$gitdir" 2> /dev/null ||
                              printf '/mnt/%s%s' "$(printf '%s' "${gitdir:0:1}" | tr '[:upper:]' '[:lower:]')" "${gitdir:2}") ;;
    esac
    if [ -n "$gitdir" ]; then commit=$(git --git-dir="$gitdir" rev-parse --short HEAD 2> /dev/null || true); fi
fi
[ -n "$commit" ] || say '  note: git gives no commit for this tree; package.json says none'
cat > "$stage/package.json" <<EOF
{
  "name": "Nibbler",
  "version": "$version",
  "commit": "$commit",
  "build": "$(basename "$bd")",
  "glibc": "$glibc",
  "cuda": "$cuda",
  "bin": ["nibbler"]
}
EOF
chmod 644 "$stage/package.json"

# ---- Smoke test: the packaged program with the fake engine (no GPU), /health, then its own way to stop ---------------
if [ "$smoke" = 1 ]; then
    if [ -z "$tokenizer_dir" ]; then
        if [ -n "${NIBBLER_MODEL_DIR:-}" ]; then tokenizer_dir=$NIBBLER_MODEL_DIR
        elif [ -n "${NIBBLER_MODELS:-}" ]; then tokenizer_dir=$NIBBLER_MODELS/qwen4-nvfp4; fi
    fi
    if [ -z "$tokenizer_dir" ] || [ ! -f "$tokenizer_dir/tiktoken.model" ]; then
        fail "Smoke test: no tiktoken.model in '${tokenizer_dir}' (--tokenizer-dir, NIBBLER_MODEL_DIR, or --no-smoke)."
    fi
    if curl -s -m 2 -o /dev/null "http://127.0.0.1:$smoke_port/health"; then fail "Smoke test: port $smoke_port is in use (--smoke-port)."; fi
    log=$(mktemp)
    "$stage/bin/nibbler" --fake --port "$smoke_port" --model-dir "$tokenizer_dir" > "$log" 2>&1 &
    pid=$!
    ok=0 t0=$SECONDS
    while [ $((SECONDS - t0)) -lt 10 ] && kill -0 "$pid" 2> /dev/null; do
        if curl -fsS -m 2 -o /dev/null "http://127.0.0.1:$smoke_port/health" 2> /dev/null; then ok=1; break; fi
        sleep 0.25
    done
    if [ "$ok" = 0 ]; then
        kill -KILL "$pid" 2> /dev/null || true
        tail -n 10 "$log" | sed 's/^/    /'
        rm -f -- "$log"
        fail 'Smoke test: nibbler --fake did not answer /health within 10 s.'
    fi
    # SIGTERM is how stop-nibbler.sh and the service stop it: it must end by itself, with exit code 0
    kill -TERM "$pid"
    code=0
    ( sleep 10; kill -KILL "$pid" 2> /dev/null ) &
    killer=$!
    wait "$pid" || code=$?
    kill "$killer" 2> /dev/null || true
    rm -f -- "$log"
    if [ "$code" != 0 ]; then fail "Smoke test: nibbler did not stop cleanly on SIGTERM (exit code $code)."; fi
    say "  smoke test: nibbler --fake answered /health after $((SECONDS - t0)) s and stopped on SIGTERM with exit code 0"
fi

# ---- No private strings in the text files ---------------------------------------------------------------------------
found=$(scan text "$stage")
count=${found%%$'\n'*}
if [ "$count" != 0 ]; then
    printf '%s\n' "$found" | sed '1d; s/^/    /' >&2
    fail "$count private string(s) in the package's text files; no archive was made."
fi
say '  no private strings in the text files'

# ---- SHA256SUMS, then the archive -----------------------------------------------------------------------------------
(cd "$stage" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | while IFS= read -r f; do
    printf '%s *%s\n' "$(sha256sum < "$f" | cut -d ' ' -f 1)" "$f"
done) > "$stage/SHA256SUMS"
chmod 644 "$stage/SHA256SUMS"
say "  SHA256SUMS: $(wc -l < "$stage/SHA256SUMS") files"
if [ "$tar" = 0 ]; then say "Staged in $stage (no archive)."; exit 0; fi
# Owner 0 and no names in the headers: the archive must not carry this machine's user; gzip -n: no time stamp
tar --sort=name --owner=0 --group=0 --numeric-owner -C "$out" -cf - "$name" | gzip -n -9 > "$archive"
archive_sha=$(sha256sum < "$archive" | cut -d ' ' -f 1)
say "Made $archive ($(du -h "$archive" | cut -f 1)), sha256 $archive_sha"
# SHA256SUMS beside the archive, for the release page (docs/release.md): the archive's line; the lines of other files
# in the folder (the Windows zip, when package.ps1's lines were put here) are kept while their files are there
sums_out=$out/SHA256SUMS
{
    if [ -f "$sums_out" ]; then
        while IFS= read -r line; do
            f=${line#* \*}
            if [[ $line =~ ^[0-9a-f]{64}\ \* ]] && [ "$f" != "$name.tar.gz" ] && [ -f "$out/$f" ]; then printf '%s\n' "$line"; fi
        done < "$sums_out"
    fi
    printf '%s *%s\n' "$archive_sha" "$name.tar.gz"
} | LC_ALL=C sort -t '*' -k 2 > "$sums_out.new"
mv -f -- "$sums_out.new" "$sums_out"
chmod 644 "$sums_out"
say "  $sums_out: $(wc -l < "$sums_out") file(s)"
