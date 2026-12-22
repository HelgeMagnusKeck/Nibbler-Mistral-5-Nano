#!/bin/bash
# build-release.sh - builds nibbler for other machines into the build "relbuild": NIBBLER_RELEASE on (no development
# folders compiled in, src/model/paths.h; no CUDA -lineinfo, whose line tables carry the source files' full paths),
# only the server and what it links. Then tools/release/package.sh makes the archive from it.
# The Linux twin of build-release.ps1.
#   tools/release/build-release.sh [build name]
# NIBBLER_CMAKE_ARGS adds cmake options, for example -DNIBBLER_MCPU=<cores> when the machine that builds has other
# cores than the DGX Spark (the root CMakeLists.txt compiles for the building machine's own).
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
name=${1:-relbuild}
case $name in '' | */* | .*) echo "build-release.sh: not a build name: $name" >&2; exit 2 ;; esac
# The components nibbler needs (the test programs and labs are not built), as build-release.ps1 lists them.
# src/vision (the vision tower) is linked by the server only when it is in the build.
components='src/gpu+src/json+src/net+src/text+src/chat+src/media+src/model+src/load+src/kern/prod+src/kern/moe+'
components+='src/kern/gdn+src/kern/qsa+src/kern/hc+src/kern/head+src/kern/draft+src/kern/ple+src/vision+src/engine+src/kern/gdp+src/kern/dsa+src/nano+src/server'

# Where build.sh puts its builds (its own rule), named here so that both scripts mean the same folder
if [ -n "${NIBBLER_BUILD_ROOT:-}" ]; then
    build_root=$NIBBLER_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/nibbler-build/$(basename "$root")
else
    build_root=$root/build
fi
export NIBBLER_BUILD_ROOT=$build_root
b=$build_root/$name
# A build folder made without the option would keep its old cache: start it fresh.
if [ -f "$b/CMakeCache.txt" ]; then rm -rf -- "$b"; fi
if ! NIBBLER_CMAKE_ARGS="-DNIBBLER_RELEASE=ON ${NIBBLER_CMAKE_ARGS:-}" bash "$root/build.sh" "$name" "$components" nibbler; then
    echo 'The release build failed.' >&2
    exit 1
fi
if [ ! -x "$b/bin/nibbler" ]; then
    echo "The release build made no $b/bin/nibbler." >&2
    exit 1
fi
# The Mistral 5 Nano engine made it in (src/nano, linked only when it is in the build): its messages say so.
if ! grep -q -a -F 'nano engine' "$b/bin/nibbler"; then
    echo 'The release build has no Mistral 5 Nano engine (src/nano): is it in the build?' >&2
    exit 1
fi
# And the image encoder (src/vision, linked only when it is in the build): without it the server reads text only.
if ! grep -q -a -F 'Pixtral on the GPU' "$b/bin/nibbler"; then
    echo 'The release build has no image encoder (src/vision): is it in the build?' >&2
    exit 1
fi
echo "Release build: $b/bin/nibbler"
