#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cc=x86_64-w64-mingw32-gcc
"$cc" --version
sources=(src/{tiffcodec,mh_tables,lzw,g4,bitblit,deflate}.c)
for variant in v2 v3; do
    tune=nehalem
    if [[ $variant == v3 ]]; then tune=haswell; fi
    "$cc" -std=gnu11 -O3 -flto=auto -Wall -Wextra -DNDEBUG -fopenmp -Isrc \
        -march=x86-64-"$variant" -mtune="$tune" -shared -static "${sources[@]}" \
        -o "python/tiffcodec_$variant.dll"
done
