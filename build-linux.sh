#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -std=gnu11 -O3 -flto=auto -Wall -Wextra -DNDEBUG -fopenmp -Isrc \
    -march=x86-64-v2 -fPIC -shared src/{tiffcodec,mh_tables,lzw,g4,bitblit,deflate}.c \
    -o python/libtiffcodec.so
