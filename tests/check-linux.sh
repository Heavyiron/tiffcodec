#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -B tests/test_checked_codec.py ./python/libtiffcodec.so
python3 -B tests/test_python.py
