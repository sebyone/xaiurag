#!/usr/bin/env bash
# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# Dedicated to the public domain (CC0 1.0); no warranty. See LICENSE at the
# repository root for the full dedication.

# One-shot build + test driver intended to run inside WSL2 (Ubuntu).
# Usage (from Windows PowerShell):
#   wsl -d Ubuntu -e bash -lc "cd /mnt/e/xaiurag/xaiurag && ./build_wsl.sh"
set -euo pipefail

# Script lives in the repo root; run everything from there.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# The binary store (src/binary_store.cpp) and HNSW/brute-force indexes are all
# in-repo; there is no database or vendored dependency to fetch.

# Configure + build C++ core, tests, examples, and the Python module.
export PATH="$HOME/.local/bin:$PATH"
cmake -S . -B build -DXAIURAG_BUILD_PYTHON=ON
cmake --build build -j"$(nproc)"

# 3. Run the C++ tests.
echo "== C++ tests =="
( cd build && ctest --output-on-failure )

# 4. Run the Python tests against the freshly built module.
echo "== Python tests =="
( cd python && python3 tests/test_python.py )

echo "All good. Try: ./build/demo"
