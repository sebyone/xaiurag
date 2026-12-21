#!/usr/bin/env bash
# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# Dedicated to the public domain (CC0 1.0); no warranty. See LICENSE at the
# repository root for the full dedication.

# ---------------------------------------------------------------------------
# build_wsl.sh — backwards-compatible shim.
#
# The build/test driver now runs inside Docker containers (the same
# manylinux_2_28 image the release wheels ship from), so results no longer
# depend on the host or WSL toolchain. This script just forwards to
# build_docker.sh so existing muscle memory / CI invocations keep working.
#
# Use build_docker.sh directly going forward:
#   ./build_docker.sh            # test, then build wheels
#   ./build_docker.sh test       # C++ core + C++/Python tests in a container
#   ./build_docker.sh wheels     # manylinux wheels via cibuildwheel
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "note: build_wsl.sh now delegates to build_docker.sh (containerized build)." >&2
exec "$HERE/build_docker.sh" "$@"
