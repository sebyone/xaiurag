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
# build_docker.sh — build and test xaiurag *inside Docker containers*, not on
# the local machine. This is the primary, reproducible build path: it compiles
# in the same manylinux_2_28 image the release wheels ship from, so results do
# not depend on the host's toolchain, libcurl, or Python.
#
# Nothing is installed on the host. The only requirement is a working Docker
# daemon (Docker Desktop on Windows/macOS, or docker/podman on Linux).
#
# Usage (from the repo root; works in bash, Git Bash, WSL, or a Linux shell):
#   ./build_docker.sh            # test, then build wheels (default)
#   ./build_docker.sh test       # only: build C++ core + run C++/Python tests
#   ./build_docker.sh wheels     # only: build the manylinux wheels (cibuildwheel)
#   ./build_docker.sh shell      # drop into an interactive build container
#
# Env knobs:
#   XAIURAG_IMAGE   base image for the test job
#                   (default: quay.io/pypa/manylinux_2_28_x86_64:latest)
#   CIBW_BUILD      which CPython tags to build wheels for
#                   (default: the current host's single cp3x tag, for speed;
#                    set e.g. CIBW_BUILD="cp39-* cp312-*" for more)
#   DOCKER          docker executable to use (auto-detected)
# ---------------------------------------------------------------------------
set -euo pipefail

# Run everything from the repo root (where this script lives).
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# --- locate a usable docker ------------------------------------------------
# On Git Bash for Windows the binary is docker.exe; prefer an explicit $DOCKER.
if [[ -n "${DOCKER:-}" ]]; then
  :
elif command -v docker >/dev/null 2>&1; then
  DOCKER=docker
elif command -v docker.exe >/dev/null 2>&1; then
  DOCKER=docker.exe
elif [[ -x "/c/Program Files/Docker/Docker/resources/bin/docker.exe" ]]; then
  DOCKER="/c/Program Files/Docker/Docker/resources/bin/docker.exe"
else
  echo "ERROR: docker not found. Install Docker Desktop or set \$DOCKER." >&2
  exit 1
fi

if ! "$DOCKER" info >/dev/null 2>&1; then
  echo "ERROR: the Docker daemon is not reachable. Start Docker and retry." >&2
  exit 1
fi

# Don't let Git Bash mangle container-side absolute paths (/project, /io, ...).
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'

IMAGE="${XAIURAG_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64:latest}"

# The repo is mounted read-only at /src; the container copies it to a writable
# /project so build artifacts never touch the host tree. The release wheels use
# manylinux_2_28 + dnf (see [tool.cibuildwheel] in pyproject.toml), so the test
# job uses the same image and the same libcurl install for a faithful build.

# ---------------------------------------------------------------------------
run_test() {
  echo "== xaiurag: C++ core + tests in $IMAGE =="
  "$DOCKER" run --rm -v "$HERE:/src:ro" "$IMAGE" bash -euo pipefail -c '
    echo "-- installing libcurl-devel (dnf) --"
    dnf install -y libcurl-devel >/dev/null

    # Copy the read-only source into a writable build dir inside the container.
    cp -r /src /project && cd /project
    # Drop any host-side build artifacts carried in by the copy: a stale
    # CMakeCache.txt pins absolute host paths and makes the container configure
    # fail. Start the in-container build from a clean tree.
    rm -rf build dist *.egg-info python/xaiurag/*.so

    # Use a recent CPython from the manylinux image for the Python binding.
    export PATH=/opt/python/cp312-cp312/bin:$PATH
    PYBIN=$(command -v python)
    echo "-- using python: $PYBIN ($($PYBIN --version)) --"
    "$PYBIN" -m pip install -q pybind11

    echo "-- configure + build (C++ core, tests, examples, _xaiurag) --"
    cmake -S . -B build -DXAIURAG_BUILD_PYTHON=ON \
      -DPython3_EXECUTABLE="$PYBIN"
    cmake --build build -j"$(nproc)"

    echo "== C++ tests =="
    ( cd build && ctest --output-on-failure )

    echo "== Python tests =="
    ( cd python && "$PYBIN" tests/test_python.py )

    echo "== offline demo smoke test =="
    ./build/demo >/dev/null && echo "demo OK"

    echo "All good (containerized build)."
  '
}

# ---------------------------------------------------------------------------
run_wheels() {
  echo "== xaiurag: manylinux wheels via cibuildwheel (Docker) =="
  # cibuildwheel runs the actual build inside the manylinux containers; we drive
  # it from a host Python. All wheel settings come from pyproject.toml.
  local cibw_build="${CIBW_BUILD:-}"

  # Local builds default to the host arch (x86_64) only: building aarch64 here
  # would pull a second multi-GB image and run it under QEMU emulation, which is
  # slow and stresses Docker Desktop's storage. The release workflow builds the
  # full arch matrix on native runners. Override with XAIURAG_ARCHS if needed.
  local cibw_archs="${XAIURAG_ARCHS:-x86_64}"

  if command -v cibuildwheel >/dev/null 2>&1; then
    echo "-- driving host-installed cibuildwheel (uses Docker for the builds) --"
    CIBW_BUILD="$cibw_build" CIBW_ARCHS_LINUX="$cibw_archs" \
      cibuildwheel --platform linux --output-dir wheelhouse
    echo "Wheels written to ./wheelhouse:"; ls -la wheelhouse/*.whl
    return
  fi

  # Find a host Python that actually has pip (some installs, e.g. MSYS2's
  # python3, ship without it). Try the usual candidates in turn.
  local PY=""
  for cand in python3 python "py -3"; do
    # shellcheck disable=SC2086
    if $cand -c "import pip" >/dev/null 2>&1; then PY="$cand"; break; fi
  done
  if [[ -z "$PY" ]]; then
    echo "ERROR: no host Python with pip found (tried python3, python, py -3)." >&2
    echo "       cibuildwheel runs on a host Python and drives Docker for the" >&2
    echo "       actual builds; install Python with pip, or set it on PATH." >&2
    exit 1
  fi

  echo "-- using host driver python: $PY ($($PY --version 2>&1)) --"
  echo "-- installing cibuildwheel (it then builds the wheels inside Docker) --"
  # shellcheck disable=SC2086
  $PY -m pip install --quiet --upgrade cibuildwheel
  # shellcheck disable=SC2086
  CIBW_BUILD="$cibw_build" CIBW_ARCHS_LINUX="$cibw_archs" \
    $PY -m cibuildwheel --platform linux --output-dir wheelhouse
  echo "Wheels written to ./wheelhouse:"
  ls -la wheelhouse/*.whl
}

# ---------------------------------------------------------------------------
run_shell() {
  echo "== interactive build container ($IMAGE) =="
  echo "   (source mounted read-only at /src; copy to /project to build)"
  "$DOCKER" run --rm -it -v "$HERE:/src:ro" "$IMAGE" bash
}

# ---------------------------------------------------------------------------
case "${1:-all}" in
  test)   run_test ;;
  wheels) run_wheels ;;
  shell)  run_shell ;;
  all)    run_test; run_wheels ;;
  *)
    echo "usage: $0 [test|wheels|shell|all]" >&2
    exit 2
    ;;
esac
