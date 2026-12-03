#!/usr/bin/env bash
# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Fetch, patch and build HIPRT for the current ROCm install.
#
#   HIP_PATH=<ROCm root> bash build_hiprt.sh
#
# Clones HIPRT at the pinned commit when it is not there yet, applies patches/hiprt-*.patch
# (wave64 masks, TLAS update race, kernel cache directory) and installs it. The HIPRT renderer
# looks in the same places:
#
#   HIPRT_PATH    source tree     default: ${XDG_CACHE_HOME:-~/.cache}/isaaclab/hiprt/HIPRT
#   HIPRT_PREFIX  install prefix  default: ${XDG_CACHE_HOME:-~/.cache}/isaaclab/hiprt/install
#   HIP_PATH      ROCm root       default: /opt/rocm
#   JOBS          build jobs      default: 8
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/isaaclab/hiprt"
SRC="${HIPRT_PATH:-$CACHE/HIPRT}"
PREFIX="${HIPRT_PREFIX:-$CACHE/install}"
HIPRT_REPO=https://github.com/GPUOpen-LibrariesAndSDKs/HIPRT
HIPRT_COMMIT=e3c01fce5860f5d74b959ae71abbbab6a5462aed
export HIP_PATH="${HIP_PATH:-/opt/rocm}"
export PATH="$HIP_PATH/bin:$PATH"

if [[ ! -d "$SRC/.git" ]]; then
  mkdir -p "$(dirname "$SRC")"
  git clone "$HIPRT_REPO" "$SRC"
  git -C "$SRC" checkout -q "$HIPRT_COMMIT"
fi
for patch in "$HERE"/patches/hiprt-*.patch; do
  if git -C "$SRC" apply --reverse --check "$patch" 2>/dev/null; then
    echo "already applied: $(basename "$patch")"
  else
    git -C "$SRC" apply "$patch"
    echo "applied: $(basename "$patch")"
  fi
done

cmake -S "$SRC" -B "$SRC/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DHIP_PATH="$HIP_PATH" \
  -DBITCODE=OFF \
  -DPRECOMPILE=OFF \
  -DNO_UNITTEST=ON \
  -DFORCE_DISABLE_CUDA=ON \
  -DPYTHON_EXECUTABLE="$(command -v python3)" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$SRC/build" --config Release -j"${JOBS:-8}"
cmake --install "$SRC/build"
echo "installed $PREFIX/bin/libhiprt0300164.so"
