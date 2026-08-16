#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
CUDA_FLAG="${CLIPCU_ENABLE_CUDA:-ON}"
cmake -S "$ROOT" -B "$BUILD_DIR" -DCLIPCU_ENABLE_CUDA="$CUDA_FLAG"
cmake --build "$BUILD_DIR" -j
