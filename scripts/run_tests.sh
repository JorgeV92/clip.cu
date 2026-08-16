#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
cd "$ROOT"
ctest --test-dir "$BUILD_DIR" --output-on-failure --no-tests=error
python -m pytest "$ROOT/tests"
