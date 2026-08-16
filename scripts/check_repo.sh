#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python -m compileall -q python tests benchmarks
python -m pytest tests -q
cmake -S . -B build-check -DCLIPCU_ENABLE_CUDA=OFF -DCLIPCU_WARNINGS_AS_ERRORS=ON
cmake --build build-check -j2
ctest --test-dir build-check --output-on-failure
