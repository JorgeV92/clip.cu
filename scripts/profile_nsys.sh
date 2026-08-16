#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?set MODEL=/path/to/clip checkpoint}"
mkdir -p artifacts
nsys profile -o artifacts/clipcu_nsys ./build/clipcu_bench --model "$MODEL"
