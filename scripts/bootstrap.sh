#!/usr/bin/env bash
set -euo pipefail
python -m pip install -e '.[dev]'
echo "Installed clip.cu Python tooling."
echo "For Stage 1 reference work, install the pinned stack with: python -m pip install -e '.[reference]'"
