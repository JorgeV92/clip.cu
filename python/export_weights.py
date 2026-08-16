"""Export OpenAI CLIP parameters into the clip.cu checkpoint format.

Stage 2 must finalize the exact v1 schema together with docs/WEIGHT_FORMAT.md.
This scaffold refuses to emit an unstable file accidentally.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--out", required=True)
    parser.parse_args()
    raise SystemExit("checkpoint exporter intentionally deferred to Stage 2")


if __name__ == "__main__":
    main()
