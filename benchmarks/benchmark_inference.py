from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--iters", type=int, default=200)
    parser.parse_args()
    raise SystemExit("end-to-end benchmark is enabled after Stage 9")


if __name__ == "__main__":
    main()
