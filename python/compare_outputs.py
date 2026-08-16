from __future__ import annotations

import argparse
import numpy as np


def error_report(actual: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: {actual.shape} vs {expected.shape}")
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    denom = np.maximum(np.abs(expected.astype(np.float64)), 1e-12)
    return {
        "max_abs": float(diff.max(initial=0.0)),
        "max_rel": float((diff / denom).max(initial=0.0)),
        "mean_abs": float(diff.mean() if diff.size else 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("actual")
    parser.add_argument("expected")
    args = parser.parse_args()
    actual = np.load(args.actual)
    expected = np.load(args.expected)
    print(error_report(actual, expected))


if __name__ == "__main__":
    main()
