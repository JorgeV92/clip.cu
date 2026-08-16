# Testing strategy

This is the staged test plan for the project. Only tests required by the active
stage in `docs/STATUS.md` are expected to exist; later entries do not claim
their corresponding runtime features are implemented.

## Test pyramid

1. repository/build smoke tests;
2. checkpoint parser tests;
3. individual CUDA primitive tests;
4. transformer operation tests;
5. one residual block;
6. complete image encoder;
7. complete text encoder;
8. end-to-end logits/ranking.

## Reference fixtures

Generate deterministic fixtures from Python and store only reviewable fixture
artifacts. The pinned Stage 1 NPZ/manifest pair is tracked so CPU tests work in
a clean checkout; large model checkpoints and unreviewed outputs remain ignored.

Each numerical test should report:

```text
shape
dtype
max_abs_error
max_rel_error
tolerance
first mismatch / useful summary
```

## CUDA failure handling

Tests must check launch errors and synchronize at a point where asynchronous failures are surfaced.

## CPU-only CI

CPU CI does not prove CUDA correctness. Its purpose is to validate:

- CMake;
- C++ interfaces;
- checkpoint parser unit tests;
- Python tooling syntax/tests;
- docs/repository invariants.
