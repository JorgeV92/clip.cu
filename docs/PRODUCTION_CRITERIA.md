# Production-quality criteria for clip.cu

"Production style" in this project means engineering discipline, not unnecessary complexity.

## Reliability

- versioned and validated checkpoints;
- explicit supported model configuration;
- bounds/overflow checks for host parsing;
- every CUDA/cuBLAS call checked;
- no resource leaks;
- no hidden Python dependency in runtime;
- clear errors for unsupported model/dtype/layout.

## Numerical behavior

- reference tests for every major boundary;
- FP32 baseline first;
- documented tolerances;
- mixed precision introduced only with measured error impact;
- final zero-shot rankings validated on multiple examples.

## Performance discipline

- warmup and synchronization are correct;
- allocations/copies excluded or separately reported as appropriate;
- throughput and latency both considered;
- optimizations tied to profiler evidence;
- no architecture-specific fast path without a fallback or clear support contract.

## Maintainability

- model orchestration remains traceable from `clip.cu`;
- kernel experiments remain in `dev/cuda` rather than cluttering production files;
- public host interfaces remain small;
- comments explain layouts/ownership, not obvious syntax;
- docs are updated from actual behavior.

## Reproducibility

A release should record:

- commit hash;
- CUDA toolkit;
- compiler;
- driver;
- GPU;
- exact model/checkpoint identity;
- benchmark command;
- batch/dtype;
- reference comparison result.
