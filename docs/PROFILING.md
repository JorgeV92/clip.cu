# Profiling guide

## Nsight Systems

Use it to answer:

- how many kernels/library calls are launched;
- CPU launch gaps;
- host-to-device copies;
- unexpected synchronization;
- allocation in timed paths;
- overall image/text encoder timeline.

Example shape of command (adapt to installation):

```bash
nsys profile -o artifacts/clipcu ./build/clipcu_bench --model ...
```

## Nsight Compute

Use it only on selected kernels after Systems identifies candidates.

Inspect:

- memory throughput;
- L2 behavior;
- occupancy;
- eligible warps/stall reasons;
- register/shared-memory usage;
- achieved compute throughput;
- Tensor Core use for mixed precision.

Do not optimize solely from one metric. Relate metrics to an explicit performance hypothesis.
