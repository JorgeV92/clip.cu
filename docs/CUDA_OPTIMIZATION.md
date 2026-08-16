# CUDA optimization playbook

Optimization in this repo must be evidence-driven.

## Classify first

For each expensive operation ask:

```text
memory bandwidth bound?
compute throughput bound?
latency / dependency bound?
kernel launch overhead bound?
library call overhead?
layout conversion overhead?
```

## Typical levers

### Memory traffic
- coalesced global loads/stores;
- reuse via registers/shared memory;
- vectorized loads where alignment is proven;
- fuse adjacent elementwise/reduction operations;
- avoid unnecessary materialized transposes.

### Reductions
- per-warp reductions with shuffle intrinsics;
- hierarchical warp/block reduction;
- FP32 accumulation for numerical stability;
- avoid excessive synchronization.

### GEMM
- use cuBLAS/cuBLASLt first;
- exploit epilogues when they eliminate kernels;
- choose Tensor Core-compatible dtypes/layouts later;
- benchmark algorithm/workspace selection rather than guessing.

### Attention
Start composed and correct:

```text
QKV GEMM -> QK^T -> mask -> softmax -> P@V -> projection
```

Only later investigate:
- fused mask+softmax;
- online softmax;
- tiled/fused attention;
- fewer layout conversions;
- CUDA Graph capture.

## Required benchmark hygiene

Record:

- GPU model;
- driver/toolkit;
- compiler flags;
- dtype;
- shapes;
- warmups;
- timed iterations;
- median/mean policy;
- synchronization method;
- clock/power caveats if relevant.

Never compare numbers measured under materially different conditions without saying so.
