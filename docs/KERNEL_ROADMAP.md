# CUDA kernel roadmap

## Tier 0 — library-backed compute

Use NVIDIA libraries for operations they already solve extremely well:

- GEMM / projections: cuBLAS or cuBLASLt;
- later Tensor Core path: cuBLASLt with explicit math/dtype choices.

The purpose of `clip.cu` is not to beat cuBLAS at generic matrix multiplication before the model works.

## Tier 1 — simple elementwise kernels

- add/residual;
- QuickGELU;
- positional-add;
- class-token insertion helpers;
- gather EOT token;
- scale logits.

Learning focus: launch geometry, coalescing, vectorization, launch overhead, fusion.

## Tier 2 — reductions

- LayerNorm;
- L2 normalization;
- softmax.

Learning focus: shared memory, warp shuffles, numerical stability, synchronization, occupancy.

## Tier 3 — layout/data movement

- head split/merge;
- transpose or transpose avoidance;
- patch token rearrangement;
- QKV packing.

Learning focus: memory throughput and avoiding unnecessary materialization.

## Tier 4 — fused kernels

Only after profiling:

- residual + LayerNorm;
- bias + QuickGELU;
- mask + softmax;
- embedding + positional addition;
- final normalization + similarity preparation.

## Tier 5 — advanced attention

Only after composed attention is validated and shown to matter:

- online softmax;
- tiled Q/K/V reuse;
- fused attention;
- Tensor Core-oriented layouts;
- architecture-specific specialization.

The repo should preserve the simple attention implementation as a correctness/reference path even if an advanced kernel is added.
