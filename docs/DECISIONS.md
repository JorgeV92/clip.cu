# Architecture decision log

Record decisions only after they are actually made.

## ADR-000 — project scope

Decision: first major target is OpenAI CLIP ViT-B/32 inference in C++/CUDA, with Python used only as reference/export tooling.

Rationale: constrained architecture is large enough to exercise real GPU kernels while keeping correctness and profiling tractable.

## Pending decisions

- checkpoint v1 exact binary schema;
- physical matrix layout for exported weights;
- activation workspace allocator strategy;
- patch projection implementation;
- cuBLASLt row/column-major convention;
- supported minimum CUDA toolkit after actual testing.
