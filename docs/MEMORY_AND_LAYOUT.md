# Memory, tensor layout, and lifetime plan

This is a forward-looking design plan. It does not claim that checkpoint-backed
device storage or an inference workspace exists at the current stage.

## Goals

- make every transpose/layout choice explicit;
- avoid per-operation allocation in steady-state inference;
- preserve readable code;
- allow later FP16 specialization without changing semantics.

## Persistent memory

### Parameters

The runtime should upload all model parameters once after checkpoint load and
keep a table from stable tensor id/name to device pointer + descriptor.

### Model metadata

Small dimensions and layer offsets remain on the host unless a kernel genuinely benefits from device metadata.

### Constant inputs

Positional embeddings are model parameters. The text causal mask is fixed data
that can be derived from the model context length; it is not necessarily a
checkpoint parameter. Once initialized, both should reside in persistent device
storage rather than being reconstructed for every inference call.

## Workspace

Initial design should size a reusable workspace for the configured maximum batch. Do not build a general allocator until exact peak lifetimes are understood.

Suggested conceptual regions:

```text
activation_a
activation_b
qkv
attention_scores_or_workspace
mlp_hidden
projection_workspace
cublasLt_workspace
```

Stage 6 should produce a lifetime diagram before aliasing these regions aggressively.

## Matrix convention

PyTorch expresses linear layers conceptually as:

```text
y = x @ W^T + b
```

with weight commonly stored `[out,in]`.

cuBLAS historically exposes column-major conventions. There are multiple valid ways to map row-major tensors onto cuBLAS. The project must choose one and document every `m/n/k`, leading dimension, transpose flag, and output layout. Do not scatter mysterious transpose flags across the code.

Prefer wrapping this in a small GEMM descriptor/function with unit tests against CPU/PyTorch matrices.

## Contiguity

Runtime kernels may require contiguous row-major `[rows,cols]` storage. Such assumptions must be API-level invariants or checked, not implied from a comment.

## Alignment

FP32 baseline should make no unsafe vector-alignment assumption. Optimized float4/half2/vector paths must either:

- prove alignment from allocator + offset layout; or
- branch/fallback for misaligned/tail cases.
