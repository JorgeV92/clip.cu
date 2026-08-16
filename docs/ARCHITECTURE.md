# clip.cu architecture

## Design goal and current boundary

Expose the real execution structure of CLIP without building a general-purpose
deep learning framework. Stage 1 implements only the authoritative Python
reference, observed model inventory, and deterministic fixtures. A component in
the target diagram below is not evidence that its C++/CUDA runtime exists;
`docs/STATUS.md` is the implementation gate.

```text
CLI / examples
    |
Model orchestration (host)
    |
Tensor descriptors + checkpoint metadata
    |
CUDA operation wrappers
    |
Custom CUDA kernels + cuBLAS/cuBLASLt
    |
CUDA runtime / GPU
```

Python remains outside the production runtime:

```text
authoritative OpenAI CLIP + deterministic inputs
    |
    +---- parameter inventory
    +---- activation fixtures + manifest
    |
    v
versioned checkpoint (Stage 2) + test vectors
    |
    v
C++/CUDA runtime (later stages)
```

The Python harness extracts behavior and test data. It must not become a second,
independently reimplemented CLIP model.

## Observed Stage 1 reference bundle

The authoritative bundle is
[`vit_b32_reference.json`](../artifacts/reference/vit_b32_reference.json) plus
[`vit_b32_reference.npz`](../artifacts/reference/vit_b32_reference.npz). It was
generated on CPU in FP32 with Python 3.12.4, PyTorch 2.6.0, and NumPy 1.26.4
from OpenAI CLIP revision
`d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. The official ViT-B/32 checkpoint
SHA-256 is
`40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`.

The compressed NPZ is 8,751,358 bytes, contains 39 C-order arrays, and has
SHA-256 `3de2b659b61ed02fdb2e9ce479654e5a6a6693684d5ba6c0bb88a83b1bf1e8e6`.
Its manifest inventories 302 FP32 parameters totaling 151,277,313 elements and
605,109,252 bytes. `docs/MODEL_SPEC.md` contains the exact generation commands,
capture table, parameter-family map, tolerances, and numerical observations.

An independent regeneration in the recorded environment produced bitwise-equal
values for all 39 arrays and an NPZ with the same SHA-256. The manifest warns
that PyTorch, BLAS, CPU, or platform changes can alter exact bits, so later
environments must use the recorded numerical tolerances.

## Stage 1 evidence flow

The observed reference workflow has four separate responsibilities:

1. load `ViT-B/32` through the upstream OpenAI CLIP entry point with
   `jit=False`, put the model in evaluation mode, and record the software/device
   provenance;
2. inspect every named parameter and derive model dimensions from the loaded
   object rather than copying constants from documentation;
3. run deterministic, manifest-described image and text inputs through the
   unmodified model forward while hooks collect directly exposed activations;
4. derive only the otherwise-hidden attention intermediates from a captured
   normalized block input and the selected block's own parameters, then verify
   the reconstructed post-projection attention output against the hooked module
   output.

Failure to load the authoritative dependency or weights is a failed reference
run. The harness must not fall back to random weights, a shape-compatible local
model, or another CLIP implementation while labeling its output authoritative.

## Representative block policy

The generated fixture set captures:

- vision residual block 0, representing non-causal attention at width 768 and
  sequence length 50;
- text residual block 0, representing causal attention at width 512 and
  sequence length 77.

The generator exposes block-index options for diagnostic runs. It validates
indices against the observed block counts, writes the chosen indices in the
manifest, and includes them in semantic activation names. Changing an index
therefore creates a distinguishable fixture set instead of silently changing
the meaning of an existing name.

Block 0 is representative for operation semantics and shapes; it is not a claim
that later blocks have equal values. The final encoder features are always
captured after the complete observed transformer stacks.

## Capture boundaries

Direct module hooks collect:

- patch-convolution output;
- vision pre-transformer LayerNorm output;
- representative-block LayerNorm and MLP-module outputs;
- representative attention module output;
- final image and text LayerNorm outputs.

The harness also records values at functional boundaries that are not standalone
modules, including position-added tokens, class/EOT selection, projections,
normalization, scale exponentiation, and logits.

Upstream multi-head attention does not expose Q, K, V, probabilities, or
per-head context during the normal CLIP forward. The harness derives those
tensors for the selected blocks using the packed projection parameters and the
same causal-mask semantics. Q, K, V, and the projected attention output are
saved at the projection boundary as `[batch, tokens, width]`; probabilities are
`[batch, heads, query, key]`; context is `[batch, heads, tokens, head_width]`.
The derived path is accepted only if its post-output-projection tensor agrees
with the directly hooked upstream attention output under the manifest's FP32
tolerance. This check guards head reshape, scaling, mask, softmax, and
output-projection interpretation together.

Every saved floating tensor is detached, converted to FP32 on CPU, converted to
the documented logical order, made contiguous, and stored under a unique key in
the bundle's NumPy NPZ archive. Integer inputs remain integer and use exact
comparison. Hooks are removed after the run so repeated generation in one
process cannot duplicate captures.

## Tensor layout boundaries

| Boundary | Upstream logical order | Fixture logical order | Notes |
|---|---|---|---|
| image input and patch convolution | `[N_i, C, H, W]` | same | channel-first preprocessing contract |
| patch tokens | `[N_i, patch, C_v]` | same | flattened from the 2-D convolution grid |
| transformer module input/output | `[tokens, batch, width]` | `[batch, tokens, width]` | harness transposes before saving |
| Q/K/V before head split | `[tokens, batch, width]` conceptually | `[batch, tokens, width]` | packed parameter rows are Q, then K, then V |
| transient Q/K/V after head split | internal `[batch, heads, tokens, head_width]` | not stored | only pre-split Q/K/V `[batch,tokens,width]` are fixtures |
| attention scores | internal `[batch, heads, query, key]` | not stored | scale and mask are validated through later boundaries |
| attention probabilities | internal implementation detail | `[batch, heads, query, key]` | softmax is along `key` |
| attention context | internal implementation detail | `[batch, heads, tokens, head_width]` | the only stored per-head value tensor |
| MLP activation | `[tokens, batch, width]` | `[batch, tokens, width]` | hidden width is four times block width |
| final features | `[batch, embedding]` | same | image and text share embedding width |
| logits per image | `[N_i, N_t]` | same | logits per text is `[N_t, N_i]` |

Parameter arrays preserve their observed PyTorch dimension order in the Stage 1
inventory. Linear weights are normally `[out, in]`; packed attention projection
weights are `[Q_out; K_out; V_out, in]`; `visual.proj` and `text_projection` are
direct-matmul matrices `[in, out]`; patch-convolution weights are
`[out, in, kernel_h, kernel_w]`. Stage 1 does not choose a cuBLAS physical layout
or transpose strategy.

## Observed fixture manifest contract

The schema-v1 manifest is the index of the fixture set, not an optional
description. Its observed records include:

- schema version and generation timestamp;
- exact model name, upstream revision, checkpoint identity, and environment;
- Python, PyTorch, OpenAI CLIP, NumPy, device, and dtype provenance;
- deterministic seed or analytic input construction, preprocessing contract,
  exact text prompts, and tokenizer output;
- selected image/text block indices;
- observed model configuration, including complete patch-convolution geometry;
- complete named-parameter inventory;
- one entry per array: semantic name, NPZ key, shape, dtype, bytes, logical
  layout, meaning/source, `atol`, and `rtol`;
- attention- and logits-reconstruction comparison results.

The manifest and NPZ archive share a stem, and the archive path recorded in the
manifest is relative to the manifest's directory. Consumers must reject missing
or unmanifested arrays, duplicate semantic names/NPZ keys, and shape, dtype, or
byte-count mismatches rather than proceeding with a partial fixture set.

The generated records were checked against all archive keys, shapes, dtypes,
byte counts, and C-contiguity. Image and text block-0 attention reconstruction
passed with maximum absolute errors `5.960464477539062e-7` and
`1.4901161193847656e-7`; normalized-feature logits matched the upstream forward
exactly. The representative logits per image are
`[[23.511741638183594, 21.706743240356445]]`, and the saved normalized-feature
norms are image `[1.0]`, text `[1.0, 0.9999998807907104]`.

Large pretrained weights and unreviewed generated artifacts remain outside
source control. The two pinned Stage 1 reference files are the deliberate
exception: their provenance, exact size, and SHA-256 are reviewed here, and
tracking them keeps the default CPU test contract valid in a clean checkout.

## Runtime ownership (future stages)

### `include/clipcu/`

Stable host-facing types and interfaces. Avoid exposing raw implementation
details unnecessarily.

### `src/`

Checkpoint parsing, model metadata, tensor descriptions, CLI, and host
orchestration that can compile without CUDA.

### `cuda/`

Production GPU kernels and operation launchers. A file may contain more than one
implementation only when there is a reason to keep a fallback; experiments
belong in `dev/cuda/`.

### `dev/cuda/`

Kernel laboratory. Each program should create deterministic input, compute or
load a trusted reference, validate a kernel version, warm up, benchmark measured
iterations, and print the exact measurement context.

## Runtime memory strategy (future stages)

The first correct runtime may allocate straightforwardly during model
construction, but steady-state inference should not allocate GPU memory per
transformer operation. Planned categories are persistent parameter buffers,
persistent configured-batch input/output buffers, reusable activation space,
cuBLASLt workspace, and optional pinned host staging buffers.

Document buffer lifetimes before introducing a memory arena. In particular, no
workspace alias may overwrite an activation still needed by a residual path.

## Matrix and contiguity policy

PyTorch linear layers use the semantic operation:

```text
y = x @ transpose(W) + bias
```

where `W` is normally `[out, in]`. cuBLAS can realize row-major semantics in
multiple valid ways. A later GEMM wrapper must document every `m`, `n`, `k`,
leading dimension, transpose flag, output layout, compute dtype, and workspace
choice. No scattered implicit-transpose convention is acceptable.

Future kernels may require contiguous row-major `[rows, columns]` activations,
but this must be an API invariant or a checked precondition. The FP32 baseline
makes no unsafe vector-alignment assumption; vectorized paths must prove
alignment and handle tails or select a safe fallback.

## Error handling (future stages)

Host code converts CUDA/cuBLAS failures into clear errors at controlled API
boundaries. Tests synchronize where necessary to surface asynchronous launch or
execution failures. Tensor sizes use checked arithmetic before allocation or
byte-offset calculation.

## Why no custom tensor framework

The project is about CLIP execution and GPU performance. A generic autograd or
tensor framework would hide the model-specific dataflow and greatly expand
scope. Runtime tensor objects are descriptors or owners, not a reimplementation
of PyTorch.
