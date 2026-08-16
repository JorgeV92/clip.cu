# CUDA kernel laboratory

This directory is intentionally modeled around a simple experimental loop:

```text
CPU/PyTorch reference
      -> kernel v1
      -> correctness
      -> benchmark
      -> kernel v2
      -> correctness
      -> benchmark
      -> profile
      -> promote measured winner
```

Each kernel program should be independently buildable where practical and should print its assumptions and measurements. Do not delete readable earlier versions just because a later one is faster; the progression is part of the educational value.

Planned files:

- `layernorm_forward.cu`
- `quickgelu_forward.cu`
- `l2norm_forward.cu`
- `softmax_forward.cu`
- `attention_forward.cu`
- `patch_embed_forward.cu`
