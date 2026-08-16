# clip.cu

`clip.cu` performance-oriented reimplementation of OpenAI CLIP in  C++/CUDA.

## Initial target

The first supported model is **OpenAI CLIP ViT-B/32 inference**.

```text
image -> ViT encoder ----\
                         -> L2 normalize -> scaled cosine similarity -> logits
text  -> text encoder ---/
```

Development is deliberately stage-gated: repository foundation, reference
fixtures, checkpoint/runtime work, readable CUDA baselines, complete encoders,
end-to-end validation, profiling, optimization, mixed precision, and production
hardening.


## Build

CPU-only configuration is supported so the repository can be inspected on machines without CUDA:

```bash
cmake -S . -B build -DCLIPCU_ENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

On an NVIDIA CUDA machine:

```bash
cmake -S . -B build -DCLIPCU_ENABLE_CUDA=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Or use:

```bash
./scripts/build.sh
./scripts/run_tests.sh
```