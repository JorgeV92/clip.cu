# clip.cu

`clip.cu` is an educational, performance-oriented reimplementation of OpenAI CLIP in simple C++/CUDA, inspired by the development style of `llm.c`.

The project goal is not to wrap PyTorch. It is to understand and implement the CLIP forward path from weights to logits, then progressively optimize the GPU kernels while preserving numerical agreement with a PyTorch reference.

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
hardening. See `CODEX_TASK.md` for the authoritative Stage 0–14 roadmap and
`docs/STATUS.md` for the current gate.

## Repository layout

```text
clip.cu/
├── AGENTS.md                 # repo-wide agent rules
├── CODEX_TASK.md             # master implementation prompt / roadmap
├── clip.cu                   # CUDA configuration smoke; later orchestration entry point
├── CMakeLists.txt
├── Makefile
├── include/clipcu/           # public C++ interfaces
├── src/                      # host/runtime code
├── cuda/                     # production CUDA kernels and wrappers
├── dev/cuda/                 # kernel experiments: naive -> optimized
├── python/                   # PyTorch reference, export, comparison
├── tests/                    # correctness + smoke tests
├── benchmarks/               # end-to-end and kernel benchmarks
├── scripts/                  # build/test/profile helpers
└── docs/                     # architecture, model spec, optimization notes
```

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

## Stage 1 reference workflow

The Python reference extra pins the authoritative OpenAI CLIP revision used by
the fixture manifest. From the repository root:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev,reference]'
.venv/bin/python python/reference_clip.py \
  --model ViT-B/32 --device cpu --download-root models/openai
.venv/bin/python python/generate_test_vectors.py
```

The generator verifies the official ViT-B/32 checkpoint checksum, runs the
model in CPU FP32 mode, and replaces the pinned fixture bundle in
`artifacts/reference/`. Only that reviewed bundle is source-controlled; other
generated artifacts remain ignored. See `docs/MODEL_SPEC.md` for its observed
tensor and tolerance contract.

## Development rule

Every optimized kernel must have:

- a readable reference implementation;
- a correctness test against PyTorch or a CPU reference;
- a benchmark;
- documented launch assumptions;
- measured evidence before replacing the previous implementation.

The project intentionally follows a **correct -> benchmark -> profile -> optimize** workflow.

## Codex workflow

Open the repository in Codex terminal and begin with:

```text
Read AGENTS.md, CODEX_TASK.md, START_CODEX.md, and docs/STATUS.md completely.
Work only on the ACTIVE stage.
Use the specialist agents described in AGENTS.md.
Do not advance stages until I explicitly approve the review packet.
```

## Non-goals for the first milestone

- training;
- every historical CLIP backbone;
- distributed execution;
- custom GEMM replacing cuBLAS;
- premature abstractions.

Those may be added after ViT-B/32 inference is correct and profiled.

## Attribution

This project is inspired by the architecture of OpenAI CLIP and the kernel-development methodology popularized by Karpathy's `llm.c`. It is an independent implementation and does not vendor their source code. See `docs/REFERENCES.md`.
