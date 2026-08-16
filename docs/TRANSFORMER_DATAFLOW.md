# Transformer dataflow and logic

This document explains the intended runtime logic for one CLIP transformer block.

## Input

Let activation `x` have logical shape `[B,T,C]`.

Vision ViT-B/32 uses `T=50, C=768` after class-token insertion. The text encoder uses `T=77, C=512`. Stage 1 must verify all constants against the loaded reference.

## Pre-norm attention

```text
x ------------------------------+---------------------> residual add
                                 |                         ^
                                 v                         |
                              LayerNorm                   |
                                 |                         |
                                 v                         |
                           QKV projection                  |
                                 |                         |
               +-----------------+-----------------+       |
               v                 v                 v       |
               Q                 K                 V       |
               |                 |                 |       |
               +---- Q K^T ------+                 |       |
                         |                          |       |
                  scale by 1/sqrt(D)                |       |
                         |                          |       |
                causal mask (text only)            |       |
                         |                          |       |
                      softmax                      |       |
                         |                          |       |
                         +--------- P @ V ----------+       |
                                      |                     |
                               merge heads                  |
                                      |                     |
                               output projection -----------+
```

### Layout concern

The logical `[B,H,T,D]` representation does not require physically materializing every permutation. Stage 5 should first choose the simplest correct approach, then Stage 10 profiling may justify layout-specialized GEMMs or fused transforms.

## MLP

```text
x -----------------------------+--------------------------> residual add
                                |                              ^
                                v                              |
                             LayerNorm                         |
                                |                              |
                           GEMM C -> 4C                        |
                                |                              |
                           QuickGELU                           |
                                |                              |
                           GEMM 4C -> C -----------------------+
```

QuickGELU is elementwise and initially should be its own readable kernel. A later optimization may fuse it with a GEMM epilogue or adjacent bias operation only if measured.

## Causal mask

The text transformer must prevent position `i` from attending to future positions `j > i`. The vision transformer is non-causal.

The mask should not be repeatedly rebuilt on the device for every block. Choose a persistent representation or a fused masking rule after the composed implementation is correct.

## Buffer reuse

A block requires temporary storage for normalized activations, QKV, scores/probabilities, attention output, and MLP hidden activations. Stage 6 should document exact lifetimes and determine which buffers can alias safely. No alias may destroy data still needed by a residual path.
