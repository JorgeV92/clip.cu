# Model specification — OpenAI CLIP ViT-B/32

## Stage 1 evidence

This document freezes the Stage 1 CPU FP32 reference observed in
[`vit_b32_reference.json`](../artifacts/reference/vit_b32_reference.json) and
[`vit_b32_reference.npz`](../artifacts/reference/vit_b32_reference.npz). The
JSON manifest is the exhaustive machine-readable inventory; the tables below
summarize it without replacing its 302 parameter records or 39 capture records.

Stage 2 owns the binary checkpoint schema. Stage 1 `canonical_name` values are
semantic names and are identical to upstream names; they are not numeric
checkpoint tensor ids.

### Reference provenance

| Field | Observed value |
|---|---|
| implementation | OpenAI CLIP package 1.0 from `openai/CLIP` |
| installed and expected revision | `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` (match verified) |
| checkpoint | `models/openai/ViT-B-32.pt`, 353,976,522 bytes |
| checkpoint SHA-256 | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |
| load mode | `clip.load(checkpoint_path, device="cpu", jit=False)` followed by evaluation-only capture |
| execution | CPU FP32; deterministic algorithms enabled; 4 intra-op and 8 inter-op threads |
| environment | Python 3.12.4, PyTorch 2.6.0, NumPy 1.26.4, macOS 26.0.1 arm64 |
| generated | `2026-08-16T05:25:11.085710+00:00` |
| archive | `artifacts/reference/vit_b32_reference.npz`, 8,751,358 bytes, 39 arrays |
| archive SHA-256 | `3de2b659b61ed02fdb2e9ce479654e5a6a6693684d5ba6c0bb88a83b1bf1e8e6` |
| uncompressed array bytes | 9,714,060 |

The exact setup and generation workflow from the repository root is:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev,reference]'
.venv/bin/python python/reference_clip.py \
  --model ViT-B/32 --device cpu --download-root models/openai
.venv/bin/python python/generate_test_vectors.py \
  --checkpoint models/openai/ViT-B-32.pt \
  --out-dir artifacts/reference
```

The `reference` optional dependency pins OpenAI CLIP to the revision above.
The manifest records the concrete Python, PyTorch, and NumPy versions that
produced this fixture; a different environment must compare numerically rather
than assume bitwise identity.

An independent repeat used the same generator command with
`--out-dir artifacts/reference-repeat`. All 39 arrays matched with
`np.array_equal`, and both compressed NPZ archives had the SHA-256 above. JSON
fields also matched after excluding only the generation timestamp and command;
the recorded output-archive hash and size matched. This is exact repeatability
evidence for the recorded environment, not a cross-platform bitwise guarantee.

## Symbols and fixture layouts

| Symbol | Meaning | Observed ViT-B/32 value |
|---|---|---:|
| `N_i` | fixture image batch | 1 |
| `N_t` | fixture text batch | 2 |
| `C_v` | vision transformer width | 768 |
| `C_t` | text transformer width | 512 |
| `E` | shared embedding width | 512 |
| `T_v` | vision sequence length including class token | 50 |
| `T_t` | text context length | 77 |
| `H_v`, `H_t` | vision and text head counts | 12, 8 |
| `D_v`, `D_t` | vision and text head widths | 64, 64 |

All saved arrays are NumPy C-order. Images use `[N,C,H,W]`; transformer
activations use `[B,T,C]`; attention probabilities use `[B,H,T,T]`; per-head
context uses `[B,H,T,D]`; final features use `[B,E]`; logits per image use
`[N_i,N_t]`.

OpenAI CLIP transformer modules internally consume `[T,B,C]`. The harness
transposes direct transformer-hook values to `[B,T,C]` before saving them. Q, K,
and V fixtures are the post-linear projections before the head reshape and are
stored only as `[B,T,C]`. There are no saved Q/K/V `[B,H,T,D]` head-view arrays
and no saved attention-score array. The only `[B,H,T,D]` fixture is the
probability-weighted value context.

## Observed model configuration

| Property | Observed value |
|---|---:|
| model | `ViT-B/32` |
| image resolution | 224 |
| patch projection | kernel `[32,32]`, stride `[32,32]`, padding `[0,0]`, dilation `[1,1]`, groups 1, zero-padding mode, no bias |
| patch grid | 7 x 7 |
| vision sequence length | 50 |
| vision width / blocks / heads / head width | 768 / 12 / 12 / 64 |
| vision MLP hidden width | 3,072 |
| vocabulary size | 49,408 |
| text context length | 77 |
| text width / blocks / heads / head width | 512 / 12 / 8 / 64 |
| text MLP hidden width | 2,048 |
| shared embedding width | 512 |
| LayerNorm epsilon | `1e-5` |
| attention dropout in evaluation | `0.0` |
| text attention mask | additive causal mask, `-inf` above the diagonal |
| named parameters | 302, all FP32 |
| parameter elements | 151,277,313 |
| parameter bytes | 605,109,252 |

## Deterministic input provenance

The image is synthetic model-ready input, not the result of PIL preprocessing:

```text
image = 2 * torch.rand([1,3,224,224], generator=local_cpu_generator) - 1
seed = 20260815
range = [-1, 1)
```

The dedicated CPU generator leaves the global torch RNG state unchanged. No
resize, crop, channel conversion, or CLIP mean/std normalization is applied.

Text was tokenized with `clip.tokenize(context_length=77, truncate=False)`:

| Batch row | Prompt | Non-padding ids | EOT index |
|---:|---|---|---:|
| 0 | `a diagram of a GPU` | `[49406, 320, 22697, 539, 320, 38561, 49407]` | 6 |
| 1 | `a photo of a small dog` | `[49406, 320, 1125, 539, 320, 2442, 1929, 49407]` | 7 |

The saved token tensor is int32 `[2,77]`, padded with zeroes. The saved EOT
indices are int64 `[2]` and reproduce upstream `argmax(token_ids, axis=-1)`.

## Observed encoder contracts

### Image encoder

| Operation | Logical output | Semantics |
|---|---|---|
| model-ready input | `[N_i,3,224,224]` | FP32 channel-first image |
| patch projection | `[N_i,768,7,7]` | convolution with the complete geometry recorded above |
| flatten and transpose patches | `[N_i,49,768]` | row-major patch-token order |
| prepend class and add position | `[N_i,50,768]` | captured before `visual.ln_pre` |
| `visual.ln_pre` | `[N_i,50,768]` | transformer input |
| 12 residual attention blocks | `[N_i,50,768]` | non-causal attention |
| select token 0 and `visual.ln_post` | `[N_i,768]` | unprojected final image feature |
| multiply by `visual.proj` | `[N_i,512]` | raw `encode_image` feature |
| L2 normalize | `[N_i,512]` | image embedding used by similarity |

### Text encoder

| Operation | Logical output | Semantics |
|---|---|---|
| token ids | `[N_t,77]` | OpenAI tokenizer ids |
| token plus position embeddings | `[N_t,77,512]` | pre-transformer tokens |
| 12 residual attention blocks | `[N_t,77,512]` | causal attention |
| `ln_final` | `[N_t,77,512]` | normalized complete sequence |
| select EOT row | `[N_t,512]` | upstream argmax-selected position |
| multiply by `text_projection` | `[N_t,512]` | raw `encode_text` feature |
| L2 normalize | `[N_t,512]` | text embedding used by similarity |

The argmax selection is observed upstream behavior, not a general tokenizer
promise. Consumers should use the manifest's token ids and EOT indices.

## Residual attention block contract

For logical input `x` shaped `[B,T,C]`:

```text
u1 = ln_1(x)
a  = attention(u1)
x1 = x + a
u2 = ln_2(x1)
h1 = c_fc(u2)
h2 = h1 * sigmoid(1.702 * h1)
m  = c_proj(h2)
y  = x1 + m
```

The fixture derivation exposes attention as:

```text
qkv = linear(u1, in_proj_weight, in_proj_bias)
q, k, v = split(qkv, 3, along=width)       # saved [B,T,C]
qh, kh, vh = transient head views           # [B,H,T,D], not saved
scores = (qh @ transpose(kh)) / sqrt(D)      # not saved
scores += causal_mask                        # text only
probabilities = softmax(scores, key_token)   # saved [B,H,T,T]
context = probabilities @ vh                 # saved [B,H,T,D]
merged = merge_heads(context)
attention_output = linear(merged, out_proj_weight, out_proj_bias)
```

Packed projection rows are Q, then K, then V. Saved Q/K/V are post-linear and
pre-scaling. Probabilities are post-mask and post-softmax. Saved attention output
is post-`out_proj` and pre-residual.

The fixture selects image block 0 and text block 0, representing respectively
non-causal and causal attention. Final features still come after all 12 blocks.

## Observed capture inventory

The NPZ contains exactly these 39 arrays. Every semantic name equals its NPZ
key, and every floating-point capture has `atol=1e-5`, `rtol=1e-5`, and relative
error denominator floor `1e-12`. Integer arrays require exact equality.

| Name | Shape | Dtype | Layout | Boundary |
|---|---:|---|---|---|
| `image.input` | `[1,3,224,224]` | float32 | NCHW | deterministic model input |
| `text.token_ids` | `[2,77]` | int32 | BT | tokenizer output |
| `text.eot_indices` | `[2]` | int64 | B | argmax positions |
| `image.patch_projection` | `[1,768,7,7]` | float32 | NCHW | `visual.conv1` output |
| `image.pre_transformer_tokens` | `[1,50,768]` | float32 | BTC | before `visual.ln_pre` |
| `image.ln_pre` | `[1,50,768]` | float32 | BTC | `visual.ln_pre` output |
| `image.block0.ln1` | `[1,50,768]` | float32 | BTC | block 0 `ln_1` output |
| `image.block0.attention.q` | `[1,50,768]` | float32 | BTC | Q projection before head reshape |
| `image.block0.attention.k` | `[1,50,768]` | float32 | BTC | K projection before head reshape |
| `image.block0.attention.v` | `[1,50,768]` | float32 | BTC | V projection before head reshape |
| `image.block0.attention.probabilities` | `[1,12,50,50]` | float32 | BHSS | post-softmax probabilities |
| `image.block0.attention.context` | `[1,12,50,64]` | float32 | BHSD | per-head context |
| `image.block0.attention.output` | `[1,50,768]` | float32 | BTC | post-`out_proj`, pre-residual |
| `image.block0.ln2` | `[1,50,768]` | float32 | BTC | block 0 `ln_2` output |
| `image.block0.mlp.fc1` | `[1,50,3072]` | float32 | BTC_hidden | MLP expansion output |
| `image.block0.mlp.quick_gelu` | `[1,50,3072]` | float32 | BTC_hidden | QuickGELU output |
| `image.block0.mlp.fc2` | `[1,50,768]` | float32 | BTC | MLP contraction, pre-residual |
| `text.pre_transformer_tokens` | `[2,77,512]` | float32 | BTC | position-added text tokens |
| `text.block0.ln1` | `[2,77,512]` | float32 | BTC | block 0 `ln_1` output |
| `text.block0.attention.q` | `[2,77,512]` | float32 | BTC | Q projection before head reshape |
| `text.block0.attention.k` | `[2,77,512]` | float32 | BTC | K projection before head reshape |
| `text.block0.attention.v` | `[2,77,512]` | float32 | BTC | V projection before head reshape |
| `text.block0.attention.probabilities` | `[2,8,77,77]` | float32 | BHSS | post-causal-mask softmax |
| `text.block0.attention.context` | `[2,8,77,64]` | float32 | BHSD | per-head context |
| `text.block0.attention.output` | `[2,77,512]` | float32 | BTC | post-`out_proj`, pre-residual |
| `text.block0.ln2` | `[2,77,512]` | float32 | BTC | block 0 `ln_2` output |
| `text.block0.mlp.fc1` | `[2,77,2048]` | float32 | BTC_hidden | MLP expansion output |
| `text.block0.mlp.quick_gelu` | `[2,77,2048]` | float32 | BTC_hidden | QuickGELU output |
| `text.block0.mlp.fc2` | `[2,77,512]` | float32 | BTC | MLP contraction, pre-residual |
| `image.final.ln_post` | `[1,768]` | float32 | BC | post-final-LayerNorm class token |
| `image.raw_features` | `[1,512]` | float32 | BE | raw projected image feature |
| `text.final.ln_final` | `[2,77,512]` | float32 | BTC | complete post-`ln_final` sequence |
| `text.final.eot_feature` | `[2,512]` | float32 | BC | gathered pre-projection EOT feature |
| `text.raw_features` | `[2,512]` | float32 | BE | raw projected text features |
| `image.normalized_features` | `[1,512]` | float32 | BE | normalized image feature |
| `text.normalized_features` | `[2,512]` | float32 | BE | normalized text features |
| `similarity.logit_scale` | `[]` | float32 | scalar | exponentiated learned scale |
| `similarity.logits_per_image` | `[1,2]` | float32 | `N_i,N_t` | direct model forward output |
| `similarity.logits_per_text` | `[2,1]` | float32 | `N_t,N_i` | direct model forward output |

Q/K/V, probabilities, and context are derived from captured `ln1` plus the
selected block parameters. The projected attention output is captured directly
from upstream multi-head attention and validates the derived path.

## Parameter inventory

The manifest contains one record for every `model.named_parameters()` result in
iteration order. All 302 canonical and upstream names are unique and identical.
Each record contains index, canonical/upstream name, torch and NumPy dtype,
exact shape, element size/count, byte count, semantic role, observed source
layout, and expected runtime logical layout.

`{i}` below expands over observed block indices 0 through 11. The full JSON,
not this family summary, is the authoritative per-tensor table.

| Canonical/upstream family | Observed shape | Semantic/source layout | Expected runtime logical layout |
|---|---:|---|---|
| `positional_embedding` | `[77,512]` | text positions `[token,channel]` | row-major `[token,channel]` |
| `text_projection` | `[512,512]` | output projection `[in,out]` | matrix `[in,out]` |
| `logit_scale` | `[]` | learned log scale | scalar |
| `visual.class_embedding` | `[768]` | class embedding `[channel]` | vector `[channel]` |
| `visual.positional_embedding` | `[50,768]` | vision positions `[token,channel]` | row-major `[token,channel]` |
| `visual.proj` | `[768,512]` | output projection `[in,out]` | matrix `[in,out]` |
| `visual.conv1.weight` | `[768,3,32,32]` | patch projection OIHW | `[out,in,kernel_h,kernel_w]` |
| `visual.ln_pre.{weight,bias}` | `[768]` | LayerNorm `[channel]` | vector `[channel]` |
| `visual.transformer.resblocks.{i}.attn.in_proj_weight` | `[2304,768]` | packed Q/K/V `[Q_out;K_out;V_out,in]` | same logical matrix |
| `visual.transformer.resblocks.{i}.attn.in_proj_bias` | `[2304]` | packed Q/K/V `[Q;K;V]` | same logical vector |
| `visual.transformer.resblocks.{i}.attn.out_proj.weight` | `[768,768]` | linear `[out,in]` | matrix `[out,in]` |
| `visual.transformer.resblocks.{i}.attn.out_proj.bias` | `[768]` | bias `[out]` | vector `[out]` |
| `visual.transformer.resblocks.{i}.ln_{1,2}.{weight,bias}` | `[768]` | LayerNorm `[channel]` | vector `[channel]` |
| `visual.transformer.resblocks.{i}.mlp.c_fc.weight` | `[3072,768]` | linear `[out,in]` | matrix `[out,in]` |
| `visual.transformer.resblocks.{i}.mlp.c_fc.bias` | `[3072]` | bias `[out]` | vector `[out]` |
| `visual.transformer.resblocks.{i}.mlp.c_proj.weight` | `[768,3072]` | linear `[out,in]` | matrix `[out,in]` |
| `visual.transformer.resblocks.{i}.mlp.c_proj.bias` | `[768]` | bias `[out]` | vector `[out]` |
| `visual.ln_post.{weight,bias}` | `[768]` | LayerNorm `[channel]` | vector `[channel]` |
| `transformer.resblocks.{i}.attn.in_proj_weight` | `[1536,512]` | packed Q/K/V `[Q_out;K_out;V_out,in]` | same logical matrix |
| `transformer.resblocks.{i}.attn.in_proj_bias` | `[1536]` | packed Q/K/V `[Q;K;V]` | same logical vector |
| `transformer.resblocks.{i}.attn.out_proj.weight` | `[512,512]` | linear `[out,in]` | matrix `[out,in]` |
| `transformer.resblocks.{i}.attn.out_proj.bias` | `[512]` | bias `[out]` | vector `[out]` |
| `transformer.resblocks.{i}.ln_{1,2}.{weight,bias}` | `[512]` | LayerNorm `[channel]` | vector `[channel]` |
| `transformer.resblocks.{i}.mlp.c_fc.weight` | `[2048,512]` | linear `[out,in]` | matrix `[out,in]` |
| `transformer.resblocks.{i}.mlp.c_fc.bias` | `[2048]` | bias `[out]` | vector `[out]` |
| `transformer.resblocks.{i}.mlp.c_proj.weight` | `[512,2048]` | linear `[out,in]` | matrix `[out,in]` |
| `transformer.resblocks.{i}.mlp.c_proj.bias` | `[512]` | bias `[out]` | vector `[out]` |
| `token_embedding.weight` | `[49408,512]` | lookup table `[token_id,channel]` | row-major `[token_id,channel]` |
| `ln_final.{weight,bias}` | `[512]` | LayerNorm `[channel]` | vector `[channel]` |

## Similarity and observed representative values

```text
I = image_features / norm(image_features, axis=embedding)
T = text_features  / norm(text_features, axis=embedding)
scale = exp(logit_scale)
logits_per_image = scale * I @ transpose(T)
logits_per_text = transpose(logits_per_image)
```

| Observation | NPZ value |
|---|---|
| image normalized-feature norm | `[1.0]` |
| text normalized-feature norms | `[1.0, 0.9999998807907104]` |
| exponentiated logit scale | `100.00000762939453` |
| logits per image | `[[23.511741638183594, 21.706743240356445]]` |
| logits per text | `[[23.511741638183594], [21.706743240356445]]` |

Rounded to six decimals, the representative image logits are
`[[23.511742, 21.706743]]`.

## FP32 comparison and validation

All floating-point fixtures are FP32 and use:

```text
abs(actual - reference) <= 1e-5 + 1e-5 * abs(reference)
max_relative_error denominator = max(abs(reference), 1e-12)
```

Integer fixtures require exact equality. Diagnostics record maximum absolute
and maximum relative error even when the combined elementwise criterion passes.

| Validation | Shape | Max absolute error | Max relative error | Result |
|---|---:|---:|---:|---|
| image block 0 reconstructed attention vs upstream MHA output | `[1,50,768]` | `5.960464477539062e-7` | `0.0021559172309935093` | pass |
| text block 0 reconstructed attention vs upstream MHA output | `[2,77,512]` | `1.4901161193847656e-7` | `0.002831990597769618` | pass |
| reconstructed normalized-feature logits vs model forward | `[1,2]` | `0.0` | `0.0` | pass |
| logits-per-text transpose | `[2,1]` | `0.0` | `0.0` | exact |

The attention maximum relative errors occur at very small reference values;
the combined absolute-plus-relative criterion passes. These recorded errors are
not silently replaced by a relative-only claim.

Recomputing each saved per-head context as `probabilities @ value_heads` with
NumPy measured maximum absolute and relative error `0.0` in the recorded
environment. The CPU test allows `atol=1e-6`, `rtol=1e-6` so a different BLAS
reduction order does not turn that invariant into a bitwise portability claim.
