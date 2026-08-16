"""Authoritative OpenAI CLIP reference and Stage 1 fixture capture helpers.

The module deliberately imports neither PyTorch nor OpenAI CLIP at import time.
That keeps the repository's lightweight tooling usable without the optional
reference dependencies installed.
"""

from __future__ import annotations

import argparse
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


DEFAULT_MODEL_NAME = "ViT-B/32"
DEFAULT_PROMPTS = (
    "a diagram of a GPU",
    "a photo of a small dog",
)


class ReferenceDependencyError(RuntimeError):
    """Raised when the optional authoritative-reference stack is unavailable."""


@dataclass(frozen=True)
class LoadedReference:
    """The upstream model together with its preprocessing callable."""

    model: Any
    preprocess: Any


@dataclass(frozen=True)
class ReferenceCapture:
    """Arrays from one upstream forward pass and its validation evidence."""

    arrays: dict[str, Any]
    capture_metadata: list[dict[str, Any]]
    validations: dict[str, dict[str, Any]]


def _import_reference_dependencies() -> tuple[Any, Any]:
    try:
        torch = importlib.import_module("torch")
        clip_module = importlib.import_module("clip")
    except (ImportError, ModuleNotFoundError) as exc:
        raise ReferenceDependencyError(
            "OpenAI CLIP reference dependencies are missing. Install the "
            "'reference' optional dependencies (OpenAI CLIP and PyTorch)."
        ) from exc
    return torch, clip_module


def import_reference_dependencies() -> tuple[Any, Any]:
    """Import and return the optional PyTorch/OpenAI CLIP reference stack."""

    return _import_reference_dependencies()


def load_reference_model(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    device: str = "cpu",
    download_root: str | Path | None = None,
) -> LoadedReference:
    """Load the authoritative non-JIT OpenAI CLIP model in evaluation mode."""

    _, clip_module = _import_reference_dependencies()
    kwargs: dict[str, Any] = {"device": device, "jit": False}
    if download_root is not None:
        kwargs["download_root"] = str(download_root)
    model, preprocess = clip_module.load(model_name, **kwargs)
    model.eval()
    return LoadedReference(model=model, preprocess=preprocess)


def _normalized_dtype_name(dtype: Any) -> str:
    name = str(dtype)
    return name.removeprefix("torch.")


def _parameter_semantics(name: str) -> tuple[str, str, str]:
    """Return role, observed source layout, and future logical layout."""

    if name.endswith("attn.in_proj_weight"):
        return (
            "packed query/key/value projection weight",
            "[Q_out; K_out; V_out, in]",
            "matrix [Q_out; K_out; V_out, in]",
        )
    if name.endswith("attn.in_proj_bias"):
        return (
            "packed query/key/value projection bias",
            "[Q; K; V]",
            "vector [Q; K; V]",
        )
    if name.endswith("attn.out_proj.weight") or name.endswith("mlp.c_fc.weight") or name.endswith(
        "mlp.c_proj.weight"
    ):
        return "linear weight", "[out, in]", "matrix [out, in]"
    if name == "visual.conv1.weight":
        return "image patch projection weight", "OIHW", "[out, in, kernel_h, kernel_w]"
    if name in {"visual.proj", "text_projection"}:
        return "encoder output projection", "[in, out]", "matrix [in, out]"
    if name in {"visual.positional_embedding", "positional_embedding"}:
        return "positional embedding", "[token, channel]", "row-major [token, channel]"
    if name == "token_embedding.weight":
        return "token embedding table", "[token_id, channel]", "row-major [token_id, channel]"
    if name == "visual.class_embedding":
        return "vision class embedding", "[channel]", "vector [channel]"
    if name == "logit_scale":
        return "log similarity scale", "scalar", "scalar"
    if ".ln_" in name or name.startswith("ln_final.") or name.startswith("visual.ln_"):
        return "LayerNorm affine parameter", "[channel]", "vector [channel]"
    if name.endswith("bias"):
        return "bias", "[out]", "vector [out]"
    return "model parameter", "observed PyTorch dimension order", "preserve observed order"


def inventory_parameters(model: Any) -> list[dict[str, Any]]:
    """Inventory every named parameter in upstream iteration order."""

    inventory: list[dict[str, Any]] = []
    for index, (name, parameter) in enumerate(model.named_parameters()):
        shape = [int(dimension) for dimension in parameter.shape]
        element_count = int(parameter.numel())
        element_size = int(parameter.element_size())
        role, source_layout, runtime_layout = _parameter_semantics(name)
        inventory.append(
            {
                "index": index,
                "name": name,
                "canonical_name": name,
                "upstream_name": name,
                "shape": shape,
                "dtype": _normalized_dtype_name(parameter.dtype),
                "torch_dtype": str(parameter.dtype),
                "element_count": element_count,
                "element_size": element_size,
                "byte_count": element_count * element_size,
                "semantic_role": role,
                "source_layout": source_layout,
                "runtime_logical_layout": runtime_layout,
            }
        )
    return inventory


def make_deterministic_image(
    torch: Any,
    *,
    resolution: int,
    batch_size: int = 1,
    seed: int = 20260815,
) -> Any:
    """Create a synthetic FP32 NCHW input without touching global RNG state."""

    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    image = torch.rand(
        (batch_size, 3, resolution, resolution),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return image.mul(2.0).sub(1.0)


def tokenize_prompts(
    clip_module: Any,
    prompts: Sequence[str],
    *,
    context_length: int,
) -> Any:
    """Tokenize prompts in their supplied order and enforce the model context."""

    prompt_list = list(prompts)
    if not prompt_list:
        raise ValueError("prompts must contain at least one string")
    if any(not isinstance(prompt, str) for prompt in prompt_list):
        raise TypeError("every prompt must be a string")
    if context_length <= 0:
        raise ValueError(f"context_length must be positive, got {context_length}")
    tokens = clip_module.tokenize(
        prompt_list,
        context_length=context_length,
        truncate=False,
    )
    expected_shape = (len(prompt_list), context_length)
    actual_shape = tuple(int(dimension) for dimension in tokens.shape)
    if actual_shape != expected_shape:
        raise ValueError(f"token tensor shape {actual_shape} does not match {expected_shape}")
    return tokens


def infer_model_config(model: Any, *, model_name: str = DEFAULT_MODEL_NAME) -> dict[str, Any]:
    """Derive the ViT/text configuration from the loaded model object."""

    visual = model.visual
    vision_blocks = visual.transformer.resblocks
    text_blocks = model.transformer.resblocks
    vision_width = int(visual.conv1.out_channels)
    text_width = int(model.token_embedding.embedding_dim)
    image_resolution = int(visual.input_resolution)
    patch_kernel = [int(dimension) for dimension in visual.conv1.kernel_size]
    patch_stride = [int(dimension) for dimension in visual.conv1.stride]
    patch_padding = [int(dimension) for dimension in visual.conv1.padding]
    patch_dilation = [int(dimension) for dimension in visual.conv1.dilation]
    if len(patch_kernel) != 2 or patch_kernel[0] != patch_kernel[1]:
        raise ValueError(f"expected a square 2-D patch kernel, got {patch_kernel}")
    patch_size = patch_kernel[0]
    return {
        "model_name": model_name,
        "embed_dim": int(model.text_projection.shape[1]),
        "image_resolution": image_resolution,
        "vision_patch_size": patch_size,
        "vision_patch_kernel": patch_kernel,
        "vision_patch_stride": patch_stride,
        "vision_patch_padding": patch_padding,
        "vision_patch_dilation": patch_dilation,
        "vision_patch_groups": int(visual.conv1.groups),
        "vision_patch_padding_mode": str(visual.conv1.padding_mode),
        "vision_grid_size": image_resolution // patch_size,
        "vision_sequence_length": int(visual.positional_embedding.shape[0]),
        "vision_width": vision_width,
        "vision_layers": len(vision_blocks),
        "vision_heads": int(vision_blocks[0].attn.num_heads),
        "vision_head_width": vision_width // int(vision_blocks[0].attn.num_heads),
        "vision_mlp_width": int(vision_blocks[0].mlp.c_fc.out_features),
        "context_length": int(model.context_length),
        "vocab_size": int(model.vocab_size),
        "text_width": text_width,
        "text_layers": len(text_blocks),
        "text_heads": int(text_blocks[0].attn.num_heads),
        "text_head_width": text_width // int(text_blocks[0].attn.num_heads),
        "text_mlp_width": int(text_blocks[0].mlp.c_fc.out_features),
        "layer_norm_epsilon": float(model.ln_final.eps),
        "attention_dropout_evaluation": float(text_blocks[0].attn.dropout),
        "patch_projection_bias": visual.conv1.bias is not None,
        "text_attention_mask": "additive causal, -inf above diagonal",
    }


def _to_cpu_tensor(tensor: Any, *, transformer_layout: bool = False) -> Any:
    if transformer_layout:
        if tensor.ndim != 3:
            raise ValueError(
                f"transformer tensor must have rank 3 [T, B, C], got {tuple(tensor.shape)}"
            )
        tensor = tensor.permute(1, 0, 2)
    if tensor.is_floating_point():
        tensor = tensor.to(dtype=importlib.import_module("torch").float32)
    return tensor.detach().cpu().contiguous().clone()


class _HookCollector:
    """Own temporary hooks and remove them even when the upstream forward fails."""

    def __init__(self) -> None:
        self.tensors: dict[str, Any] = {}
        self._handles: list[Any] = []

    def _save(self, name: str, value: Any, *, transformer_layout: bool) -> None:
        if name in self.tensors:
            raise RuntimeError(f"capture hook fired more than once for {name}")
        self.tensors[name] = _to_cpu_tensor(value, transformer_layout=transformer_layout)

    def output(
        self,
        module: Any,
        name: str,
        *,
        transformer_layout: bool = False,
        select: Callable[[Any], Any] | None = None,
    ) -> None:
        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            value = select(output) if select is not None else output
            self._save(name, value, transformer_layout=transformer_layout)

        self._handles.append(module.register_forward_hook(hook))

    def input(
        self,
        module: Any,
        name: str,
        *,
        transformer_layout: bool = False,
    ) -> None:
        def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            if not inputs:
                raise RuntimeError(f"capture hook for {name} received no positional input")
            self._save(name, inputs[0], transformer_layout=transformer_layout)

        self._handles.append(module.register_forward_pre_hook(hook))

    def close(self) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> _HookCollector:
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.close()


def _attention_reconstruction(
    torch: Any,
    normalized_input_btc: Any,
    block: Any,
) -> dict[str, Any]:
    """Derive hidden MHA boundaries from a captured normalized block input."""

    attn = block.attn
    width = int(normalized_input_btc.shape[-1])
    heads = int(attn.num_heads)
    if width % heads != 0:
        raise ValueError(f"attention width {width} is not divisible by {heads} heads")
    head_width = width // heads

    packed = torch.nn.functional.linear(
        normalized_input_btc,
        attn.in_proj_weight,
        attn.in_proj_bias,
    )
    query, key, value = packed.split(width, dim=-1)

    def split_heads(tensor: Any) -> Any:
        batch, tokens, _ = tensor.shape
        return tensor.reshape(batch, tokens, heads, head_width).permute(0, 2, 1, 3)

    query_heads = split_heads(query)
    key_heads = split_heads(key)
    value_heads = split_heads(value)
    scores = torch.matmul(query_heads * (1.0 / math.sqrt(head_width)), key_heads.transpose(-2, -1))
    if block.attn_mask is not None:
        mask = block.attn_mask.to(device=scores.device, dtype=scores.dtype)
        if tuple(mask.shape) != tuple(scores.shape[-2:]):
            raise ValueError(
                f"attention mask shape {tuple(mask.shape)} does not match scores "
                f"{tuple(scores.shape[-2:])}"
            )
        scores = scores + mask.reshape(1, 1, *mask.shape)
    probabilities = torch.softmax(scores, dim=-1)
    context = torch.matmul(probabilities, value_heads)
    merged = context.permute(0, 2, 1, 3).contiguous().reshape(
        normalized_input_btc.shape[0], normalized_input_btc.shape[1], width
    )
    projected = torch.nn.functional.linear(
        merged,
        attn.out_proj.weight,
        attn.out_proj.bias,
    )
    return {
        "q": query,
        "k": key,
        "v": value,
        "probabilities": probabilities,
        "context": context,
        "output": projected,
    }


def _comparison_metrics(
    actual: Any,
    expected: Any,
    *,
    atol: float,
    rtol: float,
    relative_floor: float,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    if not all(math.isfinite(value) for value in (atol, rtol, relative_floor)):
        raise ValueError("comparison tolerances must be finite")
    if atol < 0.0 or rtol < 0.0 or relative_floor <= 0.0:
        raise ValueError("comparison tolerances must be non-negative and floor must be positive")
    if tuple(actual.shape) != tuple(expected.shape):
        raise ValueError(
            f"comparison shape mismatch: actual {tuple(actual.shape)}, "
            f"expected {tuple(expected.shape)}"
        )
    difference = (actual - expected).abs()
    denominator = expected.abs().clamp_min(relative_floor)
    max_abs = float(difference.max().item()) if difference.numel() else 0.0
    max_rel = float((difference / denominator).max().item()) if difference.numel() else 0.0
    passed = bool(torch.allclose(actual, expected, atol=atol, rtol=rtol))
    return {
        "shape": [int(dimension) for dimension in actual.shape],
        "atol": atol,
        "rtol": rtol,
        "relative_error_denominator_floor": relative_floor,
        "max_absolute_error": max_abs,
        "max_relative_error": max_rel,
        "passed": passed,
    }


def _capture_description(name: str) -> tuple[str, str, str]:
    """Return logical layout, semantics, and provenance for a capture name."""

    exact = {
        "image.input": (
            "NCHW",
            "synthetic deterministic model-input tensor; no image preprocessor applied",
            "local torch.Generator on CPU",
        ),
        "text.token_ids": (
            "BT",
            "OpenAI CLIP tokenizer ids, including SOT/EOT and padding",
            "openai/CLIP clip.tokenize",
        ),
        "text.eot_indices": (
            "B",
            "EOT row selected by upstream argmax(token_ids) behavior",
            "argmax over text.token_ids",
        ),
        "image.patch_projection": (
            "NCHW",
            "stride-32 convolutional patch projection before flattening",
            "forward hook: visual.conv1",
        ),
        "image.pre_transformer_tokens": (
            "BTC",
            "class and patch tokens after positional addition, before visual ln_pre",
            "forward pre-hook: visual.ln_pre",
        ),
        "image.ln_pre": (
            "BTC",
            "visual pre-transformer LayerNorm output",
            "forward hook: visual.ln_pre",
        ),
        "text.pre_transformer_tokens": (
            "BTC",
            "token embeddings after positional addition, before text transformer",
            "forward pre-hook: transformer, transposed from TBC",
        ),
        "image.final.ln_post": (
            "BC",
            "selected visual class token after final LayerNorm, before projection",
            "forward hook: visual.ln_post",
        ),
        "image.raw_features": (
            "BE",
            "raw projected encode_image feature",
            "forward hook: visual",
        ),
        "text.final.ln_final": (
            "BTC",
            "complete text sequence after final LayerNorm",
            "forward hook: ln_final",
        ),
        "text.final.eot_feature": (
            "BC",
            "selected post-ln_final EOT feature before text projection",
            "ln_final output gathered at text.eot_indices",
        ),
        "text.raw_features": (
            "BE",
            "raw projected encode_text feature",
            "EOT feature matrix-multiplied by text_projection",
        ),
        "image.normalized_features": (
            "BE",
            "L2-normalized image feature used for similarity",
            "upstream forward equation applied to image.raw_features",
        ),
        "text.normalized_features": (
            "BE",
            "L2-normalized text feature used for similarity",
            "upstream forward equation applied to text.raw_features",
        ),
        "similarity.logit_scale": (
            "scalar",
            "exponentiated learned logit scale",
            "exp(model.logit_scale)",
        ),
        "similarity.logits_per_image": (
            "N_i,N_t",
            "scaled image-to-text cosine similarities",
            "direct OpenAI CLIP model forward output",
        ),
        "similarity.logits_per_text": (
            "N_t,N_i",
            "scaled text-to-image cosine similarities",
            "direct OpenAI CLIP model forward output",
        ),
    }
    if name in exact:
        return exact[name]
    if ".attention.probabilities" in name:
        return (
            "BHSS",
            "post-mask attention probabilities, softmax along key token",
            "derived from captured ln1 output and selected block parameters",
        )
    if ".attention.context" in name:
        return (
            "BHSD",
            "per-head probability-weighted value context",
            "derived from captured attention probabilities and V",
        )
    if any(f".attention.{suffix}" in name for suffix in ("q", "k", "v")):
        return (
            "BTC",
            "packed-linear projection split before head reshape or query scaling",
            "derived from captured ln1 output and selected block parameters",
        )
    if ".attention.output" in name:
        return (
            "BTC",
            "post-out_proj attention output before residual addition",
            "forward hook: selected block attn, transposed from TBC",
        )
    if ".ln1" in name:
        return (
            "BTC",
            "selected block ln_1 output supplied to self-attention",
            "forward hook: selected block ln_1, transposed from TBC",
        )
    if ".ln2" in name:
        return (
            "BTC",
            "selected block ln_2 output supplied to the MLP",
            "forward hook: selected block ln_2, transposed from TBC",
        )
    if ".mlp.fc1" in name:
        return (
            "BTC_hidden",
            "selected block MLP expansion linear output",
            "forward hook: selected block mlp.c_fc, transposed from TBC",
        )
    if ".mlp.quick_gelu" in name:
        return (
            "BTC_hidden",
            "selected block QuickGELU output",
            "forward hook: selected block mlp.gelu, transposed from TBC",
        )
    if ".mlp.fc2" in name:
        return (
            "BTC",
            "selected block MLP contraction output before residual addition",
            "forward hook: selected block mlp.c_proj, transposed from TBC",
        )
    raise KeyError(f"no capture description registered for {name}")


def _build_capture_metadata(
    arrays: dict[str, Any],
    *,
    image_block_index: int,
    text_block_index: int,
    float_atol: float,
    float_rtol: float,
    relative_floor: float,
) -> list[dict[str, Any]]:
    metadata: list[dict[str, Any]] = []
    for name, array in arrays.items():
        layout, semantics, source = _capture_description(name)
        floating = array.dtype.kind == "f"
        tolerance = {
            "atol": float_atol if floating else 0.0,
            "rtol": float_rtol if floating else 0.0,
        }
        record: dict[str, Any] = {
            "name": name,
            "npz_key": name,
            "shape": [int(dimension) for dimension in array.shape],
            "dtype": array.dtype.name,
            "byte_count": int(array.nbytes),
            "layout": layout,
            "storage_order": "C",
            "semantics": semantics,
            "source": source,
            "tolerance": tolerance,
            "relative_error_denominator_floor": relative_floor if floating else None,
        }
        if name.startswith("image.block"):
            record["encoder"] = "image"
            record["block_index"] = image_block_index
        elif name.startswith("text.block"):
            record["encoder"] = "text"
            record["block_index"] = text_block_index
        metadata.append(record)
    return metadata


def capture_reference_activations(
    model: Any,
    image: Any,
    token_ids: Any,
    *,
    image_block_index: int = 0,
    text_block_index: int = 0,
    float_atol: float = 1.0e-5,
    float_rtol: float = 1.0e-5,
    relative_floor: float = 1.0e-12,
) -> ReferenceCapture:
    """Run one CPU FP32 upstream forward and collect the Stage 1 boundaries."""

    torch, _ = _import_reference_dependencies()
    config = infer_model_config(model)
    if not 0 <= image_block_index < config["vision_layers"]:
        raise ValueError(
            f"image_block_index must be in [0, {config['vision_layers']}), "
            f"got {image_block_index}"
        )
    if not 0 <= text_block_index < config["text_layers"]:
        raise ValueError(
            f"text_block_index must be in [0, {config['text_layers']}), got {text_block_index}"
        )
    if not all(math.isfinite(value) for value in (float_atol, float_rtol, relative_floor)):
        raise ValueError("tolerances must be finite")
    if float_atol < 0.0 or float_rtol < 0.0 or relative_floor <= 0.0:
        raise ValueError("tolerances must be non-negative and relative_floor must be positive")

    first_parameter = next(model.parameters())
    if first_parameter.device.type != "cpu":
        raise ValueError("Stage 1 reference capture requires a CPU model")
    if first_parameter.dtype != torch.float32:
        raise ValueError(
            f"Stage 1 reference capture requires FP32 parameters, got {first_parameter.dtype}"
        )
    if image.ndim != 4:
        raise ValueError(f"image must have rank 4 [N,3,H,W], got shape {tuple(image.shape)}")
    expected_image_shape = (
        int(image.shape[0]),
        3,
        config["image_resolution"],
        config["image_resolution"],
    )
    if tuple(image.shape) != expected_image_shape:
        raise ValueError(
            f"image shape {tuple(image.shape)} does not match NCHW contract {expected_image_shape}"
        )
    if image.dtype != torch.float32 or image.device.type != "cpu":
        raise ValueError("image input must be a CPU torch.float32 tensor")
    if token_ids.ndim != 2:
        raise ValueError(f"token ids must have rank 2 [B,T], got shape {tuple(token_ids.shape)}")
    expected_token_shape = (int(token_ids.shape[0]), config["context_length"])
    if tuple(token_ids.shape) != expected_token_shape:
        raise ValueError(
            f"token shape {tuple(token_ids.shape)} does not match {expected_token_shape}"
        )
    if token_ids.dtype not in {torch.int32, torch.int64} or token_ids.device.type != "cpu":
        raise ValueError("token ids must be a CPU torch.int32 or torch.int64 tensor")
    if image.shape[0] <= 0 or token_ids.shape[0] <= 0:
        raise ValueError("image and token batches must be non-empty")
    if bool(model.training):
        raise ValueError("reference model must be in evaluation mode")

    image_prefix = f"image.block{image_block_index}"
    text_prefix = f"text.block{text_block_index}"
    image_block = model.visual.transformer.resblocks[image_block_index]
    text_block = model.transformer.resblocks[text_block_index]

    with _HookCollector() as hooks:
        hooks.output(model.visual.conv1, "image.patch_projection")
        hooks.input(model.visual.ln_pre, "image.pre_transformer_tokens")
        hooks.output(model.visual.ln_pre, "image.ln_pre")
        hooks.output(
            image_block.ln_1,
            f"{image_prefix}.ln1",
            transformer_layout=True,
        )
        hooks.output(
            image_block.attn,
            f"{image_prefix}.attention.output",
            transformer_layout=True,
            select=lambda output: output[0],
        )
        hooks.output(
            image_block.ln_2,
            f"{image_prefix}.ln2",
            transformer_layout=True,
        )
        hooks.output(
            image_block.mlp.c_fc,
            f"{image_prefix}.mlp.fc1",
            transformer_layout=True,
        )
        hooks.output(
            image_block.mlp.gelu,
            f"{image_prefix}.mlp.quick_gelu",
            transformer_layout=True,
        )
        hooks.output(
            image_block.mlp.c_proj,
            f"{image_prefix}.mlp.fc2",
            transformer_layout=True,
        )
        hooks.output(model.visual.ln_post, "image.final.ln_post")
        hooks.output(model.visual, "image.raw_features")

        hooks.input(model.transformer, "text.pre_transformer_tokens", transformer_layout=True)
        hooks.output(
            text_block.ln_1,
            f"{text_prefix}.ln1",
            transformer_layout=True,
        )
        hooks.output(
            text_block.attn,
            f"{text_prefix}.attention.output",
            transformer_layout=True,
            select=lambda output: output[0],
        )
        hooks.output(
            text_block.ln_2,
            f"{text_prefix}.ln2",
            transformer_layout=True,
        )
        hooks.output(
            text_block.mlp.c_fc,
            f"{text_prefix}.mlp.fc1",
            transformer_layout=True,
        )
        hooks.output(
            text_block.mlp.gelu,
            f"{text_prefix}.mlp.quick_gelu",
            transformer_layout=True,
        )
        hooks.output(
            text_block.mlp.c_proj,
            f"{text_prefix}.mlp.fc2",
            transformer_layout=True,
        )
        hooks.output(model.ln_final, "text.final.ln_final")

        with torch.inference_mode():
            direct_logits_per_image, direct_logits_per_text = model(image, token_ids)

    required_hooks = {
        "image.patch_projection",
        "image.pre_transformer_tokens",
        "image.ln_pre",
        f"{image_prefix}.ln1",
        f"{image_prefix}.attention.output",
        f"{image_prefix}.ln2",
        f"{image_prefix}.mlp.fc1",
        f"{image_prefix}.mlp.quick_gelu",
        f"{image_prefix}.mlp.fc2",
        "image.final.ln_post",
        "image.raw_features",
        "text.pre_transformer_tokens",
        f"{text_prefix}.ln1",
        f"{text_prefix}.attention.output",
        f"{text_prefix}.ln2",
        f"{text_prefix}.mlp.fc1",
        f"{text_prefix}.mlp.quick_gelu",
        f"{text_prefix}.mlp.fc2",
        "text.final.ln_final",
    }
    missing_hooks = sorted(required_hooks - hooks.tensors.keys())
    if missing_hooks:
        raise RuntimeError(f"reference forward did not produce captures: {', '.join(missing_hooks)}")

    with torch.inference_mode():
        image_attention = _attention_reconstruction(
            torch,
            hooks.tensors[f"{image_prefix}.ln1"],
            image_block,
        )
        text_attention = _attention_reconstruction(
            torch,
            hooks.tensors[f"{text_prefix}.ln1"],
            text_block,
        )

        eot_indices = token_ids.argmax(dim=-1).to(dtype=torch.int64)
        ln_final = hooks.tensors["text.final.ln_final"]
        batch_indices = torch.arange(ln_final.shape[0], dtype=torch.int64)
        eot_features = ln_final[batch_indices, eot_indices]
        raw_text_features = eot_features @ model.text_projection.detach().cpu()
        raw_image_features = hooks.tensors["image.raw_features"]
        normalized_image = raw_image_features / raw_image_features.norm(dim=1, keepdim=True)
        normalized_text = raw_text_features / raw_text_features.norm(dim=1, keepdim=True)
        logit_scale = model.logit_scale.detach().cpu().exp()
        reconstructed_logits = logit_scale * normalized_image @ normalized_text.transpose(0, 1)
        direct_logits_per_image = _to_cpu_tensor(direct_logits_per_image)
        direct_logits_per_text = _to_cpu_tensor(direct_logits_per_text)

    validations = {
        f"{image_prefix}.attention_reconstruction": _comparison_metrics(
            image_attention["output"],
            hooks.tensors[f"{image_prefix}.attention.output"],
            atol=float_atol,
            rtol=float_rtol,
            relative_floor=relative_floor,
        ),
        f"{text_prefix}.attention_reconstruction": _comparison_metrics(
            text_attention["output"],
            hooks.tensors[f"{text_prefix}.attention.output"],
            atol=float_atol,
            rtol=float_rtol,
            relative_floor=relative_floor,
        ),
    }
    for name, validation in validations.items():
        if not validation["passed"]:
            raise RuntimeError(f"{name} failed: {validation}")

    validations["similarity.logits_reconstruction"] = _comparison_metrics(
        reconstructed_logits,
        direct_logits_per_image,
        atol=float_atol,
        rtol=float_rtol,
        relative_floor=relative_floor,
    )
    validations["similarity.transpose"] = _comparison_metrics(
        direct_logits_per_text,
        direct_logits_per_image.transpose(0, 1),
        atol=0.0,
        rtol=0.0,
        relative_floor=relative_floor,
    )
    if not all(validation["passed"] for validation in validations.values()):
        raise RuntimeError(f"reference functional-boundary validation failed: {validations}")

    tensors: dict[str, Any] = {
        "image.input": _to_cpu_tensor(image),
        "text.token_ids": _to_cpu_tensor(token_ids),
        "text.eot_indices": _to_cpu_tensor(eot_indices),
        "image.patch_projection": hooks.tensors["image.patch_projection"],
        "image.pre_transformer_tokens": hooks.tensors["image.pre_transformer_tokens"],
        "image.ln_pre": hooks.tensors["image.ln_pre"],
        f"{image_prefix}.ln1": hooks.tensors[f"{image_prefix}.ln1"],
        f"{image_prefix}.attention.q": image_attention["q"],
        f"{image_prefix}.attention.k": image_attention["k"],
        f"{image_prefix}.attention.v": image_attention["v"],
        f"{image_prefix}.attention.probabilities": image_attention["probabilities"],
        f"{image_prefix}.attention.context": image_attention["context"],
        f"{image_prefix}.attention.output": hooks.tensors[f"{image_prefix}.attention.output"],
        f"{image_prefix}.ln2": hooks.tensors[f"{image_prefix}.ln2"],
        f"{image_prefix}.mlp.fc1": hooks.tensors[f"{image_prefix}.mlp.fc1"],
        f"{image_prefix}.mlp.quick_gelu": hooks.tensors[
            f"{image_prefix}.mlp.quick_gelu"
        ],
        f"{image_prefix}.mlp.fc2": hooks.tensors[f"{image_prefix}.mlp.fc2"],
        "text.pre_transformer_tokens": hooks.tensors["text.pre_transformer_tokens"],
        f"{text_prefix}.ln1": hooks.tensors[f"{text_prefix}.ln1"],
        f"{text_prefix}.attention.q": text_attention["q"],
        f"{text_prefix}.attention.k": text_attention["k"],
        f"{text_prefix}.attention.v": text_attention["v"],
        f"{text_prefix}.attention.probabilities": text_attention["probabilities"],
        f"{text_prefix}.attention.context": text_attention["context"],
        f"{text_prefix}.attention.output": hooks.tensors[f"{text_prefix}.attention.output"],
        f"{text_prefix}.ln2": hooks.tensors[f"{text_prefix}.ln2"],
        f"{text_prefix}.mlp.fc1": hooks.tensors[f"{text_prefix}.mlp.fc1"],
        f"{text_prefix}.mlp.quick_gelu": hooks.tensors[f"{text_prefix}.mlp.quick_gelu"],
        f"{text_prefix}.mlp.fc2": hooks.tensors[f"{text_prefix}.mlp.fc2"],
        "image.final.ln_post": hooks.tensors["image.final.ln_post"],
        "image.raw_features": raw_image_features,
        "text.final.ln_final": ln_final,
        "text.final.eot_feature": eot_features,
        "text.raw_features": raw_text_features,
        "image.normalized_features": normalized_image,
        "text.normalized_features": normalized_text,
        "similarity.logit_scale": logit_scale,
        "similarity.logits_per_image": direct_logits_per_image,
        "similarity.logits_per_text": direct_logits_per_text,
    }
    arrays = {name: tensor.detach().cpu().contiguous().numpy() for name, tensor in tensors.items()}
    capture_metadata = _build_capture_metadata(
        arrays,
        image_block_index=image_block_index,
        text_block_index=text_block_index,
        float_atol=float_atol,
        float_rtol=float_rtol,
        relative_floor=relative_floor,
    )
    return ReferenceCapture(
        arrays=arrays,
        capture_metadata=capture_metadata,
        validations=validations,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--download-root", type=Path)
    args = parser.parse_args()

    loaded = load_reference_model(
        args.model,
        device=args.device,
        download_root=args.download_root,
    )
    config = infer_model_config(loaded.model, model_name=args.model)
    print(f"loaded {args.model} on {args.device}: {config}")
    for parameter in inventory_parameters(loaded.model):
        print(
            f"{parameter['index']:3d} {parameter['name']:60s} "
            f"{str(tuple(parameter['shape'])):24s} {parameter['torch_dtype']}"
        )


if __name__ == "__main__":
    main()
