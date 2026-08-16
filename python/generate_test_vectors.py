"""Generate and validate deterministic OpenAI CLIP Stage 1 fixtures."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:
    from python import reference_clip
except ModuleNotFoundError:  # Support ``python python/generate_test_vectors.py``.
    import reference_clip  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models/openai/ViT-B-32.pt"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/reference"
DEFAULT_STEM = "vit_b32_reference"
OPENAI_CLIP_REPOSITORY = "https://github.com/openai/CLIP"
OPENAI_CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
VIT_B32_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
IMAGE_SEED = 20260815
FLOAT_ATOL = 1.0e-5
FLOAT_RTOL = 1.0e-5
RELATIVE_ERROR_FLOOR = 1.0e-12


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _installed_clip_revision() -> str | None:
    try:
        distribution = importlib.metadata.distribution("clip")
        direct_url_text = distribution.read_text("direct_url.json")
        if direct_url_text is None:
            return None
        direct_url = json.loads(direct_url_text)
        revision = direct_url.get("vcs_info", {}).get("commit_id")
        return revision if isinstance(revision, str) else None
    except (importlib.metadata.PackageNotFoundError, json.JSONDecodeError):
        return None


def _validate_target_model(
    config: Mapping[str, Any],
    inventory: list[dict[str, Any]],
) -> None:
    expected = {
        "model_name": "ViT-B/32",
        "embed_dim": 512,
        "image_resolution": 224,
        "vision_patch_size": 32,
        "vision_patch_kernel": [32, 32],
        "vision_patch_stride": [32, 32],
        "vision_patch_padding": [0, 0],
        "vision_patch_dilation": [1, 1],
        "vision_patch_groups": 1,
        "vision_patch_padding_mode": "zeros",
        "vision_grid_size": 7,
        "vision_sequence_length": 50,
        "vision_width": 768,
        "vision_layers": 12,
        "vision_heads": 12,
        "vision_head_width": 64,
        "vision_mlp_width": 3072,
        "context_length": 77,
        "vocab_size": 49408,
        "text_width": 512,
        "text_layers": 12,
        "text_heads": 8,
        "text_head_width": 64,
        "text_mlp_width": 2048,
        "patch_projection_bias": False,
    }
    mismatches = {
        key: {"expected": expected_value, "observed": config.get(key)}
        for key, expected_value in expected.items()
        if config.get(key) != expected_value
    }
    if mismatches:
        raise ValueError(f"loaded model is not the Stage 1 ViT-B/32 target: {mismatches}")
    if len(inventory) != 302:
        raise ValueError(f"expected 302 named parameters, observed {len(inventory)}")
    non_fp32 = [entry["name"] for entry in inventory if entry["dtype"] != "float32"]
    if non_fp32:
        raise ValueError(f"CPU reference contains non-FP32 parameters: {non_fp32[:5]}")
    byte_count = sum(int(entry["byte_count"]) for entry in inventory)
    if byte_count != 605_109_252:
        raise ValueError(f"expected 605109252 parameter bytes, observed {byte_count}")


def build_reference_manifest(
    *,
    checkpoint: Path,
    checkpoint_sha256: str,
    config: Mapping[str, Any],
    inventory: list[dict[str, Any]],
    capture: reference_clip.ReferenceCapture,
    image_seed: int,
    prompts: tuple[str, ...],
    image_block_index: int,
    text_block_index: int,
    generation_command: str,
    torch_execution: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the machine-readable contract around an observed reference run."""

    image = capture.arrays["image.input"]
    token_ids = capture.arrays["text.token_ids"]
    eot_indices = capture.arrays["text.eot_indices"]
    enriched_config = dict(config)
    enriched_config.update(
        {
            "named_parameter_count": len(inventory),
            "parameter_element_count": sum(
                int(entry["element_count"]) for entry in inventory
            ),
            "parameter_byte_count": sum(int(entry["byte_count"]) for entry in inventory),
        }
    )
    installed_revision = _installed_clip_revision()
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference": {
            "implementation": "OpenAI CLIP",
            "repository": OPENAI_CLIP_REPOSITORY,
            "expected_revision": OPENAI_CLIP_REVISION,
            "installed_revision": installed_revision,
            "revision_matches_expected": installed_revision == OPENAI_CLIP_REVISION,
            "model_name": "ViT-B/32",
            "model_load_mode": "clip.load(checkpoint_path, device='cpu', jit=False)",
            "device": "cpu",
            "execution_dtype": "float32",
            "checkpoint": {
                "path": str(checkpoint),
                "sha256": checkpoint_sha256,
                "byte_count": checkpoint.stat().st_size,
            },
            "python_version": platform.python_version(),
            "pytorch_version": importlib.metadata.version("torch"),
            "numpy_version": np.__version__,
            "openai_clip_package_version": importlib.metadata.version("clip"),
            "platform": platform.platform(),
            "torch_execution": dict(torch_execution),
            "generation_command": generation_command,
        },
        "model_config": enriched_config,
        "selected_blocks": {
            "image": image_block_index,
            "text": text_block_index,
        },
        "input_provenance": {
            "image": {
                "shape": list(image.shape),
                "dtype": image.dtype.name,
                "generator": "torch.rand with a dedicated CPU torch.Generator",
                "seed": image_seed,
                "generator_scope": "local; global torch RNG state is unchanged",
                "construction": "2 * rand([N,3,H,W], dtype=float32) - 1",
                "value_range": "[-1, 1)",
                "preprocessing_contract": (
                    "synthetic tensor is already the model input; no PIL resize, crop, "
                    "or channel normalization is applied"
                ),
            },
            "text": {
                "prompts": list(prompts),
                "tokenizer": "OpenAI CLIP clip.tokenize",
                "context_length": int(config["context_length"]),
                "truncate": False,
                "token_ids_shape": list(token_ids.shape),
                "token_ids_dtype": token_ids.dtype.name,
                "token_ids": token_ids.tolist(),
                "eot_selection": "argmax(token_ids, axis=-1)",
                "eot_indices": eot_indices.tolist(),
            },
        },
        "tolerance_policy": {
            "comparison_rule": "abs(actual-reference) <= atol + rtol*abs(reference)",
            "float32": {"atol": FLOAT_ATOL, "rtol": FLOAT_RTOL},
            "integer": {"atol": 0.0, "rtol": 0.0},
            "relative_error_denominator_floor": RELATIVE_ERROR_FLOOR,
        },
        "parameter_inventory": inventory,
        "captures": capture.capture_metadata,
        "validations": capture.validations,
        "artifacts": {},
    }


def generate_reference_bundle(
    *,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    stem: str = DEFAULT_STEM,
    image_seed: int = IMAGE_SEED,
    prompts: tuple[str, ...] = reference_clip.DEFAULT_PROMPTS,
    image_block_index: int = 0,
    text_block_index: int = 0,
    generation_command: str = "programmatic call to generate_reference_bundle",
) -> tuple[Path, Path, dict[str, Any]]:
    """Load the pinned checkpoint, capture CPU FP32 observations, and write them."""

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"OpenAI CLIP checkpoint not found at {checkpoint_path}. "
            "Cache ViT-B/32 there before generating authoritative fixtures."
        )
    checkpoint_sha256 = _sha256(checkpoint_path)
    if checkpoint_sha256 != VIT_B32_SHA256:
        raise ValueError(
            f"checkpoint SHA256 mismatch for {checkpoint_path}: expected {VIT_B32_SHA256}, "
            f"observed {checkpoint_sha256}"
        )
    installed_revision = _installed_clip_revision()
    if installed_revision != OPENAI_CLIP_REVISION:
        raise ValueError(
            "OpenAI CLIP revision mismatch: "
            f"expected {OPENAI_CLIP_REVISION}, observed {installed_revision!r}"
        )

    torch, clip_module = reference_clip.import_reference_dependencies()
    loaded = reference_clip.load_reference_model(str(checkpoint_path), device="cpu")
    config = reference_clip.infer_model_config(loaded.model, model_name="ViT-B/32")
    inventory = reference_clip.inventory_parameters(loaded.model)
    _validate_target_model(config, inventory)

    image = reference_clip.make_deterministic_image(
        torch,
        resolution=int(config["image_resolution"]),
        batch_size=1,
        seed=image_seed,
    )
    token_ids = reference_clip.tokenize_prompts(
        clip_module,
        prompts,
        context_length=int(config["context_length"]),
    )
    prior_deterministic = torch.are_deterministic_algorithms_enabled()
    prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        capture = reference_clip.capture_reference_activations(
            loaded.model,
            image,
            token_ids,
            image_block_index=image_block_index,
            text_block_index=text_block_index,
            float_atol=FLOAT_ATOL,
            float_rtol=FLOAT_RTOL,
            relative_floor=RELATIVE_ERROR_FLOOR,
        )
    finally:
        torch.use_deterministic_algorithms(prior_deterministic, warn_only=prior_warn_only)
    torch_execution = {
        "deterministic_algorithms_during_capture": True,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "note": (
            "CPU FP32 deterministic algorithms were required for capture; exact bits may "
            "still vary across PyTorch versions, BLAS libraries, and CPU architectures"
        ),
    }
    manifest = build_reference_manifest(
        checkpoint=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        config=config,
        inventory=inventory,
        capture=capture,
        image_seed=image_seed,
        prompts=prompts,
        image_block_index=image_block_index,
        text_block_index=text_block_index,
        generation_command=generation_command,
        torch_execution=torch_execution,
    )
    npz_path, manifest_path = write_fixture_bundle(
        output_dir,
        capture.arrays,
        manifest,
        stem=stem,
    )
    written_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return npz_path, manifest_path, written_manifest


def _validated_capture_map(
    arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    captures = manifest.get("captures")
    if not isinstance(captures, list):
        raise ValueError("manifest captures must be a list")

    by_key: dict[str, dict[str, Any]] = {}
    names: set[str] = set()
    for position, raw_capture in enumerate(captures):
        if not isinstance(raw_capture, dict):
            raise ValueError(f"capture {position} must be an object")
        name = raw_capture.get("name")
        key = raw_capture.get("npz_key")
        if not isinstance(name, str) or not name:
            raise ValueError(f"capture {position} has an invalid name")
        if not isinstance(key, str) or not key:
            raise ValueError(f"capture {name} has an invalid npz_key")
        if name in names:
            raise ValueError(f"duplicate capture name: {name}")
        if key in by_key:
            raise ValueError(f"duplicate capture npz_key: {key}")
        names.add(name)
        by_key[key] = raw_capture

    array_keys = set(arrays)
    capture_keys = set(by_key)
    missing = sorted(capture_keys - array_keys)
    extra = sorted(array_keys - capture_keys)
    if missing:
        raise ValueError(f"manifested arrays missing from bundle: {', '.join(missing)}")
    if extra:
        raise ValueError(f"unmanifested arrays present in bundle: {', '.join(extra)}")

    for key, capture in by_key.items():
        array = arrays[key]
        if not isinstance(array, np.ndarray):
            raise TypeError(f"array {key} must be a numpy.ndarray")
        if array.dtype.hasobject:
            raise ValueError(f"array {key} has forbidden object dtype")
        expected_storage_order = capture.get("storage_order")
        if expected_storage_order != "C":
            raise ValueError(
                f"array {key} manifest storage_order must be C, got {expected_storage_order!r}"
            )
        if not array.flags.c_contiguous:
            raise ValueError(f"array {key} must be C-contiguous")
        expected_shape = capture.get("shape")
        actual_shape = list(array.shape)
        if expected_shape != actual_shape:
            raise ValueError(
                f"array {key} shape {actual_shape} does not match manifest {expected_shape}"
            )
        expected_dtype = capture.get("dtype")
        actual_dtype = array.dtype.name
        if expected_dtype != actual_dtype:
            raise ValueError(
                f"array {key} dtype {actual_dtype} does not match manifest {expected_dtype}"
            )
        expected_bytes = capture.get("byte_count")
        if expected_bytes != array.nbytes:
            raise ValueError(
                f"array {key} byte_count {array.nbytes} does not match manifest {expected_bytes}"
            )
    return by_key


def write_fixture_bundle(
    output_dir: str | Path,
    arrays: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    *,
    stem: str = "vit_b32_reference",
) -> tuple[Path, Path]:
    """Validate and write a compressed NPZ plus its JSON manifest."""

    if not stem or Path(stem).name != stem:
        raise ValueError("stem must be a non-empty filename stem")
    _validated_capture_map(arrays, manifest)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    npz_path = output_path / f"{stem}.npz"
    manifest_path = output_path / f"{stem}.json"

    serializable_manifest = dict(manifest)
    artifacts = dict(serializable_manifest.get("artifacts", {}))
    artifacts["arrays"] = npz_path.name
    artifacts["manifest"] = manifest_path.name
    artifacts["compression"] = "numpy.savez_compressed"
    serializable_manifest["artifacts"] = artifacts

    # Fail on non-JSON metadata before creating either artifact.
    json.dumps(serializable_manifest, indent=2, sort_keys=True)
    np.savez_compressed(npz_path, **dict(arrays))
    with np.load(npz_path, allow_pickle=False) as archive:
        round_tripped = {key: archive[key] for key in archive.files}
    _validated_capture_map(round_tripped, serializable_manifest)
    artifacts["arrays_sha256"] = _sha256(npz_path)
    artifacts["arrays_byte_count"] = npz_path.stat().st_size
    manifest_path.write_text(
        json.dumps(serializable_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return npz_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="pinned OpenAI ViT-B/32 checkpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="fixture output directory (default: %(default)s)",
    )
    parser.add_argument("--stem", default=DEFAULT_STEM)
    parser.add_argument("--image-seed", type=int, default=IMAGE_SEED)
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="text prompt; repeat for an ordered batch (defaults to the pinned prompt pair)",
    )
    parser.add_argument("--image-block", type=int, default=0)
    parser.add_argument("--text-block", type=int, default=0)
    args = parser.parse_args()

    prompts = tuple(args.prompts) if args.prompts is not None else reference_clip.DEFAULT_PROMPTS
    command = shlex.join([sys.executable, *sys.argv])
    try:
        npz_path, manifest_path, manifest = generate_reference_bundle(
            checkpoint=args.checkpoint,
            output_dir=args.out_dir,
            stem=args.stem,
            image_seed=args.image_seed,
            prompts=prompts,
            image_block_index=args.image_block,
            text_block_index=args.text_block,
            generation_command=command,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"reference fixture generation failed: {exc}") from exc

    print(f"wrote {npz_path}")
    print(f"wrote {manifest_path}")
    print(
        f"captured {len(manifest['captures'])} arrays and "
        f"{len(manifest['parameter_inventory'])} named parameters"
    )
    for name, validation in manifest["validations"].items():
        print(
            f"{name}: passed={validation['passed']} "
            f"max_abs={validation['max_absolute_error']:.9g} "
            f"max_rel={validation['max_relative_error']:.9g}"
        )


if __name__ == "__main__":
    main()
