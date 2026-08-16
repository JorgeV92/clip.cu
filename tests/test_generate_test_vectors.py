from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from python.generate_test_vectors import write_fixture_bundle


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_NPZ = ROOT / "artifacts/reference/vit_b32_reference.npz"
REFERENCE_MANIFEST = ROOT / "artifacts/reference/vit_b32_reference.json"
EXPECTED_FIXTURE_SHA256 = "3de2b659b61ed02fdb2e9ce479654e5a6a6693684d5ba6c0bb88a83b1bf1e8e6"
EXPECTED_CAPTURES: dict[str, tuple[tuple[int, ...], str]] = {
    "image.input": ((1, 3, 224, 224), "float32"),
    "text.token_ids": ((2, 77), "int32"),
    "text.eot_indices": ((2,), "int64"),
    "image.patch_projection": ((1, 768, 7, 7), "float32"),
    "image.pre_transformer_tokens": ((1, 50, 768), "float32"),
    "image.ln_pre": ((1, 50, 768), "float32"),
    "image.block0.ln1": ((1, 50, 768), "float32"),
    "image.block0.attention.q": ((1, 50, 768), "float32"),
    "image.block0.attention.k": ((1, 50, 768), "float32"),
    "image.block0.attention.v": ((1, 50, 768), "float32"),
    "image.block0.attention.probabilities": ((1, 12, 50, 50), "float32"),
    "image.block0.attention.context": ((1, 12, 50, 64), "float32"),
    "image.block0.attention.output": ((1, 50, 768), "float32"),
    "image.block0.ln2": ((1, 50, 768), "float32"),
    "image.block0.mlp.fc1": ((1, 50, 3072), "float32"),
    "image.block0.mlp.quick_gelu": ((1, 50, 3072), "float32"),
    "image.block0.mlp.fc2": ((1, 50, 768), "float32"),
    "text.pre_transformer_tokens": ((2, 77, 512), "float32"),
    "text.block0.ln1": ((2, 77, 512), "float32"),
    "text.block0.attention.q": ((2, 77, 512), "float32"),
    "text.block0.attention.k": ((2, 77, 512), "float32"),
    "text.block0.attention.v": ((2, 77, 512), "float32"),
    "text.block0.attention.probabilities": ((2, 8, 77, 77), "float32"),
    "text.block0.attention.context": ((2, 8, 77, 64), "float32"),
    "text.block0.attention.output": ((2, 77, 512), "float32"),
    "text.block0.ln2": ((2, 77, 512), "float32"),
    "text.block0.mlp.fc1": ((2, 77, 2048), "float32"),
    "text.block0.mlp.quick_gelu": ((2, 77, 2048), "float32"),
    "text.block0.mlp.fc2": ((2, 77, 512), "float32"),
    "image.final.ln_post": ((1, 768), "float32"),
    "image.raw_features": ((1, 512), "float32"),
    "text.final.ln_final": ((2, 77, 512), "float32"),
    "text.final.eot_feature": ((2, 512), "float32"),
    "text.raw_features": ((2, 512), "float32"),
    "image.normalized_features": ((1, 512), "float32"),
    "text.normalized_features": ((2, 512), "float32"),
    "similarity.logit_scale": ((), "float32"),
    "similarity.logits_per_image": ((1, 2), "float32"),
    "similarity.logits_per_text": ((2, 1), "float32"),
}


@pytest.fixture(scope="module")
def authoritative_bundle() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    assert REFERENCE_MANIFEST.is_file(), f"missing Stage 1 manifest: {REFERENCE_MANIFEST}"
    assert REFERENCE_NPZ.is_file(), f"missing Stage 1 arrays: {REFERENCE_NPZ}"
    manifest = json.loads(REFERENCE_MANIFEST.read_text(encoding="utf-8"))
    with np.load(REFERENCE_NPZ, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return manifest, arrays


def minimal_manifest() -> dict[str, object]:
    return {
        "schema_version": 1,
        "reference": {
            "implementation": "openai/CLIP",
            "model_name": "ViT-B/32",
            "device": "cpu",
            "execution_dtype": "float32",
        },
        "model_config": {
            "embed_dim": 2,
            "image_resolution": 2,
            "context_length": 3,
        },
        "input_provenance": {
            "image": {"generator": "test", "seed": 7},
            "text": {"prompts": ["a test prompt"], "tokenizer": "openai/CLIP"},
        },
        "tolerance_policy": {
            "float32": {"atol": 1e-5, "rtol": 1e-5},
            "integer": {"atol": 0.0, "rtol": 0.0},
        },
        "parameter_inventory": [],
        "captures": [
            {
                "name": "image.input",
                "npz_key": "image.input",
                "shape": [1, 3, 2, 2],
                "dtype": "float32",
                "byte_count": 48,
                "layout": "NCHW",
                "storage_order": "C",
                "semantics": "deterministic normalized image input",
                "source": "test",
                "tolerance": {"atol": 1e-5, "rtol": 1e-5},
            },
            {
                "name": "text.token_ids",
                "npz_key": "text.token_ids",
                "shape": [1, 3],
                "dtype": "int64",
                "byte_count": 24,
                "layout": "BT",
                "storage_order": "C",
                "semantics": "token ids",
                "source": "test",
                "tolerance": {"atol": 0.0, "rtol": 0.0},
            },
        ],
        "artifacts": {},
    }


def minimal_arrays() -> dict[str, np.ndarray]:
    return {
        "image.input": np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2),
        "text.token_ids": np.array([[1, 2, 3]], dtype=np.int64),
    }


def test_write_fixture_bundle_round_trips_arrays_and_manifest(tmp_path: Path) -> None:
    output_dir = tmp_path / "nested" / "reference"
    npz_path, manifest_path = write_fixture_bundle(
        output_dir,
        minimal_arrays(),
        minimal_manifest(),
        stem="tiny_reference",
    )

    assert npz_path == output_dir / "tiny_reference.npz"
    assert manifest_path == output_dir / "tiny_reference.json"
    assert npz_path.is_file()
    assert manifest_path.is_file()

    with np.load(npz_path, allow_pickle=False) as archive:
        assert sorted(archive.files) == ["image.input", "text.token_ids"]
        np.testing.assert_array_equal(archive["image.input"], minimal_arrays()["image.input"])
        np.testing.assert_array_equal(
            archive["text.token_ids"], minimal_arrays()["text.token_ids"]
        )

    serialized = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert serialized["schema_version"] == 1
    assert serialized["captures"] == minimal_manifest()["captures"]
    assert serialized["artifacts"]["arrays"] == npz_path.name
    assert serialized["artifacts"]["manifest"] == manifest_path.name
    assert serialized["artifacts"]["arrays_byte_count"] == npz_path.stat().st_size
    assert serialized["artifacts"]["arrays_sha256"] == hashlib.sha256(
        npz_path.read_bytes()
    ).hexdigest()


@pytest.mark.parametrize(
    ("field", "bad_value", "diagnostic"),
    [
        ("shape", [1, 3, 2, 3], "shape"),
        ("dtype", "float64", "dtype"),
        ("byte_count", 47, "byte_count"),
    ],
)
def test_write_fixture_bundle_rejects_capture_metadata_mismatch(
    tmp_path: Path,
    field: str,
    bad_value: object,
    diagnostic: str,
) -> None:
    manifest = minimal_manifest()
    captures = manifest["captures"]
    assert isinstance(captures, list)
    captures[0][field] = bad_value

    with pytest.raises(ValueError, match=rf"image\.input.*{diagnostic}|{diagnostic}.*image\.input"):
        write_fixture_bundle(tmp_path, minimal_arrays(), manifest)


def test_write_fixture_bundle_rejects_missing_and_unmanifested_arrays(tmp_path: Path) -> None:
    arrays = minimal_arrays()
    arrays.pop("image.input")
    with pytest.raises(ValueError, match=r"image\.input"):
        write_fixture_bundle(tmp_path, arrays, minimal_manifest())

    arrays = minimal_arrays()
    arrays["unmanifested"] = np.zeros(1, dtype=np.float32)
    with pytest.raises(ValueError, match="unmanifested"):
        write_fixture_bundle(tmp_path, arrays, minimal_manifest())


def test_write_fixture_bundle_rejects_object_arrays(tmp_path: Path) -> None:
    arrays = minimal_arrays()
    arrays["image.input"] = np.array([[object()]], dtype=object)
    manifest = minimal_manifest()
    captures = manifest["captures"]
    assert isinstance(captures, list)
    captures[0]["shape"] = [1, 1]
    captures[0]["dtype"] = "object"
    captures[0]["byte_count"] = arrays["image.input"].nbytes

    with pytest.raises(ValueError, match=r"image\.input.*object|object.*image\.input"):
        write_fixture_bundle(tmp_path, arrays, manifest)


def test_write_fixture_bundle_rejects_non_c_contiguous_arrays(tmp_path: Path) -> None:
    arrays = minimal_arrays()
    arrays["image.input"] = np.asfortranarray(arrays["image.input"])
    assert arrays["image.input"].flags.f_contiguous
    assert not arrays["image.input"].flags.c_contiguous

    with pytest.raises(ValueError, match=r"image\.input.*C-contiguous"):
        write_fixture_bundle(tmp_path, arrays, minimal_manifest())


def test_authoritative_bundle_has_exact_capture_contract(
    authoritative_bundle: tuple[dict[str, Any], dict[str, np.ndarray]],
) -> None:
    manifest, arrays = authoritative_bundle
    captures = manifest["captures"]
    by_key = {capture["npz_key"]: capture for capture in captures}

    assert len(EXPECTED_CAPTURES) == 39
    assert len(captures) == 39
    assert len(by_key) == 39
    assert set(arrays) == set(EXPECTED_CAPTURES)
    assert set(by_key) == set(EXPECTED_CAPTURES)

    for key, (expected_shape, expected_dtype) in EXPECTED_CAPTURES.items():
        array = arrays[key]
        capture = by_key[key]
        assert capture["name"] == key
        assert tuple(capture["shape"]) == expected_shape
        assert tuple(array.shape) == expected_shape
        assert capture["dtype"] == expected_dtype
        assert array.dtype.name == expected_dtype
        assert capture["byte_count"] == array.nbytes
        assert capture["storage_order"] == "C"
        assert array.flags.c_contiguous
        assert capture["layout"]
        assert capture["semantics"]
        assert capture["source"]
        if np.issubdtype(array.dtype, np.floating):
            assert capture["tolerance"] == {"atol": 1e-5, "rtol": 1e-5}
            assert capture["relative_error_denominator_floor"] == 1e-12
        else:
            assert capture["tolerance"] == {"atol": 0.0, "rtol": 0.0}
            assert capture["relative_error_denominator_floor"] is None


def test_authoritative_manifest_records_rich_parameter_inventory(
    authoritative_bundle: tuple[dict[str, Any], dict[str, np.ndarray]],
) -> None:
    manifest, _ = authoritative_bundle
    inventory = manifest["parameter_inventory"]
    required_fields = {
        "index",
        "name",
        "canonical_name",
        "upstream_name",
        "shape",
        "dtype",
        "torch_dtype",
        "element_count",
        "element_size",
        "byte_count",
        "semantic_role",
        "source_layout",
        "runtime_logical_layout",
    }

    assert len(inventory) == 302
    assert len({parameter["name"] for parameter in inventory}) == 302
    assert sum(parameter["element_count"] for parameter in inventory) == 151_277_313
    assert sum(parameter["byte_count"] for parameter in inventory) == 605_109_252
    for index, parameter in enumerate(inventory):
        assert set(parameter) == required_fields
        assert parameter["index"] == index
        assert parameter["canonical_name"] == parameter["name"]
        assert parameter["upstream_name"] == parameter["name"]
        assert parameter["dtype"] == "float32"
        assert parameter["torch_dtype"] == "torch.float32"
        assert parameter["element_size"] == 4
        assert parameter["element_count"] == int(np.prod(parameter["shape"], dtype=np.int64))
        assert parameter["byte_count"] == parameter["element_count"] * 4
        assert parameter["semantic_role"]
        assert parameter["source_layout"]
        assert parameter["runtime_logical_layout"]

    by_name = {parameter["name"]: parameter for parameter in inventory}
    assert by_name["visual.conv1.weight"]["shape"] == [768, 3, 32, 32]
    assert by_name["visual.conv1.weight"]["semantic_role"] == "image patch projection weight"
    assert by_name["visual.transformer.resblocks.0.attn.in_proj_weight"][
        "source_layout"
    ] == "[Q_out; K_out; V_out, in]"
    assert by_name["logit_scale"]["runtime_logical_layout"] == "scalar"


def test_authoritative_attention_and_mlp_invariants(
    authoritative_bundle: tuple[dict[str, Any], dict[str, np.ndarray]],
) -> None:
    manifest, arrays = authoritative_bundle
    validations = manifest["validations"]
    assert set(validations) == {
        "image.block0.attention_reconstruction",
        "text.block0.attention_reconstruction",
        "similarity.logits_reconstruction",
        "similarity.transpose",
    }
    assert all(validation["passed"] is True for validation in validations.values())
    for validation in validations.values():
        assert set(validation) == {
            "shape",
            "atol",
            "rtol",
            "relative_error_denominator_floor",
            "max_absolute_error",
            "max_relative_error",
            "passed",
        }
        assert np.isfinite(validation["max_absolute_error"])
        assert np.isfinite(validation["max_relative_error"])
        assert validation["max_absolute_error"] >= 0.0
        assert validation["max_relative_error"] >= 0.0
    assert validations["image.block0.attention_reconstruction"]["max_absolute_error"] <= 1e-6
    assert validations["text.block0.attention_reconstruction"]["max_absolute_error"] <= 2e-7
    assert validations["similarity.logits_reconstruction"]["max_absolute_error"] == 0.0
    assert validations["similarity.transpose"]["max_absolute_error"] == 0.0

    for prefix in ("image.block0", "text.block0"):
        probabilities = arrays[f"{prefix}.attention.probabilities"]
        values_btc = arrays[f"{prefix}.attention.v"]
        context = arrays[f"{prefix}.attention.context"]
        batch, heads, tokens, head_width = context.shape
        values_bhtd = values_btc.reshape(batch, tokens, heads, head_width).transpose(0, 2, 1, 3)

        assert np.all(probabilities >= 0.0)
        assert np.all(probabilities <= 1.0)
        np.testing.assert_allclose(
            probabilities.sum(axis=-1),
            np.ones((batch, heads, tokens), dtype=np.float32),
            atol=5e-7,
            rtol=0.0,
        )
        # The recorded macOS/PyTorch and NumPy paths match bitwise. Permit a
        # small FP32 ceiling for different BLAS reduction orders in CPU CI.
        np.testing.assert_allclose(
            context,
            probabilities @ values_bhtd,
            atol=1e-6,
            rtol=1e-6,
        )

        fc1 = arrays[f"{prefix}.mlp.fc1"]
        quick_gelu = arrays[f"{prefix}.mlp.quick_gelu"]
        scaled = np.float32(1.702) * fc1
        sigmoid = np.empty_like(scaled)
        non_negative = scaled >= 0.0
        sigmoid[non_negative] = 1.0 / (1.0 + np.exp(-scaled[non_negative]))
        exp_scaled = np.exp(scaled[~non_negative])
        sigmoid[~non_negative] = exp_scaled / (1.0 + exp_scaled)
        np.testing.assert_allclose(quick_gelu, fc1 * sigmoid, atol=3e-7, rtol=1e-6)

    image_probabilities = arrays["image.block0.attention.probabilities"]
    text_probabilities = arrays["text.block0.attention.probabilities"]
    assert np.count_nonzero(np.triu(image_probabilities, k=1)) > 0
    assert np.count_nonzero(np.triu(text_probabilities, k=1)) == 0


def test_authoritative_final_features_and_logits_are_self_consistent(
    authoritative_bundle: tuple[dict[str, Any], dict[str, np.ndarray]],
) -> None:
    _, arrays = authoritative_bundle
    token_ids = arrays["text.token_ids"]
    eot_indices = arrays["text.eot_indices"]
    ln_final = arrays["text.final.ln_final"]
    np.testing.assert_array_equal(eot_indices, token_ids.argmax(axis=-1))
    np.testing.assert_array_equal(
        arrays["text.final.eot_feature"],
        ln_final[np.arange(token_ids.shape[0]), eot_indices],
    )

    for encoder in ("image", "text"):
        raw = arrays[f"{encoder}.raw_features"]
        normalized = arrays[f"{encoder}.normalized_features"]
        expected = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        np.testing.assert_allclose(normalized, expected, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(
            np.linalg.norm(normalized, axis=1),
            np.ones(normalized.shape[0], dtype=np.float32),
            atol=2e-7,
            rtol=0.0,
        )

    scale = arrays["similarity.logit_scale"]
    logits_per_image = arrays["similarity.logits_per_image"]
    reconstructed = (
        scale
        * arrays["image.normalized_features"]
        @ arrays["text.normalized_features"].T
    )
    assert scale.shape == ()
    assert float(scale) > 0.0
    np.testing.assert_allclose(logits_per_image, reconstructed, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(arrays["similarity.logits_per_text"], logits_per_image.T)


def test_authoritative_artifact_digest_and_manifest_provenance(
    authoritative_bundle: tuple[dict[str, Any], dict[str, np.ndarray]],
) -> None:
    manifest, _ = authoritative_bundle
    artifacts = manifest["artifacts"]
    reference = manifest["reference"]

    assert set(manifest) == {
        "schema_version",
        "generated_at_utc",
        "reference",
        "model_config",
        "selected_blocks",
        "input_provenance",
        "tolerance_policy",
        "parameter_inventory",
        "captures",
        "validations",
        "artifacts",
    }
    assert manifest["schema_version"] == 1
    assert manifest["tolerance_policy"]["float32"] == {"atol": 1e-5, "rtol": 1e-5}
    assert manifest["tolerance_policy"]["integer"] == {"atol": 0.0, "rtol": 0.0}
    assert manifest["tolerance_policy"]["relative_error_denominator_floor"] == 1e-12
    assert hashlib.sha256(REFERENCE_NPZ.read_bytes()).hexdigest() == EXPECTED_FIXTURE_SHA256
    assert artifacts == {
        "arrays": REFERENCE_NPZ.name,
        "manifest": REFERENCE_MANIFEST.name,
        "compression": "numpy.savez_compressed",
        "arrays_sha256": EXPECTED_FIXTURE_SHA256,
        "arrays_byte_count": REFERENCE_NPZ.stat().st_size,
    }
    assert reference["implementation"] == "OpenAI CLIP"
    assert reference["model_name"] == "ViT-B/32"
    assert reference["device"] == "cpu"
    assert reference["execution_dtype"] == "float32"
    assert reference["installed_revision"] == reference["expected_revision"]
    assert reference["revision_matches_expected"] is True
    assert reference["checkpoint"]["sha256"] == (
        "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
    )
    assert manifest["selected_blocks"] == {"image": 0, "text": 0}
    model_config = manifest["model_config"]
    assert model_config["named_parameter_count"] == 302
    assert model_config["vision_patch_kernel"] == [32, 32]
    assert model_config["vision_patch_stride"] == [32, 32]
    assert model_config["vision_patch_padding"] == [0, 0]
    assert model_config["vision_patch_dilation"] == [1, 1]
    assert model_config["vision_patch_groups"] == 1
    assert model_config["vision_patch_padding_mode"] == "zeros"
    assert manifest["input_provenance"]["image"]["seed"] == 20260815
    assert manifest["input_provenance"]["text"]["prompts"] == [
        "a diagram of a GPU",
        "a photo of a small dog",
    ]
