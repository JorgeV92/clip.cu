from __future__ import annotations

import builtins
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from python import reference_clip


ROOT = Path(__file__).resolve().parents[1]


class FakeParameter:
    def __init__(self, shape: tuple[int, ...], dtype: str, element_size: int) -> None:
        self.shape = shape
        self.dtype = dtype
        self._element_size = element_size

    def numel(self) -> int:
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result

    def element_size(self) -> int:
        return self._element_size


class FakeInventoryModel:
    def named_parameters(self) -> list[tuple[str, FakeParameter]]:
        return [
            ("visual.conv1.weight", FakeParameter((4, 3, 2, 2), "torch.float32", 4)),
            ("logit_scale", FakeParameter((), "torch.float32", 4)),
        ]


def test_reference_module_import_does_not_require_torch_or_clip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module_path = ROOT / "python/reference_clip.py"
    module_name = "_clipcu_reference_without_optional_dependencies"
    original_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".", maxsplit=1)[0] in {"clip", "torch"}:
            raise AssertionError(f"optional dependency imported at module load: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)


def test_missing_openai_clip_dependency_has_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "clip", None)
    with pytest.raises(reference_clip.ReferenceDependencyError) as error:
        reference_clip.load_reference_model(device="cpu")

    message = str(error.value).lower()
    assert "openai clip" in message
    assert "install" in message


def test_parameter_inventory_records_json_safe_shape_dtype_and_byte_count() -> None:
    inventory = reference_clip.inventory_parameters(FakeInventoryModel())

    assert len(inventory) == 2
    assert inventory[0]["index"] == 0
    assert inventory[0]["name"] == "visual.conv1.weight"
    assert inventory[0]["canonical_name"] == "visual.conv1.weight"
    assert inventory[0]["upstream_name"] == "visual.conv1.weight"
    assert inventory[0]["shape"] == [4, 3, 2, 2]
    assert inventory[0]["dtype"] == "float32"
    assert inventory[0]["torch_dtype"] == "torch.float32"
    assert inventory[0]["element_count"] == 48
    assert inventory[0]["element_size"] == 4
    assert inventory[0]["byte_count"] == 192
    assert inventory[0]["semantic_role"] == "image patch projection weight"
    assert inventory[0]["source_layout"] == "OIHW"
    assert inventory[0]["runtime_logical_layout"] == "[out, in, kernel_h, kernel_w]"
    assert inventory[1]["index"] == 1
    assert inventory[1]["name"] == "logit_scale"
    assert inventory[1]["shape"] == []
    assert inventory[1]["dtype"] == "float32"
    assert inventory[1]["element_count"] == 1
    assert inventory[1]["byte_count"] == 4
    assert inventory[1]["semantic_role"] == "log similarity scale"
    assert inventory[1]["source_layout"] == "scalar"
    assert inventory[1]["runtime_logical_layout"] == "scalar"


def test_deterministic_image_repeats_without_changing_global_rng() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(9182)
    state_before = torch.random.get_rng_state().clone()

    first = reference_clip.make_deterministic_image(
        torch,
        resolution=4,
        batch_size=2,
        seed=123,
    )
    state_after = torch.random.get_rng_state()
    second = reference_clip.make_deterministic_image(
        torch,
        resolution=4,
        batch_size=2,
        seed=123,
    )
    different_seed = reference_clip.make_deterministic_image(
        torch,
        resolution=4,
        batch_size=2,
        seed=124,
    )

    assert first.shape == (2, 3, 4, 4)
    assert first.dtype == torch.float32
    assert first.device.type == "cpu"
    assert torch.equal(first, second)
    assert not torch.equal(first, different_seed)
    assert torch.equal(state_before, state_after)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [("resolution", 0), ("resolution", -1), ("batch_size", 0), ("batch_size", -1)],
)
def test_deterministic_image_rejects_non_positive_dimensions(
    keyword: str,
    value: int,
) -> None:
    torch = pytest.importorskip("torch")
    arguments = {"resolution": 4, "batch_size": 1, keyword: value}

    with pytest.raises(ValueError, match=keyword):
        reference_clip.make_deterministic_image(torch, **arguments)


def test_tokenize_prompts_preserves_order_and_checks_shape() -> None:
    class FakeClip:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], int, bool]] = []

        def tokenize(
            self,
            prompts: list[str],
            *,
            context_length: int,
            truncate: bool,
        ) -> Any:
            self.calls.append((prompts, context_length, truncate))
            return SimpleNamespace(shape=(len(prompts), context_length), dtype="torch.int64")

    clip_module = FakeClip()
    prompts = ("zero", "one")
    tokens = reference_clip.tokenize_prompts(clip_module, prompts, context_length=5)

    assert tokens.shape == (2, 5)
    assert clip_module.calls == [(["zero", "one"], 5, False)]


def test_tokenize_prompts_reports_bad_token_shape() -> None:
    class BadClip:
        @staticmethod
        def tokenize(
            prompts: list[str],
            *,
            context_length: int,
            truncate: bool,
        ) -> Any:
            del truncate
            return SimpleNamespace(shape=(len(prompts), context_length - 1), dtype="torch.int64")

    with pytest.raises(ValueError, match=r"token.*shape.*\(2, 5\)"):
        reference_clip.tokenize_prompts(BadClip(), ("zero", "one"), context_length=5)


@pytest.mark.parametrize("causal", [False, True])
def test_attention_reconstruction_matches_tiny_multihead_attention(causal: bool) -> None:
    torch = pytest.importorskip("torch")
    attention = torch.nn.MultiheadAttention(embed_dim=4, num_heads=2, dropout=0.0)
    with torch.no_grad():
        for parameter_index, parameter in enumerate(attention.parameters()):
            values = torch.linspace(
                -0.25 + 0.01 * parameter_index,
                0.25 + 0.01 * parameter_index,
                parameter.numel(),
                dtype=torch.float32,
            )
            parameter.copy_(values.reshape(parameter.shape))

    inputs_btc = torch.tensor(
        [
            [[-0.5, -0.25, 0.0, 0.25], [0.5, 0.75, 1.0, 1.25], [1.5, 1.0, 0.5, 0.0]],
            [[0.2, -0.1, 0.4, -0.3], [0.6, -0.5, 0.8, -0.7], [1.0, -0.9, 1.2, -1.1]],
        ],
        dtype=torch.float32,
    )
    mask = None
    if causal:
        mask = torch.full((3, 3), float("-inf"), dtype=torch.float32).triu_(1)
    block = SimpleNamespace(attn=attention, attn_mask=mask)

    reconstructed = reference_clip._attention_reconstruction(torch, inputs_btc, block)
    inputs_tbc = inputs_btc.permute(1, 0, 2)
    direct_tbc, _ = attention(
        inputs_tbc,
        inputs_tbc,
        inputs_tbc,
        need_weights=False,
        attn_mask=mask,
    )

    assert reconstructed["q"].shape == (2, 3, 4)
    assert reconstructed["k"].shape == (2, 3, 4)
    assert reconstructed["v"].shape == (2, 3, 4)
    assert reconstructed["probabilities"].shape == (2, 2, 3, 3)
    assert reconstructed["context"].shape == (2, 2, 3, 2)
    assert reconstructed["output"].shape == (2, 3, 4)
    torch.testing.assert_close(
        reconstructed["output"],
        direct_tbc.permute(1, 0, 2),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        reconstructed["probabilities"].sum(dim=-1),
        torch.ones((2, 2, 3), dtype=torch.float32),
        atol=1e-6,
        rtol=0.0,
    )
    if causal:
        assert torch.count_nonzero(
            torch.triu(reconstructed["probabilities"], diagonal=1)
        ).item() == 0


def test_attention_reconstruction_reports_bad_mask_shape() -> None:
    torch = pytest.importorskip("torch")
    attention = torch.nn.MultiheadAttention(embed_dim=4, num_heads=2, dropout=0.0)
    block = SimpleNamespace(attn=attention, attn_mask=torch.zeros((2, 2)))

    with pytest.raises(ValueError, match=r"mask shape \(2, 2\).*scores \(3, 3\)"):
        reference_clip._attention_reconstruction(
            torch,
            torch.zeros((1, 3, 4), dtype=torch.float32),
            block,
        )


@pytest.mark.parametrize(
    ("atol", "rtol", "relative_floor"),
    [
        (float("inf"), 0.0, 1e-12),
        (0.0, float("nan"), 1e-12),
        (0.0, 0.0, float("inf")),
        (-1.0, 0.0, 1e-12),
        (0.0, -1.0, 1e-12),
        (0.0, 0.0, 0.0),
    ],
)
def test_comparison_metrics_rejects_invalid_tolerances(
    atol: float,
    rtol: float,
    relative_floor: float,
) -> None:
    torch = pytest.importorskip("torch")

    with pytest.raises(ValueError, match="tolerances"):
        reference_clip._comparison_metrics(
            torch.tensor([123.0]),
            torch.tensor([0.0]),
            atol=atol,
            rtol=rtol,
            relative_floor=relative_floor,
        )


def test_cached_openai_vit_b32_load_and_inventory() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("clip")
    checkpoint = ROOT / "models/openai/ViT-B-32.pt"
    if not checkpoint.is_file():
        pytest.skip(f"authoritative checkpoint is not cached at {checkpoint}")

    loaded = reference_clip.load_reference_model(
        model_name=str(checkpoint),
        device="cpu",
    )
    config = reference_clip.infer_model_config(loaded.model, model_name="ViT-B/32")
    inventory = reference_clip.inventory_parameters(loaded.model)

    assert loaded.model.training is False
    assert config["model_name"] == "ViT-B/32"
    assert config["image_resolution"] == 224
    assert config["vision_patch_size"] == 32
    assert config["vision_patch_kernel"] == [32, 32]
    assert config["vision_patch_stride"] == [32, 32]
    assert config["vision_patch_padding"] == [0, 0]
    assert config["vision_patch_dilation"] == [1, 1]
    assert config["vision_patch_groups"] == 1
    assert config["vision_patch_padding_mode"] == "zeros"
    assert config["vision_width"] == 768
    assert config["vision_layers"] == 12
    assert config["vision_heads"] == 12
    assert config["context_length"] == 77
    assert config["vocab_size"] == 49408
    assert config["text_width"] == 512
    assert config["text_layers"] == 12
    assert config["text_heads"] == 8
    assert config["embed_dim"] == 512

    assert len(inventory) == 302
    assert sum(entry["byte_count"] for entry in inventory) == 605_109_252
    by_name = {entry["name"]: entry for entry in inventory}
    assert by_name["visual.conv1.weight"]["shape"] == [768, 3, 32, 32]
    assert by_name["visual.conv1.weight"]["dtype"] == "float32"
    assert by_name["transformer.resblocks.0.attn.in_proj_weight"]["shape"] == [1536, 512]
    assert by_name["logit_scale"]["shape"] == []
