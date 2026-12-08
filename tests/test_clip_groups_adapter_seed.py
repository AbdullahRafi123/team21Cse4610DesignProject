"""W2 (head/adapter clip split) and W3 (adapter seed) invariants.

No downloads: models are built with ``use_pretrained=False``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from lightdp_fl.adapters.resnet import ResNetAdapterClassifier
from lightdp_fl.config import RunConfig, comparable_config
from lightdp_fl.model import arrays_to_flat
from lightdp_fl.privacy import calibrate
from lightdp_fl.training import (
    clip_client_delta,
    group_clip_bounds,
    protect_client_update,
    upload_head_mask,
)

NAMES = ["head.weight", "head.bias", "layer4.0.conv1.lora_B", "layer4.0.conv2.lora_B"]
SHAPES = [(10, 8), (10,), (6, 3), (6, 2)]  # dynamic uploads are column slices
CPU = torch.device("cpu")


def _cfg(**changes: object) -> RunConfig:
    values: dict[str, object] = dict(
        num_clients=5, max_colluders=1, max_stragglers=1, image_size=64,
        adapter_method="ffa_lora", method="smpc_dp", epsilon=1.0,
    )
    values.update(changes)
    cfg = RunConfig(**values)  # type: ignore[arg-type]
    cfg.validate()
    return cfg


def _arrays(rng: np.random.Generator, head_scale: float, adapter_scale: float) -> list[np.ndarray]:
    return [
        (rng.standard_normal(shape) * (head_scale if name.startswith("head.") else adapter_scale))
        .astype(np.float32)
        for name, shape in zip(NAMES, SHAPES)
    ]


def _mask() -> torch.Tensor:
    return upload_head_mask(NAMES, [np.zeros(s) for s in SHAPES], CPU)


def test_head_mask_follows_upload_layout() -> None:
    mask = _mask()
    assert mask.numel() == 80 + 10 + 18 + 12
    assert bool(mask[:90].all()) and not bool(mask[90:].any())
    with pytest.raises(ValueError):
        upload_head_mask(NAMES[:2], [np.zeros(1)], CPU)


def test_joint_clipping_is_numerically_unchanged() -> None:
    rng = np.random.default_rng(0)
    delta = arrays_to_flat(_arrays(rng, 3.0, 1.0), CPU)
    expected = delta * min(1.0, 1.0 / float(torch.linalg.vector_norm(delta)))
    metrics = clip_client_delta(delta, _cfg(), _mask())
    assert torch.equal(delta, expected)
    assert metrics["update_clipped"] == 1
    assert "head_clipped" not in metrics


def test_group_bounds_preserve_the_joint_sensitivity() -> None:
    for fraction in (0.05, 0.2, 0.5, 0.9):
        cfg = _cfg(clip_groups="head_adapter", head_clip_fraction=fraction, client_update_clip=2.5)
        bounds = group_clip_bounds(cfg)
        assert math.isclose(bounds["head"] ** 2 + bounds["adapter"] ** 2, 2.5 ** 2)


@pytest.mark.parametrize("fraction", [0.1, 0.2, 0.5, 0.9])
@pytest.mark.parametrize("scales", [(100.0, 0.001), (0.001, 100.0), (5.0, 5.0), (0.01, 0.01)])
def test_head_adapter_clipping_respects_every_bound(fraction: float, scales: tuple[float, float]) -> None:
    cfg = _cfg(clip_groups="head_adapter", head_clip_fraction=fraction)
    bounds = group_clip_bounds(cfg)
    mask = _mask()
    original = arrays_to_flat(_arrays(np.random.default_rng(1), *scales), CPU)
    delta = original.clone()
    metrics = clip_client_delta(delta, cfg, mask)
    tol = 1 + 1e-5
    assert float(torch.linalg.vector_norm(delta)) <= cfg.client_update_clip * tol
    for group, group_mask in (("head", mask), ("adapter", ~mask)):
        before = float(torch.linalg.vector_norm(original[group_mask]))
        after = float(torch.linalg.vector_norm(delta[group_mask]))
        assert after <= bounds[group] * tol
        assert math.isclose(metrics[f"{group}_update_norm"], before, rel_tol=1e-6)
        if before <= bounds[group]:  # a group inside its bound is untouched
            assert torch.equal(delta[group_mask], original[group_mask])
            assert metrics[f"{group}_clipped"] == 0
        else:
            assert metrics[f"{group}_clipped"] == 1


def test_head_adapter_clipping_needs_names() -> None:
    cfg = _cfg(clip_groups="head_adapter")
    with pytest.raises(ValueError, match="names"):
        clip_client_delta(torch.ones(4), cfg, None)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"head_clip_fraction": 0.0}, "head-clip-fraction"),
        ({"head_clip_fraction": 1.0}, "head-clip-fraction"),
        ({"clip_groups": "per_layer"}, "clip-groups"),
        ({"clip_groups": "head_adapter", "adapter_method": "head_only"}, "clip-groups"),
        ({"clip_groups": "head_adapter", "adapter_method": "none", "image_size": 224}, "clip-groups"),
        ({"clip_groups": "head_adapter", "method": "no_dp", "epsilon": 0.0}, "private"),
        ({"adapter_seed": -2}, "adapter-seed"),
    ],
)
def test_invalid_w2_w3_settings_are_rejected(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _cfg(**changes)


def test_adapter_seed_defaults_to_run_seed() -> None:
    assert _cfg(seed=11).effective_adapter_seed == 11
    assert _cfg(seed=11, adapter_seed=0).effective_adapter_seed == 0
    assert _cfg(seed=11, adapter_seed=5).effective_adapter_seed == 5


def test_runs_without_the_new_keys_stay_comparable() -> None:
    current = RunConfig(num_clients=5, max_colluders=1, max_stragglers=1)
    saved = current.snapshot()
    for key in ("clip_groups", "head_clip_fraction", "adapter_seed"):
        saved.pop(key)
    left, right = comparable_config(saved, current)
    assert left == right
    changed = RunConfig(num_clients=5, max_colluders=1, max_stragglers=1, adapter_seed=3)
    left, right = comparable_config(saved, changed)
    assert left != right


def _model(**kwargs: object) -> ResNetAdapterClassifier:
    return ResNetAdapterClassifier(rank=2, alpha=4.0, seed=7, train_a=False,
                                   use_pretrained=False, **kwargs)  # type: ignore[arg-type]


def _a_matrices(model: ResNetAdapterClassifier) -> dict[str, torch.Tensor]:
    return {name: module.lora_A.detach().clone() for name, module in model.adapters().items()}


def test_adapter_seed_changes_only_a() -> None:
    legacy, same, other = _model(), _model(adapter_seed=7), _model(adapter_seed=8)
    legacy_a, same_a, other_a = _a_matrices(legacy), _a_matrices(same), _a_matrices(other)
    assert legacy_a.keys() == other_a.keys() and len(legacy_a) == 5
    for name in legacy_a:
        assert torch.equal(legacy_a[name], same_a[name])  # None == run seed
        assert not torch.equal(legacy_a[name], other_a[name])
    for (name, left), (_, right) in zip(legacy.state_dict().items(), other.state_dict().items()):
        if not name.endswith("lora_A"):
            assert torch.equal(left, right), name  # head, layer4 and B untouched


def test_protect_client_update_group_clips_before_noise() -> None:
    cfg = _cfg(clip_groups="head_adapter", head_clip_fraction=0.2, epsilon=1e9)
    calibration = calibrate(cfg.epsilon, cfg.delta, 1, 2.0 * cfg.client_update_clip,
                            cfg.num_clients, cfg.max_colluders, cfg.max_stragglers)
    rng = np.random.default_rng(3)
    initial = [np.zeros(shape, dtype=np.float32) for shape in SHAPES]
    updated = _arrays(rng, 50.0, 50.0)
    protected, metrics = protect_client_update(
        initial, updated, cfg, 0, 1, calibration, CPU, upload_names=NAMES,
    )
    flat = arrays_to_flat(protected, CPU)
    mask = _mask()
    bounds = group_clip_bounds(cfg)
    # Noise at epsilon=1e9 is negligible against the bounds.
    assert math.isclose(float(torch.linalg.vector_norm(flat[mask])), bounds["head"], rel_tol=1e-3)
    assert math.isclose(float(torch.linalg.vector_norm(flat[~mask])), bounds["adapter"], rel_tol=1e-3)
    assert metrics["head_clipped"] == metrics["adapter_clipped"] == metrics["update_clipped"] == 1
    assert [a.shape for a in protected] == list(SHAPES)


def test_group_norm_row_reports_adapter_share_and_clip_pressure() -> None:
    from types import SimpleNamespace

    from lightdp_fl.strategy import StandardFedAvgStrategy

    owner = SimpleNamespace(cfg=_cfg(method="no_dp", epsilon=0.0, client_update_clip=1.0))
    uploads = [
        SimpleNamespace(metrics={"update_norm": 5.0, "head_update_norm": 3.0, "adapter_update_norm": 4.0}),
        SimpleNamespace(metrics={"update_norm": 0.5, "head_update_norm": 0.5, "adapter_update_norm": 0.0}),
    ]
    row = StandardFedAvgStrategy._group_norm_row(owner, uploads, include_joint=True)  # type: ignore[arg-type]
    assert row["mean_preclip_adapter_sq_share"] == pytest.approx((16 / 25 + 0.0) / 2)
    assert row["mean_preclip_update_norm"] == pytest.approx(2.75)
    assert row["clients_over_clip"] == 1
    assert "clients_over_clip" not in StandardFedAvgStrategy._group_norm_row(owner, uploads)  # type: ignore[arg-type]
