"""Behavior of the Dynamic FFA-LoRA rank schedule."""
from __future__ import annotations

import numpy as np

from lightdp_fl.adapters.rank import RankController, RankPlan, RankSettings


def _controller(**overrides) -> RankController:
    settings = dict(
        max_rank=6, init_rank=2, step=2, min_trainable=1, energy_threshold=0.95,
        freeze_tolerance=0.05, warmup_rounds=1, update_interval=1,
    )
    settings.update(overrides)
    return RankController(["layer"], {"layer": np.ones(6)}, RankSettings(**settings))


def _b(columns: list[float], out: int = 3) -> np.ndarray:
    b = np.zeros((out, 6))
    for index, value in enumerate(columns):
        b[0, index] = value
    return b


def test_saturated_layer_grows_by_step() -> None:
    controller = _controller()
    plan = controller.update(1, {"layer": _b([1.0, 0.9])})
    layer = plan.layers["layer"]
    assert layer.allocated == 4
    assert layer.trainable == [0, 1, 2, 3]


def test_concentrated_energy_does_not_grow() -> None:
    controller = _controller()
    plan = controller.update(1, {"layer": _b([1.0, 0.01])})
    assert plan.layers["layer"].allocated == 2


def test_converged_components_freeze_but_respect_minimum() -> None:
    controller = _controller(energy_threshold=0.5)  # top component suffices: no growth
    controller.update(1, {"layer": _b([1.0, 0.5])})
    # Both columns unchanged since the previous snapshot -> both converged,
    # but rank-min keeps one trainable.
    plan = controller.update(2, {"layer": _b([1.0, 0.5])})
    layer = plan.layers["layer"]
    assert len(layer.trainable) == 1
    assert layer.frozen and layer.allocated == 2


def test_moving_component_stays_trainable() -> None:
    controller = _controller(energy_threshold=0.5)
    controller.update(1, {"layer": _b([1.0, 0.5])})
    plan = controller.update(2, {"layer": _b([1.0, 0.9])})
    assert plan.layers["layer"].trainable == [1]


def test_no_change_before_warmup_and_between_intervals() -> None:
    controller = _controller(warmup_rounds=3, update_interval=2)
    for round_id in (1, 2, 4):
        controller.update(round_id, {"layer": _b([1.0, 1.0])})
        assert not controller.is_update_round(round_id)
    assert controller.plan.layers["layer"].allocated == 2
    assert controller.is_update_round(3) and controller.is_update_round(5)


def test_state_and_plan_round_trip() -> None:
    controller = _controller()
    controller.update(1, {"layer": _b([1.0, 0.9])})
    restored = _controller()
    restored.load_state_dict(controller.state_dict())
    assert restored.plan.to_json() == controller.plan.to_json()
    np.testing.assert_allclose(restored.snapshots["layer"], controller.snapshots["layer"])
    assert RankPlan.from_json(controller.plan.to_json()).to_json() == controller.plan.to_json()
