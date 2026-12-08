"""Noise-aware rank control (research contribution C1) and its noise model."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from lightdp_fl.adapters.rank import RankController, RankSettings
from lightdp_fl.privacy import Calibration, add_private_noise, aggregate_noise_variance

C_OUT = 256
MAX_RANK = 8


def _controller(policy: str, **overrides) -> RankController:
    settings = dict(
        max_rank=MAX_RANK, init_rank=2, step=2, min_trainable=1, energy_threshold=0.95,
        freeze_tolerance=0.05, warmup_rounds=2, update_interval=2, policy=policy, noise_z=2.0,
    )
    settings.update(overrides)
    return RankController(["layer"], {"layer": np.ones(MAX_RANK)}, RankSettings(**settings))


def _run(controller: RankController, rounds: int, signal: np.ndarray, sigma2: float,
         seed: int = 0) -> RankController:
    """Simulate the server's global B under the controller's noise model.

    The noise-free part of each trainable column moves toward ``signal``; the
    aggregated DP noise of every round it is trained accumulates undamped
    (the random-walk model the debiased policy assumes).
    """
    rng = np.random.default_rng(seed)
    clean = np.zeros((C_OUT, MAX_RANK))
    noise = np.zeros((C_OUT, MAX_RANK))
    for round_id in range(1, rounds + 1):
        for index in controller.plan.layers["layer"].trainable:
            clean[:, index] += 0.5 * (signal[:, index] - clean[:, index])
            noise[:, index] += rng.normal(0.0, math.sqrt(sigma2), C_OUT)
        controller.update(round_id, {"layer": clean + noise}, sigma2)
    return controller


def _low_rank_signal() -> np.ndarray:
    signal = np.zeros((C_OUT, MAX_RANK))
    signal[:, 0] = 1.0 / math.sqrt(C_OUT)  # one strong direction, unit norm
    signal[:, 1] = 0.05 / math.sqrt(C_OUT)
    return signal


def test_debiased_matches_energy_without_noise() -> None:
    signal = _low_rank_signal()
    signal[:, 1] = 0.9 / math.sqrt(C_OUT)  # saturated: both policies must grow
    energy = _run(_controller("energy"), 12, signal, 0.0)
    debiased = _run(_controller("debiased"), 12, signal, 0.0)
    assert energy.plan.to_json() == debiased.plan.to_json()
    assert energy.events == debiased.events
    assert energy.plan.layers["layer"].allocated > 2


def test_noise_drives_energy_policy_to_max_rank_but_not_debiased() -> None:
    # Per-round noise energy C_OUT * sigma2 = 0.064, far above the weak column.
    sigma2 = 2.5e-4
    energy = _run(_controller("energy"), 20, _low_rank_signal(), sigma2)
    debiased = _run(_controller("debiased"), 20, _low_rank_signal(), sigma2)
    assert energy.plan.layers["layer"].allocated == MAX_RANK
    assert debiased.plan.layers["layer"].allocated == 2
    assert len(debiased.plan.layers["layer"].trainable) <= 2


def test_pure_noise_columns_freeze_under_debiased_policy() -> None:
    controller = _run(_controller("debiased", energy_threshold=0.5), 10,
                      np.zeros((C_OUT, MAX_RANK)), 1e-3)
    layer = controller.plan.layers["layer"]
    assert layer.allocated == 2
    assert len(layer.trainable) == 1  # rank-min keeps one component trainable


def test_noise_accumulates_only_while_trainable_and_round_trips() -> None:
    controller = _controller("debiased", warmup_rounds=100)
    b = np.zeros((C_OUT, MAX_RANK))
    controller.update(1, {"layer": b}, 0.5)
    controller.update(2, {"layer": b}, 0.25)
    np.testing.assert_allclose(controller.noise_total["layer"][:2], [0.75, 0.75])
    np.testing.assert_allclose(controller.noise_total["layer"][2:], 0.0)
    restored = _controller("debiased", warmup_rounds=100)
    restored.load_state_dict(controller.state_dict())
    np.testing.assert_allclose(restored.noise_total["layer"], controller.noise_total["layer"])
    legacy = controller.state_dict()
    legacy.pop("noise_total")
    legacy.pop("noise_since_snapshot")
    restored.load_state_dict(legacy)
    np.testing.assert_allclose(restored.noise_total["layer"], 0.0)


def test_controller_rejects_bad_noise_and_policy() -> None:
    with pytest.raises(ValueError):
        _controller("energy").update(1, {"layer": np.zeros((C_OUT, MAX_RANK))}, -1.0)
    with pytest.raises(ValueError):
        _controller("unknown")


CAL = Calibration(normal_var=0.04, u=0.01, k=0.02, rho_round=0.1, eps=4.0, steps=10,
                  sensitivity=2.0)


@pytest.mark.parametrize("method", ["vanilla_dp", "smpc_dp", "lightdp"])
def test_aggregate_noise_variance_matches_mechanism(method: str) -> None:
    N, Cmax, Smax, P = 6, 1, 2, 20000
    active = [0, 2, 3, 5]  # two stragglers leave LightDP masks uncancelled
    noisy = [
        add_private_noise(torch.zeros(P), method, client, 4, N, Cmax, Smax, CAL, 7)
        for client in active
    ]
    empirical = float(torch.stack(noisy).mean(dim=0).var())
    expected = aggregate_noise_variance(method, CAL, len(active), N, Cmax, Smax)
    assert empirical == pytest.approx(expected, rel=0.05)


def test_aggregate_noise_variance_is_zero_without_dp() -> None:
    assert aggregate_noise_variance("no_dp", None, 3, 6, 1, 2) == 0.0
    with pytest.raises(ValueError):
        aggregate_noise_variance("lightdp", CAL, 0, 6, 1, 2)
