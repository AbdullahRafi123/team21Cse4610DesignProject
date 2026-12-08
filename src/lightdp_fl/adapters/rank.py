"""Server-side rank schedule for Dynamic FFA-LoRA (the project's proposed method).

Notation for one adapted layer with maximum rank ``R``: the frozen projection
``A`` has rows ``a_i`` and the trained matrix ``B`` has columns ``b_i``. The
layer update is ``ΔW = s · Σ_i b_i a_i^T`` and each rank-one term has
importance ``e_i = ||b_i|| · ||a_i||`` (its Frobenius norm).

Each component is in one of three states:

* **inactive** (``i >= allocated``): ``b_i = 0``; not sent in either direction.
* **trainable**: trained by clients and uploaded every round.
* **frozen**: kept in the global model (downloaded) but no longer trained or
  uploaded. Freezing keeps the function unchanged, unlike pruning.

Every ``rank-update-interval`` rounds after ``rank-warmup-rounds``:

1. **Freeze converged directions.** A trainable component whose relative
   change since the previous update, ``||b_i(t) - b_i(t')|| / ||b_i(t)||``, is
   below ``rank-freeze-tolerance`` is frozen. At least ``rank-min`` components
   stay trainable (the most-changing ones are kept).
2. **Grow saturated layers.** Sort all allocated components by importance;
   if every one of them is needed to reach the fraction
   ``rank-energy-threshold`` of the layer's squared importance, the layer is
   using all of its capacity and ``rank-step`` new components are activated
   (up to ``lora-rank``). New columns of ``B`` start at zero, so growth does
   not change the model's function.

Because new components start small, a layer cannot grow again until its
newest directions carry a significant share of the energy.

**Rank policies** (``rank-policy``). Under client-level DP every aggregated
update carries Gaussian noise of known per-coordinate variance ``σ²_t`` (see
:func:`lightdp_fl.privacy.aggregate_noise_variance`). Noise accumulates in each
trainable column of ``B``: for column ``i`` with ``C_out`` coordinates,
``E||b̂_i||² = ||b_i||² + C_out · V_i`` where ``V_i`` is the sum of ``σ²_t``
over the rounds in which ``i`` was trained. The same holds for the drift
between two schedule updates. This bias is identical across columns, so it
flattens the energy spectrum (spurious growth) and keeps drift high (no
freezing).

* ``energy`` (default, unchanged behaviour): use raw ``||b̂_i||`` and raw drift.
* ``debiased`` (contribution C1, docs/research): subtract the expected noise
  energy and require significance. With ``n_i = C_out · V_i`` and a noise
  energy standard deviation of ``sqrt(2 / C_out) · n_i`` (chi-square),
  ``signal_i = max(||b̂_i||² - n_i - z · sqrt(2 / C_out) · n_i, 0)`` replaces
  ``||b_i||²`` in the growth rule, and a trainable component is frozen when
  its excess drift energy ``||Δb̂_i||² - d_i`` is at most
  ``max(z · sqrt(2 / C_out) · d_i, tol² · signal_i)``: its change is either
  below the relative tolerance or indistinguishable from noise. With zero
  noise both rules reduce to the ``energy`` policy (up to ``<`` vs ``<=``).

Every input is the aggregated (already privatized) ``B``, the public seeded
``A``, and mechanism constants known to the server, so either policy is
post-processing and does not consume privacy budget. Upload cost per
round is proportional to the number of trainable components; download cost to
the number of allocated components. This is a project design, adapted from the
general dynamic-rank idea of Fed-DLoRA (Li et al., 2026), not a
re-implementation of that paper's rank/selection/bandwidth optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Mapping

import numpy as np


@dataclass
class LayerRank:
    allocated: int
    trainable: list[int]
    ages: dict[int, int] = field(default_factory=dict)

    @property
    def frozen(self) -> list[int]:
        trainable = set(self.trainable)
        return [index for index in range(self.allocated) if index not in trainable]


@dataclass
class RankPlan:
    """Per-layer allocation broadcast to clients with each round's FitIns."""

    layers: dict[str, LayerRank]

    def to_json(self) -> str:
        return json.dumps(
            {name: [layer.allocated, layer.trainable] for name, layer in self.layers.items()},
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, payload: str) -> "RankPlan":
        raw = json.loads(payload)
        return cls({
            name: LayerRank(int(allocated), [int(i) for i in trainable])
            for name, (allocated, trainable) in raw.items()
        })

    @classmethod
    def full(cls, layer_names: list[str], rank: int) -> "RankPlan":
        return cls({name: LayerRank(rank, list(range(rank))) for name in layer_names})

    def summary(self) -> dict[str, Any]:
        allocated = [layer.allocated for layer in self.layers.values()]
        trainable = [len(layer.trainable) for layer in self.layers.values()]
        return {
            "rank_allocated_total": int(sum(allocated)),
            "rank_trainable_total": int(sum(trainable)),
            "rank_allocated_by_layer": "|".join(str(v) for v in allocated),
            "rank_trainable_by_layer": "|".join(str(v) for v in trainable),
        }


@dataclass(frozen=True)
class RankSettings:
    max_rank: int
    init_rank: int
    step: int
    min_trainable: int
    energy_threshold: float
    freeze_tolerance: float
    warmup_rounds: int
    update_interval: int
    policy: str = "energy"
    noise_z: float = 2.0


RANK_POLICIES: tuple[str, ...] = ("energy", "debiased")


class RankController:
    """Deterministic rank schedule driven only by the aggregated global B."""

    def __init__(self, layer_names: list[str], a_row_norms: Mapping[str, np.ndarray],
                 settings: RankSettings) -> None:
        self.settings = settings
        self.a_row_norms = {name: np.asarray(a_row_norms[name], dtype=np.float64)
                            for name in layer_names}
        self.plan = RankPlan({
            name: LayerRank(
                settings.init_rank,
                list(range(settings.init_rank)),
                {index: 0 for index in range(settings.init_rank)},
            )
            for name in layer_names
        })
        if settings.policy not in RANK_POLICIES:
            raise ValueError(f"rank policy must be one of {RANK_POLICIES}, got {settings.policy!r}")
        self.snapshots: dict[str, np.ndarray] = {}
        self.events: list[dict[str, Any]] = []
        # Accumulated per-coordinate noise variance in each column of B since
        # initialisation (``noise_total``) and since the last snapshot
        # (``noise_since_snapshot``). Both stay zero without DP.
        self.noise_total = {name: np.zeros(settings.max_rank) for name in layer_names}
        self.noise_since_snapshot = {name: np.zeros(settings.max_rank) for name in layer_names}

    def is_update_round(self, completed_round: int) -> bool:
        s = self.settings
        return (
            completed_round >= s.warmup_rounds
            and (completed_round - s.warmup_rounds) % s.update_interval == 0
        )

    def importance(self, name: str, b_matrix: np.ndarray) -> np.ndarray:
        """Return ``||b_i|| * ||a_i||`` for the leading columns of ``b_matrix`` (out x k)."""
        columns = b_matrix.shape[1]
        return np.linalg.norm(b_matrix, axis=0) * self.a_row_norms[name][:columns]

    def signal_energy(self, name: str, b_matrix: np.ndarray) -> np.ndarray:
        """Squared importance of the leading columns, noise-debiased under ``debiased``."""
        columns = b_matrix.shape[1]
        raw = np.square(np.linalg.norm(b_matrix, axis=0))
        if self.settings.policy == "debiased":
            c_out = b_matrix.shape[0]
            noise = c_out * self.noise_total[name][:columns]
            margin = self.settings.noise_z * np.sqrt(2.0 / c_out) * noise
            raw = np.maximum(raw - noise - margin, 0.0)
        return raw * np.square(self.a_row_norms[name][:columns])

    def update(
        self,
        completed_round: int,
        b_matrices: Mapping[str, np.ndarray],
        noise_variance: float = 0.0,
    ) -> RankPlan:
        """Advance the schedule after aggregating ``completed_round``.

        ``noise_variance`` is the per-coordinate variance of the DP noise added
        to the trainable coordinates of the global model in that round (zero
        without DP). It is recorded for every policy; only ``debiased`` uses it.
        """
        if not math.isfinite(noise_variance) or noise_variance < 0:
            raise ValueError("noise_variance must be finite and >= 0")
        for name, layer in self.plan.layers.items():
            for index in layer.trainable:
                layer.ages[index] = layer.ages.get(index, 0) + 1
                self.noise_total[name][index] += noise_variance
                self.noise_since_snapshot[name][index] += noise_variance
        if not self.is_update_round(completed_round):
            return self.plan
        s = self.settings
        for name, layer in self.plan.layers.items():
            b = np.asarray(b_matrices[name], dtype=np.float64)
            previous = self.snapshots.get(name)
            frozen_now: list[int] = []
            if previous is not None:
                drift = {
                    index: self._freeze_score(name, b, previous, index)
                    for index in layer.trainable
                }
                eligible = [
                    index for index in layer.trainable
                    if layer.ages.get(index, 0) >= s.update_interval
                    and drift[index] < 1.0
                ]
                # Keep the most-changing components when rank-min would be violated.
                eligible.sort(key=lambda index: drift[index])
                budget = max(0, len(layer.trainable) - s.min_trainable)
                frozen_now = sorted(eligible[:budget])
                layer.trainable = [i for i in layer.trainable if i not in frozen_now]

            grown: list[int] = []
            energy = self.signal_energy(name, b[:, :layer.allocated])
            total = float(energy.sum())
            if total > 0 and layer.allocated < s.max_rank:
                shares = np.sort(energy)[::-1].cumsum() / total
                needed = int(np.searchsorted(shares, s.energy_threshold - 1e-12) + 1)
                if needed >= layer.allocated:
                    new_allocated = min(s.max_rank, layer.allocated + s.step)
                    grown = list(range(layer.allocated, new_allocated))
                    layer.allocated = new_allocated
                    layer.trainable = sorted(layer.trainable + grown)
                    layer.ages.update({index: 0 for index in grown})
            self.snapshots[name] = b.copy()
            self.noise_since_snapshot[name][:] = 0.0
            if frozen_now or grown:
                self.events.append({
                    "round": completed_round, "layer": name,
                    "frozen": frozen_now, "grown": grown,
                    "allocated": layer.allocated, "trainable": len(layer.trainable),
                })
        return self.plan

    def _freeze_score(self, name: str, b: np.ndarray, previous: np.ndarray, index: int) -> float:
        """Return a score below 1.0 when component ``index`` should be frozen.

        ``energy``: relative drift divided by the tolerance. ``debiased``: the
        excess drift energy divided by the larger of its noise significance
        margin and the tolerance-scaled debiased signal energy.
        """
        s = self.settings
        change = float(np.sum(np.square(b[:, index] - previous[:, index])))
        norm_sq = float(np.sum(np.square(b[:, index])))
        if s.policy == "energy":
            relative = math.sqrt(change) / max(math.sqrt(norm_sq), 1e-12)
            return relative / s.freeze_tolerance if s.freeze_tolerance > 0 else math.inf
        c_out = b.shape[0]
        root = math.sqrt(2.0 / c_out)
        drift_noise = c_out * float(self.noise_since_snapshot[name][index])
        total_noise = c_out * float(self.noise_total[name][index])
        signal = max(norm_sq - total_noise - s.noise_z * root * total_noise, 0.0)
        excess = change - drift_noise
        allowance = max(s.noise_z * root * drift_noise, s.freeze_tolerance**2 * signal)
        if allowance <= 0.0:
            return 0.0 if excess <= 0.0 else math.inf
        return max(excess, 0.0) / allowance if excess > 0.0 else 0.0

    def state_dict(self) -> dict[str, Any]:
        return {
            "plan": {
                name: {"allocated": layer.allocated, "trainable": layer.trainable,
                       "ages": {str(k): v for k, v in layer.ages.items()}}
                for name, layer in self.plan.layers.items()
            },
            "snapshots": {name: value.tolist() for name, value in self.snapshots.items()},
            "events": self.events,
            "noise_total": {name: value.tolist() for name, value in self.noise_total.items()},
            "noise_since_snapshot": {
                name: value.tolist() for name, value in self.noise_since_snapshot.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.plan = RankPlan({
            name: LayerRank(
                int(entry["allocated"]),
                [int(i) for i in entry["trainable"]],
                {int(k): int(v) for k, v in entry.get("ages", {}).items()},
            )
            for name, entry in state["plan"].items()
        })
        self.snapshots = {
            name: np.asarray(value, dtype=np.float64)
            for name, value in state.get("snapshots", {}).items()
        }
        self.events = list(state.get("events", []))
        # Checkpoints written before noise tracking existed had no DP-aware
        # policy, so zero accumulated noise is the faithful default.
        for key in ("noise_total", "noise_since_snapshot"):
            saved = state.get(key, {})
            target = getattr(self, key)
            for name in target:
                target[name] = (
                    np.asarray(saved[name], dtype=np.float64) if name in saved
                    else np.zeros(self.settings.max_rank)
                )
