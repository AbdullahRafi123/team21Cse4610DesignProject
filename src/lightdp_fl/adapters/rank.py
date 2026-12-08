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
newest directions carry a significant share of the energy. Upload cost per
round is proportional to the number of trainable components; download cost to
the number of allocated components. This is a project design, adapted from the
general dynamic-rank idea of Fed-DLoRA (Li et al., 2026), not a
re-implementation of that paper's rank/selection/bandwidth optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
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
        self.snapshots: dict[str, np.ndarray] = {}
        self.events: list[dict[str, Any]] = []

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

    def update(self, completed_round: int, b_matrices: Mapping[str, np.ndarray]) -> RankPlan:
        """Advance the schedule after aggregating ``completed_round``."""
        for layer in self.plan.layers.values():
            for index in layer.trainable:
                layer.ages[index] = layer.ages.get(index, 0) + 1
        if not self.is_update_round(completed_round):
            return self.plan
        s = self.settings
        for name, layer in self.plan.layers.items():
            b = np.asarray(b_matrices[name], dtype=np.float64)
            previous = self.snapshots.get(name)
            frozen_now: list[int] = []
            if previous is not None:
                drift = {}
                for index in layer.trainable:
                    norm = float(np.linalg.norm(b[:, index]))
                    change = float(np.linalg.norm(b[:, index] - previous[:, index]))
                    drift[index] = change / max(norm, 1e-12)
                eligible = [
                    index for index in layer.trainable
                    if layer.ages.get(index, 0) >= s.update_interval
                    and drift[index] < s.freeze_tolerance
                ]
                # Keep the most-changing components when rank-min would be violated.
                eligible.sort(key=lambda index: drift[index])
                budget = max(0, len(layer.trainable) - s.min_trainable)
                frozen_now = sorted(eligible[:budget])
                layer.trainable = [i for i in layer.trainable if i not in frozen_now]

            grown: list[int] = []
            energy = self.importance(name, b[:, :layer.allocated]) ** 2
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
            if frozen_now or grown:
                self.events.append({
                    "round": completed_round, "layer": name,
                    "frozen": frozen_now, "grown": grown,
                    "allocated": layer.allocated, "trainable": len(layer.trainable),
                })
        return self.plan

    def state_dict(self) -> dict[str, Any]:
        return {
            "plan": {
                name: {"allocated": layer.allocated, "trainable": layer.trainable,
                       "ages": {str(k): v for k, v in layer.ages.items()}}
                for name, layer in self.plan.layers.items()
            },
            "snapshots": {name: value.tolist() for name, value in self.snapshots.items()},
            "events": self.events,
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
