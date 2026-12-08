"""Validated run configuration shared by the ServerApp, ClientApp, and scripts.

Every field maps one-to-one to a kebab-case key in ``[tool.flwr.app.config]``
(``local_epochs`` <-> ``local-epochs``). Add new keys in three places: this
dataclass, ``pyproject.toml`` defaults, and ``docs/CONFIGURATION.md``.
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, cast

from .run_tracking import machine_id

Method = Literal["no_dp", "vanilla_dp", "smpc_dp", "lightdp"]
TrainingAlgorithm = Literal["fedavg", "clipped_fedavg"]
PartitionMethod = Literal["iid", "label_shards", "dirichlet"]
ClientDataMode = Literal["partitioned_cifar10", "local_npz"]
AdapterMethod = Literal["none", "lora", "ffa_lora", "dynamic_ffa_lora"]

METHODS: tuple[str, ...] = ("no_dp", "vanilla_dp", "smpc_dp", "lightdp")
TRAINING_ALGORITHMS: tuple[str, ...] = ("fedavg", "clipped_fedavg")
PARTITION_METHODS: tuple[str, ...] = ("iid", "label_shards", "dirichlet")
CLIENT_DATA_MODES: tuple[str, ...] = ("partitioned_cifar10", "local_npz")
ADAPTER_METHODS: tuple[str, ...] = ("none", "lora", "ffa_lora", "dynamic_ffa_lora")

# Adapter models cache ResNet-18 layer3 activations, whose size grows with the
# square of the input resolution. 128 px keeps a full CIFAR-10 cache near 3 GB.
MAX_ADAPTER_IMAGE_SIZE = 128


def config_key(field_name: str) -> str:
    """Return the Flower run-config key for a dataclass field name."""
    return field_name.replace("_", "-")


@dataclass(frozen=True)
class RunConfig:
    seed: int = 2026
    num_clients: int = 50
    num_server_rounds: int = 8
    max_colluders: int = 10
    max_stragglers: int = 10
    epsilon: float = 6.0
    delta: float = 1e-5
    clip: float = 1.0
    client_update_clip: float = 1.0
    image_size: int = 224
    feature_batch: int = 128
    method: Method = "no_dp"
    training_algorithm: TrainingAlgorithm = "fedavg"
    partition_method: PartitionMethod = "iid"
    client_data_mode: ClientDataMode = "partitioned_cifar10"
    simulate_stragglers: bool = True
    dirichlet_alpha: float = 0.5
    validation_fraction: float = 0.1
    local_epochs: int = 1
    batch_size: int = 32
    local_learning_rate: float = 0.01
    local_momentum: float = 0.9
    fraction_fit: float = 1.0
    round_timeout: float = 300.0
    max_records_per_client: int = 0
    use_pretrained: bool = True
    cache_dir: str = ".cache/lightdp_flower"
    output_dir: str = "results/experiments"
    tag: str = "auto"
    git_track_results: bool = True
    device: str = "auto"
    resume: bool = False
    # Parameter-efficient adapters (see docs/DYNAMIC_FFA_LORA.md).
    adapter_method: AdapterMethod = "none"
    lora_rank: int = 8
    lora_alpha: float = 16.0
    rank_init: int = 2
    rank_step: int = 2
    rank_min: int = 1
    rank_energy_threshold: float = 0.95
    rank_freeze_tolerance: float = 0.05
    rank_warmup_rounds: int = 3
    rank_update_interval: int = 2

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> "RunConfig":
        """Build a configuration from Flower's kebab-case run-config mapping."""
        values: dict[str, Any] = {}
        for item in fields(cls):
            key = config_key(item.name)
            default = item.default
            if default is MISSING:  # pragma: no cover - every field has a default
                raise TypeError(f"RunConfig.{item.name} needs a default")
            raw = cfg.get(key, default)
            if item.name == "partition_method" and key not in cfg:
                # Legacy boolean key used by early project configurations.
                raw = "label_shards" if cfg.get("non-iid", False) else default
            values[item.name] = _coerce(raw, default)
        return cls(**values)

    def to_mapping(self, *, include_resume: bool = False) -> dict[str, Any]:
        """Return Flower run-config values for every field."""
        return {
            config_key(name): value
            for name, value in asdict(self).items()
            if include_resume or name != "resume"
        }

    def snapshot(self) -> dict[str, Any]:
        """Field values (snake_case) without the operational ``resume`` flag."""
        return {name: value for name, value in asdict(self).items() if name != "resume"}

    @property
    def uses_adapters(self) -> bool:
        return self.adapter_method != "none"

    @property
    def dynamic_rank(self) -> bool:
        return self.adapter_method == "dynamic_ffa_lora"

    @property
    def feature_stage(self) -> str:
        """Backbone stage whose frozen activations are cached for the model."""
        return "layer3" if self.uses_adapters else "pooled"

    @property
    def cache_path(self) -> Path:
        return Path(self.cache_dir).expanduser().resolve()

    @property
    def run_output_dir(self) -> Path:
        output_root = Path(self.output_dir).expanduser().resolve()
        machine_run_dir = output_root / machine_id() / self.tag
        legacy_run_dir = output_root / self.tag
        # Let existing pre-partition runs resume in place on their originating machine.
        if (
            self.resume
            and not (machine_run_dir / "run_config.json").is_file()
            and (legacy_run_dir / "run_config.json").is_file()
        ):
            return legacy_run_dir
        return machine_run_dir

    @property
    def checkpoint_dir(self) -> Path:
        """Keep binary artifacts isolated inside their experiment's output folder."""
        return self.run_output_dir / "checkpoints"

    def validate(self) -> None:
        _require_choice("method", self.method, METHODS)
        _require_choice("training-algorithm", self.training_algorithm, TRAINING_ALGORITHMS)
        _require_choice("partition-method", self.partition_method, PARTITION_METHODS)
        _require_choice("client-data-mode", self.client_data_mode, CLIENT_DATA_MODES)
        _require_choice("adapter-method", self.adapter_method, ADAPTER_METHODS)
        if self.num_clients <= 0:
            raise ValueError("num-clients must be > 0")
        if self.num_server_rounds <= 0:
            raise ValueError("num-server-rounds must be > 0")
        if self.max_colluders < 0 or self.max_stragglers < 0:
            raise ValueError("max-colluders/max-stragglers must be >= 0")
        if (
            self.method != "no_dp"
            and self.num_clients <= self.max_colluders + self.max_stragglers
        ):
            raise ValueError("Need num-clients > max-colluders + max-stragglers")
        if self.method != "no_dp" and self.fraction_fit != 1.0:
            raise ValueError(
                "Privacy calibration currently requires fraction-fit=1.0 for FedAvg client updates"
            )
        if self.max_records_per_client < 0:
            raise ValueError("max-records-per-client must be >= 0")
        if not math.isfinite(self.dirichlet_alpha) or self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet-alpha must be finite and > 0")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError(
                "validation-fraction must be in (0, 1); validation-based model "
                "selection needs a holdout"
            )
        if self.num_clients > int(50000 * (1.0 - self.validation_fraction)):
            raise ValueError(
                "num-clients cannot exceed the training records remaining "
                "after validation holdout"
            )
        if self.local_epochs <= 0 or self.batch_size <= 0:
            raise ValueError("local-epochs and batch-size must be > 0")
        if not math.isfinite(self.local_learning_rate) or self.local_learning_rate <= 0:
            raise ValueError("local-learning-rate must be finite and > 0")
        if not 0.0 <= self.local_momentum < 1.0:
            raise ValueError("local-momentum must be in [0, 1)")
        if not 0.0 < self.fraction_fit <= 1.0:
            raise ValueError("fraction-fit must be in (0, 1]")
        if not math.isfinite(self.round_timeout) or self.round_timeout <= 0:
            raise ValueError("round-timeout must be finite and > 0")
        if not 0.0 < self.delta < 1.0:
            raise ValueError("delta must be between 0 and 1")
        if not math.isfinite(self.epsilon):
            raise ValueError("epsilon must be finite")
        if self.method != "no_dp" and self.epsilon <= 0:
            raise ValueError("epsilon must be > 0 for private methods")
        if not math.isfinite(self.clip) or self.clip <= 0:
            raise ValueError("clip must be finite and > 0")
        if not math.isfinite(self.client_update_clip) or self.client_update_clip <= 0:
            raise ValueError("client-update-clip must be finite and > 0")
        if self.image_size <= 0 or self.feature_batch <= 0:
            raise ValueError("image-size and feature-batch must both be > 0")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.tag):
            raise ValueError(
                "tag must start with a letter or digit and contain only letters, digits, '.', '_' or '-'"
            )
        self._validate_adapters()

    def _validate_adapters(self) -> None:
        if not self.uses_adapters:
            return
        if not 32 <= self.image_size <= MAX_ADAPTER_IMAGE_SIZE:
            raise ValueError(
                f"Adapter models cache ResNet-18 layer3 activations; image-size must be in "
                f"[32, {MAX_ADAPTER_IMAGE_SIZE}] (got {self.image_size}). "
                "Use configs/adapters/*.toml, which set image-size=64."
            )
        if self.lora_rank <= 0:
            raise ValueError("lora-rank must be > 0")
        if not math.isfinite(self.lora_alpha) or self.lora_alpha <= 0:
            raise ValueError("lora-alpha must be finite and > 0")
        if not self.dynamic_rank:
            return
        if not 1 <= self.rank_min <= self.rank_init <= self.lora_rank:
            raise ValueError("Need 1 <= rank-min <= rank-init <= lora-rank")
        if self.rank_step <= 0:
            raise ValueError("rank-step must be > 0")
        if not 0.0 < self.rank_energy_threshold <= 1.0:
            raise ValueError("rank-energy-threshold must be in (0, 1]")
        if not math.isfinite(self.rank_freeze_tolerance) or self.rank_freeze_tolerance < 0:
            raise ValueError("rank-freeze-tolerance must be finite and >= 0")
        if self.rank_warmup_rounds < 0 or self.rank_update_interval <= 0:
            raise ValueError("rank-warmup-rounds must be >= 0 and rank-update-interval > 0")


def _require_choice(key: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{key} must be one of {sorted(choices)}, got {value!r}")


def _coerce(value: Any, default: Any) -> Any:
    """Convert a TOML/CLI scalar to the type of the field default."""
    if isinstance(default, bool):
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes"}:
                return True
            if lowered in {"false", "0", "no"}:
                return False
            raise ValueError(f"Cannot interpret {value!r} as a boolean")
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return cast(Any, str(value))


def run_config_from_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Recover Flower run-config overrides from a saved ``run_config.json``.

    Fields absent from older records keep their current defaults, which
    reproduce the behavior of the code that wrote those records.
    """
    return {
        config_key(item.name): metadata[item.name]
        for item in fields(RunConfig)
        if item.name != "resume" and item.name in metadata
    }


def comparable_config(saved: Mapping[str, Any], current: RunConfig) -> tuple[dict, dict]:
    """Return saved/current config dictionaries normalized for resume checks.

    Keys added after a checkpoint was written are ignored when the current run
    uses their default (the behavior of the code that wrote the checkpoint).
    Keys removed from the code are ignored on the saved side.
    """
    defaults = {item.name: item.default for item in fields(RunConfig)}
    expected = {key: value for key, value in asdict(current).items() if key != "resume"}
    saved_dict = {key: value for key, value in saved.items() if key in defaults}
    for key in list(expected):
        if key not in saved_dict and expected[key] == defaults[key]:
            expected.pop(key)
    # Older checkpoints did not store these operational keys.
    for key in ("git_track_results", "round_timeout"):
        if key not in saved_dict:
            expected.pop(key, None)
    return saved_dict, expected
