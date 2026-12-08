"""Run-configuration parsing, validation, and resume compatibility."""
from __future__ import annotations

import pytest

from lightdp_fl.config import RunConfig, comparable_config, run_config_from_metadata


def test_mapping_round_trip_preserves_every_field() -> None:
    cfg = RunConfig(adapter_method="dynamic_ffa_lora", image_size=64, lora_rank=16, rank_init=4)
    assert RunConfig.from_mapping(cfg.to_mapping()) == cfg


def test_legacy_non_iid_key_maps_to_label_shards() -> None:
    assert RunConfig.from_mapping({"non-iid": True}).partition_method == "label_shards"


@pytest.mark.parametrize("changes, message", [
    ({"adapter_method": "ffa_lora"}, "image-size"),
    ({"adapter_method": "bogus"}, "adapter-method"),
    ({"adapter_method": "dynamic_ffa_lora", "image_size": 64, "rank_init": 9}, "rank-init"),
    ({"validation_fraction": 0.0}, "validation-fraction"),
])
def test_invalid_configurations_are_rejected(changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        RunConfig(**changes).validate()


def test_old_checkpoint_configs_remain_comparable() -> None:
    current = RunConfig(num_clients=5, max_colluders=1, max_stragglers=1)
    saved = current.snapshot()
    for new_key in ("adapter_method", "lora_rank", "rank_init", "round_timeout"):
        saved.pop(new_key)
    saved["learning_rate"] = 0.1  # key removed from the code
    left, right = comparable_config(saved, current)
    assert left == right
    changed = RunConfig(num_clients=5, max_colluders=1, max_stragglers=1, adapter_method="lora")
    left, right = comparable_config(saved, changed)
    assert left != right


def test_metadata_recovers_run_config_overrides() -> None:
    cfg = RunConfig(adapter_method="ffa_lora", image_size=64, tag="x")
    metadata = {**cfg.snapshot(), "run_id": "ignored", "dependencies": {}}
    assert RunConfig.from_mapping(run_config_from_metadata(metadata)) == cfg


def test_pyproject_defaults_and_shipped_configs_match_runconfig() -> None:
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    defaults = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    defaults = defaults["tool"]["flwr"]["app"]["config"]
    assert set(defaults) == set(RunConfig().to_mapping(include_resume=True))
    for path in sorted((root / "configs").rglob("*.toml")):
        overrides = tomllib.loads(path.read_text(encoding="utf-8"))
        assert set(overrides) <= set(defaults), path
        RunConfig.from_mapping({**defaults, **overrides}).validate()
