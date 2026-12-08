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
        if "sweeps" in path.relative_to(root / "configs").parts:
            continue  # sweep specs are validated in tests/test_sweep.py
        overrides = tomllib.loads(path.read_text(encoding="utf-8"))
        assert set(overrides) <= set(defaults), path
        RunConfig.from_mapping({**defaults, **overrides}).validate()



# Fields present in every saved run_config.json (checked 2026-12-08 over all
# 69 records). A field added later must get a frozen LEGACY_VALUES entry
# instead of being added here.
BASELINE_FIELDS = frozenset({
    "cache_dir", "clip", "delta", "device", "epsilon", "feature_batch", "image_size",
    "max_colluders", "max_records_per_client", "max_stragglers", "method", "num_clients",
    "num_server_rounds", "output_dir", "seed", "tag", "use_pretrained",
})


def test_every_later_field_has_a_frozen_legacy_value() -> None:
    from dataclasses import fields

    from lightdp_fl.config import LEGACY_VALUES

    names = {item.name for item in fields(RunConfig)} - {"resume"}
    assert set(LEGACY_VALUES) <= names
    missing = sorted(names - BASELINE_FIELDS - set(LEGACY_VALUES))
    assert not missing, f"add LEGACY_VALUES entries for {missing}"


def _old_record() -> dict:
    from lightdp_fl.config import LEGACY_VALUES

    record = RunConfig(num_clients=5, max_colluders=1, max_stragglers=1).snapshot()
    for key in LEGACY_VALUES:
        record.pop(key, None)
    return record


def test_a_changed_default_does_not_relabel_old_records(monkeypatch) -> None:
    field = RunConfig.__dataclass_fields__["adapter_seed"]
    monkeypatch.setattr(field, "default", 5)
    current = RunConfig(num_clients=5, max_colluders=1, max_stragglers=1, adapter_seed=5)
    left, right = comparable_config(_old_record(), current)
    assert left != right  # the old record ran with the legacy value -1
    legacy = RunConfig(num_clients=5, max_colluders=1, max_stragglers=1, adapter_seed=-1)
    left, right = comparable_config(_old_record(), legacy)
    assert left == right


def test_metadata_fills_missing_keys_from_frozen_legacy_values() -> None:
    from lightdp_fl.sweep import normalized_config

    drifted_defaults = {"clip-groups": "head_adapter", "adapter-seed": 7, "head-lr-multiplier": 2.0}
    values = normalized_config(run_config_from_metadata(_old_record()), drifted_defaults)
    assert (values["clip_groups"], values["adapter_seed"], values["head_lr_multiplier"]) == ("joint", -1, 1.0)


def test_metadata_missing_a_baseline_key_is_rejected() -> None:
    record = _old_record()
    record.pop("seed")
    with pytest.raises(KeyError, match="seed"):
        run_config_from_metadata(record)


def test_head_lr_multiplier_groups() -> None:
    import torch

    from lightdp_fl.training import _parameter_groups

    params = {"head.weight": torch.nn.Parameter(torch.zeros(2)),
              "layer4.0.conv1.lora_B": torch.nn.Parameter(torch.zeros(2))}
    base = RunConfig(adapter_method="ffa_lora", image_size=64, local_learning_rate=0.05)
    assert _parameter_groups(params, base) == list(params.values())
    scaled = RunConfig(adapter_method="ffa_lora", image_size=64, local_learning_rate=0.05,
                       head_lr_multiplier=4.0)
    head, rest = _parameter_groups(params, scaled)
    assert head["lr"] == pytest.approx(0.2) and head["params"][0] is params["head.weight"]
    assert "lr" not in rest and rest["params"][0] is params["layer4.0.conv1.lora_B"]
    with pytest.raises(ValueError, match="head-lr-multiplier"):
        RunConfig(head_lr_multiplier=2.0).validate()
    with pytest.raises(ValueError, match="head-lr-multiplier"):
        RunConfig(adapter_method="ffa_lora", image_size=64, head_lr_multiplier=0.0).validate()


def test_pre_fedavg_records_are_refused() -> None:
    record = {**_old_record(), "learning_rate": 1.0, "microbatch": 8}
    with pytest.raises(ValueError, match="pre-FedAvg"):
        run_config_from_metadata(record)
