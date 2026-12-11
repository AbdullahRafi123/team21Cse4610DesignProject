"""Focused tests for the C1 noise-probe script's round-T B read (N1 gate).

The probe must pair round-T global B with T rounds of noise, so it reads the
server checkpoint and asserts its round; ``final_model.pt`` holds the
validation-selected model and is read only with ``--b-source final_model``.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "c1_noise_probe_analysis.py"


def _load():
    spec = importlib.util.spec_from_file_location("c1_noise_probe_analysis", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("c1_noise_probe_analysis", module)
    spec.loader.exec_module(module)
    return module


probe = _load()

LAYERS = ("layer4.0.conv1", "layer4.1.conv2")


def _make_run(tmp_path: Path, *, rounds: int = 3, checkpoint_round: int = 3,
              adapter_method: str = "ffa_lora", b_shape=(6, 2, 1, 1)) -> tuple[Path, dict]:
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps(
        {"adapter_method": adapter_method, "num_server_rounds": rounds}), encoding="utf-8")
    generator = torch.Generator().manual_seed(0)
    selected = {}   # the validation-selected model: different B values
    round_t = []
    for name in LAYERS:
        selected[f"{name}.lora_A"] = torch.randn(2, 4, 3, 3, generator=generator)
        selected[f"{name}.lora_B"] = torch.randn(*b_shape, generator=generator)
        round_t.append(torch.randn(*b_shape, generator=generator))
    selected["head.weight"] = torch.randn(10, 6, generator=generator)
    torch.save(selected, run / "checkpoints" / "final_model.pt")
    head = [torch.randn(10, 6, generator=generator), torch.randn(10, generator=generator)]
    torch.save({"round": checkpoint_round, "parameters": head + round_t},
               run / "checkpoints" / "fedavg_server_checkpoint.pt")
    return run, {"selected": selected, "round_t": round_t}


def test_round_t_read_returns_checkpoint_b_in_layer_order(tmp_path):
    run, data = _make_run(tmp_path)
    result = probe._round_t_b(run)
    assert list(result) == list(LAYERS)
    for name, expected in zip(LAYERS, data["round_t"]):
        assert result[name].dtype == torch.float64
        assert result[name].shape == (6, 2)
        assert torch.equal(result[name], expected.reshape(6, -1).double())
        assert not torch.equal(result[name], data["selected"][f"{name}.lora_B"].reshape(6, -1).double())


def test_round_t_read_rejects_checkpoint_from_another_round(tmp_path):
    run, _ = _make_run(tmp_path, rounds=3, checkpoint_round=2)
    with pytest.raises(probe.Incomplete, match="round 2"):
        probe._round_t_b(run)


def test_round_t_read_is_defined_for_ffa_lora_only(tmp_path):
    run, _ = _make_run(tmp_path, adapter_method="lora")
    with pytest.raises(probe.Incomplete, match="ffa_lora only"):
        probe._round_t_b(run)


def test_round_t_read_rejects_non_1x1_b_arrays(tmp_path):
    run, _ = _make_run(tmp_path, b_shape=(6, 2, 3, 3))
    with pytest.raises(probe.Incomplete, match="unexpected B array shape"):
        probe._round_t_b(run)


def test_final_b_follows_b_source(tmp_path, monkeypatch):
    run, data = _make_run(tmp_path)
    monkeypatch.setattr(probe, "B_SOURCE", "round_t")
    assert torch.equal(probe.final_b(run)[LAYERS[0]], data["round_t"][0].reshape(6, -1).double())
    monkeypatch.setattr(probe, "B_SOURCE", "final_model")
    assert torch.equal(probe.final_b(run)[LAYERS[0]],
                       data["selected"][f"{LAYERS[0]}.lora_B"].reshape(6, -1).double())


def test_default_b_source_is_round_t():
    assert probe.B_SOURCE == "round_t"


def test_accumulated_noise_sums_the_per_round_server_variance(tmp_path):
    from lightdp_fl.privacy import aggregate_noise_variance, calibrate

    run = tmp_path / "noisy"
    run.mkdir()
    cfg = {"epsilon": 4.0, "delta": 1e-5, "num_server_rounds": 3, "client_update_clip": 1.0,
           "num_clients": 10, "max_colluders": 1, "max_stragglers": 1, "method": "smpc_dp"}
    (run / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    active = (10, 9, 10)
    with (run / "train_rounds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["round", "active_clients"])
        writer.writeheader()
        writer.writerows({"round": t + 1, "active_clients": m} for t, m in enumerate(active))
    calibration = calibrate(4.0, 1e-5, 3, 2.0, 10, 1, 1)
    expected = sum(aggregate_noise_variance("smpc_dp", calibration, m, 10, 1, 1) for m in active)
    assert probe.accumulated_noise(run) == pytest.approx(expected, rel=1e-12)
