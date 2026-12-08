"""Pre-registered sweep engine: expansion, verification, reuse, gating, decisions.

A fake runner writes the provenance files a real Flower run would write, with
a synthetic validation accuracy, so no training or download happens.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from lightdp_fl.config import RunConfig
from lightdp_fl.sweep import SweepEngine, load_spec

ROOT = Path(__file__).resolve().parents[1]
MACHINE = "test-machine"

SPEC = """
[sweep]
id = "unit"
rounds = 3
retries = 1
[sweep.base]
num-clients = 4
image-size = 64
max-colluders = 0
max-stragglers = 0
epsilon = 0.0

[[stage]]
name = "regime"
seeds = [1]
variants = [{ adapter-method = "head_only" }, { adapter-method = "ffa_lora" }]
[stage.grid]
max-records-per-client = [16, 64]
local-learning-rate = [0.01, 0.05]
[stage.select]
metric = "selected_validation_accuracy"
treatment = { adapter-method = "ffa_lora" }
control = { adapter-method = "head_only" }
min-gap = 1.0
tie-tolerance = 0.5
cost = ["max-records-per-client"]

[[stage]]
name = "confirm"
kind = "confirm"
from = "regime"
seeds = [2, 3]
[stage.select]
metric = "selected_validation_accuracy"
treatment = { adapter-method = "ffa_lora" }
control = { adapter-method = "head_only" }
min-gap = 0.5

[[stage]]
name = "noise"
from = "regime"
requires = ["confirm"]
seeds = [1]
variants = [{ adapter-method = "ffa_lora" }]
[stage.grid]
noise = [{ method = "no_dp", epsilon = 0.0 }, { method = "smpc_dp", epsilon = 1000.0 }]
"""


def _accuracy(values: dict, confirm_gap: float) -> float:
    """Synthetic validation accuracy: adapters help only at 64 records, lr 0.05."""
    base = 60.0 + (values["max-records-per-client"] == 64) * 2.0
    helps = values["max-records-per-client"] == 64 and values["local-learning-rate"] == 0.05
    if values["adapter-method"] == "ffa_lora":
        gap = confirm_gap if values["seed"] in (2, 3) else (3.0 if helps else 0.2)
        # A tie candidate: 16 records / lr 0.05 is within tolerance but cheaper.
        if (values["seed"] not in (2, 3) and values["max-records-per-client"] == 16
                and values["local-learning-rate"] == 0.05):
            gap = 2.8
        base += gap
    return base


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"),
                                            encoding="utf-8")
    return project


def _current_code() -> str:
    from lightdp_fl.run_tracking import code_fingerprint
    return code_fingerprint()


class FakeRunner:
    def __init__(self, project: Path, confirm_gap: float = 2.0, fail_tags: set[str] = frozenset(),
                 code_sha256: str | None = None):
        self.project = project
        self.code_sha256 = code_sha256 or _current_code()
        self.confirm_gap = confirm_gap
        self.fail_tags = set(fail_tags)
        self.calls: list[dict] = []

    def __call__(self, values: dict) -> int:
        self.calls.append(values)
        if values["tag"] in self.fail_tags:
            return 1
        import tomllib
        defaults = tomllib.loads((self.project / "pyproject.toml").read_text(encoding="utf-8"))
        defaults = defaults["tool"]["flwr"]["app"]["config"]
        cfg = RunConfig.from_mapping({**defaults, **values})
        run_dir = self.project / "results" / "experiments" / MACHINE / values["tag"]
        run_dir.mkdir(parents=True)
        rounds = values["num-server-rounds"]
        (run_dir / "run_config.json").write_text(
            json.dumps({**cfg.snapshot(), "machine_id": MACHINE, "git_revision": "abc",
                        "code_sha256": self.code_sha256}),
            encoding="utf-8")
        accuracy = _accuracy({**defaults, **values}, self.confirm_gap)
        with (run_dir / "history.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["round", "val_accuracy"])
            writer.writerows([[r, accuracy * r / rounds] for r in range(rounds + 1)])
        with (run_dir / "train_rounds.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["round", "failures", "active_clients", "cumulative_uplink_bytes"])
            writer.writerows([[r, 0, 4, 1000 * r] for r in range(1, rounds + 1)])
        (run_dir / "training.log").write_text("ok", encoding="utf-8")
        (run_dir / "final_metrics.json").write_text(json.dumps({
            "round": rounds, "test_evaluations": 1, "test_accuracy": 1.0,
            "selected_validation_accuracy": accuracy, "selected_validation_round": rounds,
        }), encoding="utf-8")
        return 0


def _stamp_code(project: Path, code: str) -> None:
    """Simulate a later code change by re-stamping finished runs' fingerprints."""
    for path in (project / "results" / "experiments").rglob("run_config.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**saved, "code_sha256": code}), encoding="utf-8")


def _engine(project: Path, tmp_path: Path, runner, sweep_id: str = "sw", **kwargs) -> SweepEngine:
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(SPEC, encoding="utf-8")
    return SweepEngine(load_spec(spec_path), spec_path, project, sweep_id, runner,
                       log=lambda message: None, **kwargs)


def test_full_sweep_selects_confirms_and_gates(tmp_path) -> None:
    project = _project(tmp_path)
    runner = FakeRunner(project)
    decisions = _engine(project, tmp_path, runner).run()
    # 64/0.05 has the largest gap (3.0) but 16/0.05 (2.8) is a cheaper tie.
    assert decisions["regime"]["status"] == "selected"
    assert decisions["regime"]["selected"] == {"max-records-per-client": 16,
                                               "local-learning-rate": 0.05}
    assert decisions["confirm"]["status"] == "confirmed"
    assert decisions["noise"]["status"] == "ran"
    # The no-DP noise cell equals a regime cell, so it is reused, not rerun.
    assert len(runner.calls) == 8 + 4 + 1
    out = project / "results" / "sweeps" / "sw"
    for name in ("spec.toml", "manifest.json", "decisions.json", "cells.csv", "report.md"):
        assert (out / name).is_file()
    noise_calls = [c for c in runner.calls if "_noise_" in c["tag"]]
    assert all(c["max-records-per-client"] == 16 and c["local-learning-rate"] == 0.05
               for c in noise_calls)


def test_resuming_the_same_sweep_reuses_every_completed_cell(tmp_path) -> None:
    project = _project(tmp_path)
    _engine(project, tmp_path, FakeRunner(project)).run()
    second = FakeRunner(project)
    decisions = _engine(project, tmp_path, second, sweep_id="sw").run()
    assert second.calls == []
    assert decisions["confirm"]["status"] == "confirmed"


def test_default_policy_never_reuses_runs_from_other_sweeps(tmp_path) -> None:
    project = _project(tmp_path)
    _engine(project, tmp_path, FakeRunner(project)).run()
    second = FakeRunner(project)
    _engine(project, tmp_path, second, sweep_id="sw2").run()
    assert len(second.calls) == 13
    assert all(call["tag"].startswith("sw2_") for call in second.calls)


def test_code_policy_reuses_only_runs_from_identical_code(tmp_path) -> None:
    from lightdp_fl.run_tracking import code_fingerprint

    project = _project(tmp_path)
    _engine(project, tmp_path, FakeRunner(project, code_sha256=code_fingerprint())).run()
    spec_text = SPEC.replace("rounds = 3", 'rounds = 3\nreuse = "code"', 1)
    assert 'reuse = "code"' in spec_text
    spec_path = tmp_path / "code.toml"
    spec_path.write_text(spec_text, encoding="utf-8")
    same = FakeRunner(project)
    SweepEngine(load_spec(spec_path), spec_path, project, "sw3", same, log=lambda m: None).run()
    assert same.calls == []
    (tmp_path / "stale").mkdir()
    stale = _project(tmp_path / "stale")
    _engine(stale, tmp_path, FakeRunner(stale)).run()
    _stamp_code(stale, "old")
    rerun = FakeRunner(stale, code_sha256=code_fingerprint())
    SweepEngine(load_spec(spec_path), spec_path, stale, "sw3", rerun, log=lambda m: None).run()
    assert len(rerun.calls) == 13


def test_failed_confirmation_skips_dependent_stage(tmp_path) -> None:
    project = _project(tmp_path)
    runner = FakeRunner(project, confirm_gap=0.1)
    decisions = _engine(project, tmp_path, runner).run()
    assert decisions["confirm"]["status"] == "not_confirmed"
    assert decisions["noise"]["status"] == "skipped"
    assert not any("_noise_" in c["tag"] for c in runner.calls)


def test_failures_are_retried_with_new_tag_then_excluded(tmp_path) -> None:
    project = _project(tmp_path)
    bad = "sw_regime_ffalora-mrpc16-llr0.05_s1"
    runner = FakeRunner(project, fail_tags={bad, bad + "_retry1"})
    decisions = _engine(project, tmp_path, runner).run()
    tags = [c["tag"] for c in runner.calls]
    assert bad in tags and bad + "_retry1" in tags
    # A stage with a failed cell never selects among the survivors.
    assert decisions["regime"]["status"] == "incomplete"
    assert decisions["regime"]["failed_cells"] == [bad]
    assert decisions["confirm"]["status"] == "skipped"
    assert decisions["noise"]["status"] == "skipped"


def test_dry_run_plans_without_running(tmp_path) -> None:
    project = _project(tmp_path)
    decisions = _engine(project, tmp_path, None, dry_run=True).run()
    assert decisions["regime"]["status"] == "planned"
    assert not (project / "results" / "experiments").exists()


def test_test_split_cannot_drive_decisions(tmp_path) -> None:
    spec_path = tmp_path / "bad.toml"
    spec_path.write_text(SPEC.replace('metric = "selected_validation_accuracy"',
                                      'metric = "test_accuracy"', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="validation"):
        load_spec(spec_path)


def test_progress_write_never_raises(tmp_path, monkeypatch) -> None:
    import os

    from lightdp_fl import progress

    def locked(*args, **kwargs):
        raise PermissionError("target open by the monitor")

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(progress.time, "sleep", lambda seconds: None)
    progress.write_client_progress(tmp_path, 1, 0, 1, 2)  # must not raise
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("spec_path", sorted((ROOT / "configs" / "sweeps").glob("*.toml")),
                         ids=lambda path: path.name)
def test_shipped_sweep_specs_expand_to_valid_run_configs(spec_path) -> None:
    import tomllib

    from lightdp_fl.sweep import expand_stage

    spec = load_spec(spec_path)
    defaults = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    defaults = defaults["tool"]["flwr"]["app"]["config"]
    for stage in spec.stages:
        if stage.kind == "confirm":
            continue
        for cell in expand_stage(stage, {}):
            values = {**defaults, **spec.base, **cell.overrides, "num-server-rounds": spec.rounds}
            assert set(values) <= set(defaults), set(values) - set(defaults)
            RunConfig.from_mapping(values).validate()


def test_resume_refuses_runs_from_different_code(tmp_path) -> None:
    project = _project(tmp_path)
    _engine(project, tmp_path, FakeRunner(project)).run()
    _stamp_code(project, "old-code")
    with pytest.raises(RuntimeError, match="different code"):
        _engine(project, tmp_path, FakeRunner(project), sweep_id="sw").run()
