"""Focused tests for scripts/n1_gate_f_select.py (the fixed gate (f) rule)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "n1_gate_f_select.py"


def _load():
    spec = importlib.util.spec_from_file_location("n1_gate_f_select", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("n1_gate_f_select", module)
    spec.loader.exec_module(module)
    return module


gf = _load()


def _run(clip, epochs, lr, seed, val, *, regime=1000, status="completed", diverged=False):
    return {"regime": regime, "clip": clip, "epochs": epochs, "lr": lr, "seed": seed,
            "status": status, "diverged": diverged if status == "completed" else None,
            "validation": val if status == "completed" else None, "run_dir": ""}


def _pair(clip, epochs, lr, a, b, **kw):
    return [_run(clip, epochs, lr, 3101, a, **kw), _run(clip, epochs, lr, 3102, b, **kw)]


def test_highest_mean_validation_wins():
    runs = _pair(1.0, 3, 0.05, 50, 52) + _pair(2.0, 1, 0.1, 52, 49)     # 51 vs 50.5
    assert gf.select(runs)[1000]["selected"]["clip"] == 1.0
    runs = _pair(1.0, 3, 0.05, 50, 52) + _pair(2.0, 1, 0.1, 53, 51)     # 51 vs 52
    assert gf.select(runs)[1000]["selected"]["clip"] == 2.0


def test_diverged_configuration_is_excluded_even_if_best():
    runs = _pair(1.0, 3, 0.05, 50, 50) + [_run(2.0, 3, 0.1, 3101, 70, diverged=True),
                                          _run(2.0, 3, 0.1, 3102, 70)]
    result = gf.select(runs)[1000]
    assert result["selected"]["clip"] == 1.0
    excluded = [row for row in result["table"] if row["excluded"]]
    assert excluded[0]["reasons"] == ["diverged run"]


def test_incomplete_configuration_is_excluded():
    runs = _pair(1.0, 3, 0.05, 50, 50) + [_run(2.0, 3, 0.1, 3101, 70),
                                          _run(2.0, 3, 0.1, 3102, None, status="failed")]
    assert gf.select(runs)[1000]["selected"]["clip"] == 1.0


def test_regime_blocked_when_every_configuration_is_excluded():
    runs = _pair(1.0, 3, 0.05, 50, 50, diverged=True)
    assert gf.select(runs)[1000]["status"] == "blocked"


def test_exact_ties_go_to_smaller_clip_then_fewer_epochs_then_lower_lr():
    runs = (_pair(2.0, 1, 0.05, 50, 50) + _pair(1.0, 3, 0.1, 50, 50)
            + _pair(1.0, 3, 0.05, 50, 50) + _pair(1.0, 1, 0.1, 50, 50))
    chosen = gf.select(runs)[1000]["selected"]
    assert (chosen["clip"], chosen["local_epochs"], chosen["lr"]) == (1.0, 1, 0.1)
    runs = _pair(1.0, 3, 0.1, 50, 50) + _pair(1.0, 3, 0.05, 50, 50)
    assert gf.select(runs)[1000]["selected"]["lr"] == 0.05


def test_regimes_are_selected_separately():
    runs = (_pair(1.0, 3, 0.05, 60, 60, regime=300) + _pair(2.0, 3, 0.05, 50, 50, regime=300)
            + _pair(1.0, 3, 0.05, 40, 40) + _pair(2.0, 3, 0.05, 45, 45))
    result = gf.select(runs)
    assert result[300]["selected"]["clip"] == 1.0 and result[1000]["selected"]["clip"] == 2.0


def test_diverged_reads_history(tmp_path):
    (tmp_path / "history.csv").write_text("round,val_loss,val_accuracy\n0,2.3,10\n1,nan,10\n",
                                          encoding="utf-8")
    assert gf.diverged(tmp_path)
    (tmp_path / "history.csv").write_text("round,val_loss,val_accuracy\n0,2.3,10\n1,1.9,30\n",
                                          encoding="utf-8")
    assert not gf.diverged(tmp_path)
