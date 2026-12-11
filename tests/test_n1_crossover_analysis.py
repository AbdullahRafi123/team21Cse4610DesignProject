"""Focused tests for scripts/n1_crossover_analysis.py on synthetic tables.

Covers the regret algebra, the joint seed bootstrap, the fixed verdict
boundaries, pair dropping after failures, and the predictor-status gates.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "n1_crossover_analysis.py"


def _load():
    spec = importlib.util.spec_from_file_location("n1_crossover_analysis", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("n1_crossover_analysis", module)
    spec.loader.exec_module(module)
    return module


an = _load()

# Two cells, ranks (0, 1, 2, 4, 8). Cell 0 is best at r = 1, cell 1 at r = 8.
TABLE = np.array([[50.0, 60.0, 58.0, 55.0, 52.0],
                  [40.0, 41.0, 44.0, 47.0, 49.0]])


def test_regret_and_best_constant():
    const = an.best_constant(TABLE)
    # Column means 45, 50.5, 51, 51, 50.5: r = 2 and r = 4 tie; the lowest rank wins.
    assert an.RANKS[int(const)] == 2
    # regret() takes rank indices: [1, 4] are r = 1 and r = 8, [3, 3] is r = 4.
    assert np.allclose(an.regret(TABLE, np.array([1, 4])), [0.0, 0.0])
    assert np.allclose(an.regret(TABLE, np.array([3, 3])), [5.0, 2.0])


def test_best_constant_ties_take_the_lowest_rank():
    tied = np.array([[1.0, 2.0, 2.0, 0.0, 0.0]])
    assert an.RANKS[int(an.best_constant(tied))] == 1


def test_delta_equals_difference_of_mean_regrets():
    rule = np.array([1, 4])
    const = np.full(2, an.best_constant(TABLE))
    expected = an.regret(TABLE, const).mean() - an.regret(TABLE, rule).mean()
    assert an.delta(TABLE, rule) == pytest.approx(expected)
    assert an.delta(TABLE, rule) == pytest.approx(3.5)


def test_delta_vectorises_over_bootstrap_tables():
    stack = np.stack([TABLE, TABLE + np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 10.0]])])
    out = an.delta(stack, np.array([1, 4]))
    assert out.shape == (2,)
    assert out[0] == pytest.approx(3.5)
    assert out[1] == pytest.approx(an.delta(stack[1], np.array([1, 4])))


def test_bootstrap_without_seed_variance_is_degenerate_at_the_point_value():
    acc = np.repeat(TABLE[None], 5, axis=0)
    draws = an.bootstrap(acc, {"rule": np.array([1, 4])}, replicates=200)
    assert np.allclose(draws["rule"], 3.5)


def test_bootstrap_resamples_pairs_jointly_across_cells_and_ranks():
    # Pair-level shifts common to every cell and rank cancel in Delta only if the
    # same pair indices are applied to every cell and rank.
    shifts = np.array([0.0, 10.0, -7.0, 3.0, 25.0])
    acc = TABLE[None] + shifts[:, None, None]
    draws = an.bootstrap(acc, {"rule": np.array([1, 4])}, replicates=500)
    assert np.allclose(draws["rule"], 3.5)


def test_bootstrap_is_reproducible():
    rng = np.random.default_rng(0)
    acc = TABLE[None] + rng.normal(size=(6, 2, 5))
    a = an.bootstrap(acc, {"r": np.array([1, 4])}, replicates=300)["r"]
    b = an.bootstrap(acc, {"r": np.array([1, 4])}, replicates=300)["r"]
    assert np.array_equal(a, b)


@pytest.mark.parametrize("lo, hi, expected", [
    (0.01, 2.0, "supported"), (0.0, 2.0, "inconclusive"), (-2.0, -0.01, "contradicted"),
    (-2.0, 0.0, "inconclusive"), (-1.0, 1.0, "inconclusive")])
def test_verdict_boundaries_are_strict(lo, hi, expected):
    assert an.verdict(lo, hi) == expected


def test_sign_test_counts_cells_below():
    out = an.sign_test([1, 2, 8, 4], [2, 4, 8, 2])
    assert out["cells_differ"] == 3 and out["below"] == 2
    assert out["p_two_sided"] == pytest.approx(1.0)
    assert an.sign_test([1], [1])["p_two_sided"] is None


def test_spearman_permutation_handles_constant_input():
    assert an.spearman_permutation([1, 2, 3], [4, 4, 4])["rho"] is None
    out = an.spearman_permutation([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], permutations=500)
    assert out["rho"] == pytest.approx(1.0)
    assert 0 < out["p"] < 0.05


def _runs(seeds, cells, *, skip=()):
    runs = []
    for seed in seeds:
        for n, e in cells:
            for r in an.RANKS:
                if (seed, n, e, r) in skip:
                    continue
                runs.append({"regime": n, "epsilon": e, "rank": r, "seed": seed,
                             "adapter_seed": seed + 1, "test": float(r), "validation": 0.0})
    return runs


def test_pair_missing_anywhere_is_dropped_everywhere():
    cells = [(300, 4.0), (1000, 4.0)]
    runs = _runs([1, 2, 3], cells, skip={(2, 1000, 4.0, 8)})
    acc, pairs, dropped = an.build_table(runs, failed_seeds={3}, cells=cells, field="test")
    assert pairs == [1] and dropped == [2, 3]
    assert acc.shape == (1, 2, 5)


def test_build_table_rejects_inconsistent_adapter_seed():
    cells = [(300, 4.0)]
    runs = _runs([1], cells)
    runs[0]["adapter_seed"] = 99
    with pytest.raises(an.Incomplete, match="adapter seed"):
        an.build_table(runs, set(), cells, "test")


def _predictor(status="testable"):
    q = {str(r): 1.0 for r in (1, 2, 4, 8)}
    cell = lambda rhat: {"r_hat": rhat, "Q": q, "seed_disagreement": False,
                         "r_hat_sensitivity": {"0.5": rhat, "2.0": 0}}
    regime = lambda rhat: {"clip": 1.0, "lr": 0.05, "local_epochs": 3, "seeds": [5001, 5002],
                           "adapter_seeds": [5101, 5102], "cells": {"4.0": cell(rhat)}}
    return {"status": status, "regimes": {"300": regime(1), "1000": regime(8)}}


def test_untestable_predictor_short_circuits():
    assert an.analyse(_predictor("untestable_in_range"), [])["verdict"] == "untestable_in_range"


def test_extension_pending_predictor_is_refused():
    with pytest.raises(an.Incomplete, match="extension_proposed"):
        an.analyse(_predictor("extension_proposed"), [])


def _write_sweep(root: Path, seeds, cells, *, failed=(), lora_failed=(), cfg_patch=None):
    rows = []
    for seed in seeds:
        for n, e in cells:
            for r in an.RANKS:
                run = root / f"s{seed}_n{n}_e{e:g}_r{r}"
                run.mkdir(parents=True)
                cfg = {"adapter_method": "head_only" if r == 0 else "ffa_lora", "lora_rank": r or 8,
                       "lora_alpha": 2.0 * (r or 8), "method": "smpc_dp", "clip_groups": "joint",
                       "client_update_clip": 1.0, "local_learning_rate": 0.05, "local_epochs": 3,
                       "num_clients": n, "epsilon": e, "seed": seed, "adapter_seed": seed + 1}
                if cfg_patch and (seed, n, r) == cfg_patch[0]:
                    cfg.update(cfg_patch[1])
                (run / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
                best = 1 if n == 300 else 8
                acc = 60.0 - abs(an.RANKS.index(r) - an.RANKS.index(best)) + 0.1 * seed
                (run / "final_metrics.json").write_text(json.dumps(
                    {"test_accuracy": acc, "selected_validation_accuracy": acc}), encoding="utf-8")
                status = "failed" if (seed, n, r) in failed else "completed"
                rows.append({"seed": seed, "status": status, "run_dir": str(run),
                             "overrides": json.dumps({"adapter-method": cfg["adapter_method"]}),
                             "code_sha256": "abc"})
    for seed in lora_failed:   # a failed descriptive standard-LoRA cell
        rows.append({"seed": seed, "status": "failed", "run_dir": "",
                     "overrides": json.dumps({"adapter-method": "lora"}), "code_sha256": "abc"})
    (root / "manifest.json").write_text(json.dumps({"finished": True}), encoding="utf-8")
    with (root / "cells.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_end_to_end_supported_when_rule_picks_each_cells_best(tmp_path):
    cells = [(300, 4.0), (1000, 4.0)]
    _write_sweep(tmp_path, range(1, 6), cells)
    report = an.analyse(_predictor(), [tmp_path])
    assert report["primary"]["observed_best_rank"] == [1, 8]
    # Column means: r=1 -> (60 + 57) / 2, r=8 -> (57 + 60) / 2; tie -> lowest rank, r = 1.
    assert report["primary"]["best_constant_rank"] == 1
    assert report["primary"]["delta_r_hat"]["point"] == pytest.approx(1.5)
    assert report["verdict"] == "supported"
    assert report["secondary"]["S2_bias_direction"]["cells_differ"] == 0


def test_end_to_end_incomplete_below_four_pairs(tmp_path):
    cells = [(300, 4.0), (1000, 4.0)]
    _write_sweep(tmp_path, range(1, 6), cells, failed={(2, 300, 4), (4, 1000, 0)})
    report = an.analyse(_predictor(), [tmp_path])
    assert report["verdict"] == "incomplete"
    assert report["dropped_pairs"] == [2, 4]


def test_failed_lora_cell_does_not_drop_the_pair(tmp_path):
    cells = [(300, 4.0), (1000, 4.0)]
    _write_sweep(tmp_path, range(1, 6), cells, lora_failed=(3,))
    report = an.analyse(_predictor(), [tmp_path])
    assert report["dropped_pairs"] == [] and report["verdict"] == "supported"


@pytest.mark.parametrize("patch, message", [
    ({"local_learning_rate": 0.1}, "local_learning_rate"),
    ({"local_epochs": 1}, "local_epochs"),
    ({"client_update_clip": 2.0}, "client_update_clip"),
    ({"clip_groups": "head_adapter"}, "clip_groups"),
    ({"method": "lightdp"}, "method"),
    ({"lora_alpha": 16.0}, "lora_alpha"),
])
def test_evaluation_run_must_match_predictor_regime(tmp_path, patch, message):
    cells = [(300, 4.0), (1000, 4.0)]
    _write_sweep(tmp_path, range(1, 6), cells, cfg_patch=((2, 300, 2), patch))
    with pytest.raises(an.Incomplete, match=message):
        an.analyse(_predictor(), [tmp_path])


@pytest.mark.parametrize("seeds", [range(3101, 3106), range(5001, 5006), range(4100, 4105)])
def test_evaluation_seeds_must_avoid_predictor_and_tuning_seeds(tmp_path, seeds):
    # range(4100, ...) gives adapter seeds 4101.. (seed + 1), clashing with the tuning adapter seeds.
    _write_sweep(tmp_path, seeds, [(300, 4.0), (1000, 4.0)])
    with pytest.raises(an.Incomplete, match="overlap"):
        an.analyse(_predictor(), [tmp_path])
