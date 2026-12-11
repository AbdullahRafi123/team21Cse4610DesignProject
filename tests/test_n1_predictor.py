"""Focused tests for scripts/n1_predictor.py on synthetic inputs.

The rule-level tests hit each fixed boundary of the N1 protocol (r_hat, R
check, shrink, extension, split-arm verdicts). The end-to-end test builds a
small synthetic predictor sweep whose R, Q, beta and slopes are known in
closed form, and checks the report against them.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import math
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "n1_predictor.py"


def _load():
    spec = importlib.util.spec_from_file_location("n1_predictor", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("n1_predictor", module)
    spec.loader.exec_module(module)
    return module


n1 = _load()


# ------------------------------------------------------------------ rule level


def test_rule_rank_takes_largest_rank_at_or_above_threshold():
    assert n1.rule_rank({1: 3.0, 2: 1.0, 4: 0.99, 8: 0.2}) == 2
    assert n1.rule_rank({1: 0.9, 2: 0.5, 4: 0.3, 8: 1.0}) == 8   # max r, not a prefix
    assert n1.rule_rank({1: 0.99, 2: 0.5, 4: 0.3, 8: 0.1}) == 0  # head_only
    assert n1.rule_rank({1: 0.6, 2: 0.4, 4: 0.3, 8: 0.1}, threshold=0.5) == 1


@pytest.mark.parametrize("ratio, passed", [(0.8, True), (1.25, True), (0.7999, False),
                                           (1.2501, False), (1.0, True)])
def test_r_check_band_is_inclusive(ratio, passed):
    assert n1.r_check(ratio * 2.0, 2.0)["passed"] is passed


def test_shrink_sets_all_to_one_only_if_every_value_is_in_band():
    assert n1.shrink({"a": 0.9, "b": 1.1, "c": 1.0}) == {"a": 1.0, "b": 1.0, "c": 1.0}
    assert n1.shrink({"a": 0.89, "b": 1.0}) == {"a": 0.89, "b": 1.0}
    assert n1.shrink({"a": 1.0, "b": 1.11}) == {"a": 1.0, "b": 1.11}


def test_monotone_noise_requires_strict_growth_with_sigma2():
    assert n1.monotone_noise([{"sigma2_sum": 2, "V": 3}, {"sigma2_sum": 1, "V": 1}])
    assert not n1.monotone_noise([{"sigma2_sum": 2, "V": 1}, {"sigma2_sum": 1, "V": 1}])


def test_extension_rule_branches():
    grid = {1.0: 8, 2.0: 8, 4.0: 8, 8.0: 8, 16.0: 8}
    assert n1.extension_decision(grid, True)["propose"] == [0.5]
    assert n1.extension_decision({e: 0 for e in grid}, True)["propose"] == [32.0]
    interior = n1.extension_decision({e: 2 for e in grid}, True)
    assert interior["propose"] == [0.5, 32.0]
    assert n1.extension_decision({e: 8 for e in grid}, False)["decision"] == (
        "not_applied_monotonicity_violation")
    varied = n1.extension_decision({1.0: 0, 2.0: 1, 4.0: 8}, True)
    assert varied["propose"] == [] and not varied["constant"]


def test_extension_rule_caps_at_two_and_respects_eps16_cut():
    two_done = {0.25: 8, 0.5: 8, 1.0: 8, 2.0: 8, 4.0: 8, 8.0: 8, 16.0: 8}
    assert n1.extension_decision(two_done, True)["decision"] == "exhausted"
    cut = {1.0: 0, 2.0: 0, 4.0: 0, 8.0: 0}
    zero = n1.extension_decision(cut, True)
    assert zero["propose"] == [16.0] and zero["reinstates_cut_eps16"]   # user decides budget
    interior = n1.extension_decision({e: 4 for e in cut}, True)
    assert interior["propose"] == [0.5, 16.0] and interior["reinstates_cut_eps16"]
    full = n1.extension_decision({e: 0 for e in (1.0, 2.0, 4.0, 8.0, 16.0)}, True)
    assert not full["reinstates_cut_eps16"]


def test_overall_status():
    none = {"propose": []}
    assert n1.overall_status([4, 4, 4], {300: none}) == "untestable_in_range"
    assert n1.overall_status([4, 8], {300: none}) == "testable"
    assert n1.overall_status([4, 8], {300: {"propose": [0.5]}}) == "extension_proposed"


def test_beta_per_round_recovers_known_power_law():
    beta = np.array([1.0, 0.5, 0.0])
    a2 = {r: 3.0 * r ** beta for r in n1.RANKS}
    assert np.allclose(n1.beta_per_round(a2), beta)


def _telemetry(beta: float, f: float, s: float, fb: float, rounds: int = 4):
    return {seed: {r: {"a": np.full(rounds, 2.0 * r ** (beta / 2)), "u": np.full(rounds, 10.0),
                       "f": np.full(rounds, f), "s": np.full(rounds, s),
                       "fB": np.full(rounds, fb)} for r in n1.RANKS} for seed in (1, 2)}


def test_clip_route_joint_and_split_forms():
    joint = n1.clip_route(_telemetry(1.0, f=1.0, s=0.5, fb=0.0), split=False, bound=1.0)
    assert joint["m_beta"] == pytest.approx(0.5)
    assert joint["beta_bar"] == pytest.approx(1.0)
    assert joint["m"] == pytest.approx(0.5)
    assert joint["beta"] == pytest.approx(1.0)
    assert joint["absolute_slope"] == pytest.approx(-0.5)
    split = n1.clip_route(_telemetry(0.8, f=0.0, s=0.5, fb=0.75), split=True, bound=0.1)
    assert split["m_beta"] == pytest.approx(0.75 * 0.8)   # no share term
    assert split["m"] == pytest.approx(0.75)


def test_energy_weights_use_post_clip_estimates():
    assert n1.joint_weights(np.array([2.0]), np.array([4.0]), 1.0)[0] == pytest.approx(4.0 / 16)
    assert n1.joint_weights(np.array([2.0]), np.array([0.5]), 1.0)[0] == pytest.approx(4.0)
    assert n1.split_weights(np.array([2.0]), 0.1)[0] == pytest.approx(0.01)
    assert n1.split_weights(np.array([0.05]), 0.1)[0] == pytest.approx(0.0025)


@pytest.mark.parametrize("obs, pred, clip_diff, expected", [
    ((-0.5, -0.5), -0.5, 0.0299, "manipulation_too_weak"),
    ((-0.5, -0.5), -0.5, -0.0299, "manipulation_too_weak"),
    ((-0.2, -0.71), -0.5, 0.5, "unresolved"),          # spread 0.51 > 0.5
    ((-0.2, -0.7), -0.5, 0.5, "consistent"),           # spread 0.5, not more than |pred|
    ((-0.25, -0.25), -0.5, 0.5, "consistent"),         # mean = 0.5 x pred (inclusive)
    ((-1.0, -1.0), -0.5, 0.5, "consistent"),           # mean = 2 x pred (inclusive)
    ((-0.24, -0.24), -0.5, 0.5, "inconsistent"),       # below 0.5 x pred
    ((-1.01, -1.01), -0.5, 0.5, "inconsistent"),       # above 2 x pred
    ((0.1, -0.3), -0.5, 0.5, "inconsistent"),          # one seed has the wrong sign
    ((0.5, 0.5), 0.5, -0.5, "consistent"),             # positive prediction
])
def test_contrast_verdict_boundaries(obs, pred, clip_diff, expected):
    assert n1.contrast_verdict(obs, pred, clip_diff) == expected


def test_route_sensitive_when_primary_and_clip_term_disagree():
    out = n1.contrast_verdicts((-0.5, -0.5), pred_primary=-0.5, pred_clip_only=-0.1,
                               clip_diff=0.1)
    assert out == {"primary": "consistent", "clip_term_only": "inconsistent",
                   "label": "route_sensitive"}
    same = n1.contrast_verdicts((-0.5, -0.5), -0.5, -0.5, 0.5)
    assert same["label"] == "consistent"


def test_pooled_residual_sd_and_upper_bound():
    from scipy.stats import chi2

    out = n1.pooled_residual_sd([[1.0, 3.0], [2.0, 2.0], [5.0, 7.0]])
    assert out["df"] == 3
    assert out["sd"] == pytest.approx(math.sqrt(4.0 / 3))
    assert out["sd_upper95"] == pytest.approx(math.sqrt(4.0 / 3) * math.sqrt(3 / chi2.ppf(0.05, 3)))


def test_r_per_column_matches_probe_definition():
    clip = np.ones((4, 2))
    noisy = clip * math.sqrt(1.0 + 4 * 0.5 / 4.0)   # adds 4 * 0.5 energy per column
    assert np.allclose(n1.r_per_column(noisy, clip, 0.5), 1.0)


# ------------------------------------------------------------------ end to end

N, ROUNDS, C_OUT, CLIP = 300, 3, 8, 1.0
SEEDS = (5001, 5002)
LAYERS = [f"layer4.{i}.conv{j}" for i, j in ((0, 1), (0, 2), (1, 1), (1, 2), (0, 3))]
BETA_F, BETA_S = 1.0, 1.0
SLOPE_F, SLOPE_S = -0.2, -0.7


def _sigma2_sum(eps: float) -> float:
    from lightdp_fl.privacy import aggregate_noise_variance, calibrate

    cal = calibrate(eps, 1e-5, ROUNDS, 2 * CLIP, N, 1, 1)
    return ROUNDS * aggregate_noise_variance("smpc_dp", cal, N, N, 1, 1)


def _write_run(root: Path, *, seed: int, rank: int, eps: float, split: bool,
               energy: float, excess_per_coord: float, beta: float, test_acc: float) -> dict:
    tag = f"s{seed}_r{rank}_e{eps:g}_{'split' if split else 'joint'}"
    run = root / tag
    (run / "checkpoints").mkdir(parents=True)
    cfg = {"adapter_method": "ffa_lora", "method": "smpc_dp", "num_clients": N,
           "num_server_rounds": ROUNDS, "lora_rank": rank, "lora_alpha": 2.0 * rank,
           "clip_groups": "head_adapter" if split else "joint",
           "head_clip_fraction": 0.99 if split else 0.5, "client_update_clip": CLIP,
           "epsilon": eps, "delta": 1e-5, "max_colluders": 1, "max_stragglers": 1,
           "seed": seed, "adapter_seed": seed + 100, "local_learning_rate": 0.05,
           "local_epochs": 3}
    (run / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    from lightdp_fl.privacy import aggregate_noise_variance, calibrate

    cal = calibrate(eps, 1e-5, ROUNDS, 2 * CLIP, N, 1, 1)
    sigma2 = aggregate_noise_variance("smpc_dp", cal, N, N, 1, 1)
    column_energy = energy + C_OUT * excess_per_coord
    b = [torch.full((C_OUT, rank, 1, 1), math.sqrt(column_energy / C_OUT), dtype=torch.float64)
         for _ in LAYERS]
    state = {f"{name}.lora_B": t.clone() for name, t in zip(LAYERS, b)}
    torch.save(state, run / "checkpoints" / "final_model.pt")
    torch.save({"round": ROUNDS, "parameters": [torch.zeros(10, 4)] + b},
               run / "checkpoints" / "fedavg_server_checkpoint.pt")
    a = 2.0 * rank ** (beta / 2)
    fields = ["round", "active_clients", "aggregate_noise_variance", "mean_preclip_adapter_norm",
              "mean_preclip_update_norm", "clients_clipped", "mean_preclip_adapter_sq_share",
              "clients_adapter_clipped"]
    with (run / "train_rounds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for t in range(1, ROUNDS + 1):
            writer.writerow({"round": t, "active_clients": N, "aggregate_noise_variance": sigma2,
                             "mean_preclip_adapter_norm": a, "mean_preclip_update_norm": 10.0,
                             "clients_clipped": 0 if split else N,
                             "mean_preclip_adapter_sq_share": 0.5,
                             "clients_adapter_clipped": N if split else 0})
    return {"stage": "p", "slug": tag, "seed": seed, "status": "completed", "run_dir": str(run),
            "overrides": json.dumps({}), "code_sha256": "abc", "test_accuracy": test_acc}


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    root = tmp_path_factory.mktemp("sweep")
    v4 = _sigma2_sum(4.0)
    base = lambda r, slope: n1.D_OUT * v4 * 1.5 * r ** slope
    rows = []
    for seed in SEEDS:
        acc = 50.0 + (seed - SEEDS[0])
        for split, slope, beta in ((False, SLOPE_F, BETA_F), (True, SLOPE_S, BETA_S)):
            for r in n1.RANKS:
                e = base(r, slope)
                rows.append(_write_run(root, seed=seed, rank=r, eps=1e9, split=split, energy=e,
                                       excess_per_coord=0.0, beta=beta, test_acc=acc))
                noisy = [(4.0,)] if split else ([(4.0,), (8.0,)] if r == 8 else
                                                [(4.0,)] if r == 1 else [])
                for (eps,) in noisy:
                    rows.append(_write_run(root, seed=seed, rank=r, eps=eps, split=split,
                                           energy=e, excess_per_coord=_sigma2_sum(eps),
                                           beta=beta, test_acc=acc - 1))
    (root / "manifest.json").write_text(json.dumps({"finished": True}), encoding="utf-8")
    with (root / "cells.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root, v4


def test_end_to_end_report_matches_closed_form(sweep):
    root, v4 = sweep
    report = n1.analyse([root])
    assert report["r_check_passed"] and report["shrink_applied"]
    regime = report["regimes"][N]
    cell4 = regime["cells"][4.0]
    for r in n1.RANKS:
        assert cell4["Q"][r] == pytest.approx(1.5 * r ** SLOPE_F, rel=1e-9)
    assert cell4["r_hat"] == 4                 # Q(8) = 1.5 * 8^-0.2 = 0.99 < 1
    assert regime["cells"][8.0]["r_hat"] == 8  # less noise at eps 8
    assert report["status"] == "testable"
    assert regime["monotone_V"]
    joint = regime["s3"]["joint"]
    assert joint["observed_slope_mean"] == pytest.approx(SLOPE_F)
    assert joint["m_beta"] == pytest.approx(0.5 * BETA_F)
    contrast = regime["s3"]["contrast"]
    assert contrast["delta_slope_obs_mean"] == pytest.approx(SLOPE_S - SLOPE_F)
    assert contrast["clip_part"] == pytest.approx(BETA_S - 0.5 * BETA_F)
    assert contrast["delta_slope_pred"] == pytest.approx(-0.5)
    assert contrast["verdict"]["label"] == "consistent"
    q2 = contrast["secondary_Q"]
    assert not q2["R_affected"]
    assert all(v == pytest.approx(SLOPE_S - SLOPE_F) for v in q2["delta_log_Q_slope_by_seed"].values())
    assert report["power_sd"]["clip_only"]["df"] == 4
    assert report["power_sd"]["clip_only"]["sd"] == pytest.approx(math.sqrt(0.5))


def test_end_to_end_reads_round_t_b_whatever_the_probe_b_source(sweep, monkeypatch):
    root, _ = sweep
    monkeypatch.setattr(n1.probe, "B_SOURCE", "final_model")   # must not matter
    called = []
    original = n1.probe._round_t_b
    monkeypatch.setattr(n1.probe, "_round_t_b", lambda path: called.append(path) or original(path))
    n1.analyse([root])
    assert called


def test_failed_r_check_without_per_rank_arms_stops(sweep, monkeypatch):
    root, _ = sweep
    monkeypatch.setattr(n1, "r_check", lambda r1, r8: {"passed": False})
    with pytest.raises(n1.RCheckFailed):
        n1.analyse([root])


# ------------------------------------------------------------------ diverged runs (QA, 2026-12-11)


def _copy_sweep(src: Path, dst: Path) -> Path:
    import shutil

    shutil.copytree(src, dst)
    rows = list(csv.DictReader((dst / "cells.csv").open(encoding="utf-8")))
    for row in rows:
        row["run_dir"] = row["run_dir"].replace(str(src), str(dst))
    with (dst / "cells.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dst


def _run_dir(root: Path, tag: str) -> Path:
    return root / tag


def test_non_finite_round_t_b_raises_incomplete_naming_the_run(sweep, tmp_path):
    root = _copy_sweep(sweep[0], tmp_path / "nan_b")
    run = _run_dir(root, "s5001_r4_e1e+09_joint")
    ckpt = torch.load(run / "checkpoints" / "fedavg_server_checkpoint.pt", weights_only=False)
    ckpt["parameters"][-1][0, 0, 0, 0] = float("nan")
    torch.save(ckpt, run / "checkpoints" / "fedavg_server_checkpoint.pt")
    with pytest.raises(n1.Incomplete, match="non-finite round-T B.*s5001_r4"):
        n1.analyse([root])


def test_non_finite_telemetry_raises_incomplete(sweep, tmp_path):
    root = _copy_sweep(sweep[0], tmp_path / "nan_tel")
    path = _run_dir(root, "s5002_r2_e1e+09_joint") / "train_rounds.csv"
    text = path.read_text(encoding="utf-8").splitlines()
    cells = text[2].split(",")
    cells[3] = "nan"           # mean_preclip_adapter_norm, round 2
    text[2] = ",".join(cells)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    with pytest.raises(n1.Incomplete, match="non-finite telemetry a"):
        n1.analyse([root])


def test_missing_telemetry_column_raises_incomplete(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "train_rounds.csv").write_text("round,active_clients\n1,10\n", encoding="utf-8")
    with pytest.raises(n1.Incomplete, match="unreadable telemetry"):
        n1.round_telemetry(run)


def test_beta_per_round_rejects_nan():
    with pytest.raises(n1.Incomplete):
        n1.beta_per_round({r: np.array([1.0, float("nan")]) for r in n1.RANKS})


def test_predictor_rejects_tuning_seeds(sweep, tmp_path):
    root = _copy_sweep(sweep[0], tmp_path / "tuning_seed")
    path = _run_dir(root, "s5001_r1_e1e+09_joint") / "run_config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["adapter_seed"] = 4101
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(n1.Incomplete, match="tuning seed"):
        n1.analyse([root])


def test_report_records_gate_f_settings(sweep):
    regime = n1.analyse([sweep[0]])["regimes"][N]
    assert (regime["clip"], regime["lr"], regime["local_epochs"]) == (CLIP, 0.05, 3)
    assert regime["adapter_seeds"] == [s + 100 for s in SEEDS]
