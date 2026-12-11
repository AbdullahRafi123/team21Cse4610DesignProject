"""N1 predictor: column SNR, the rank rule and the split B-clip contrast.

Rules are fixed in ``docs/protocols/2026-12_n1_rank_noise_crossover.md``
("Predictor", "The rule", S3 and "Split B-clip arm"). This script reads only
predictor-seed runs and writes the predictor JSON that must be committed
before any evaluation run.

    python scripts/n1_predictor.py results/sweeps/<id>_n1_predictor [more sweep dirs] \
        --out results/sweeps/<id>_n1_predictor/n1_predictor.json

Every B is the round-T global B from ``checkpoints/fedavg_server_checkpoint.pt``
with its round asserted (the corrected probe reading); ``final_model.pt`` is
never read. Runs are classified from their own ``run_config.json``:

* main clip-only: ``smpc_dp``, eps >= 1e9, ``clip-groups = joint``;
* main noisy: ``smpc_dp``, finite eps, joint (r = 8 per cell; r = 1 at eps 4 is
  the R check; other ranks only after a failed R check);
* split clip-only / split noisy: ``clip-groups = head_adapter``, f = 0.99.

Exit codes: 0 report written; 2 incomplete inputs; 3 the R check failed and the
per-rank noisy arms it requires are missing (report written; tell the user
before launching them, as agreed with QA on 2026-12-10).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Sequence

import numpy as np

CLIP_EPS = 1e9
RANKS = (1, 2, 4, 8)
EPS_GRID = (1.0, 2.0, 4.0, 8.0, 16.0)
R_CHECK_EPS = 4.0
SPLIT_EPS = 4.0
SPLIT_FRACTION = 0.99
D_OUT = 512
N_LAYERS = 5
THRESHOLD = 1.0
SENSITIVITY_THRESHOLDS = (0.5, 2.0)
R_CHECK_BAND = (0.8, 1.25)
SHRINK_BAND = (0.9, 1.1)
MAX_EXTENSIONS = 2
TOO_WEAK_CUT = 0.03
R_SLOPE_FLAG = 0.1
CONSISTENT_BAND = (0.5, 2.0)
TUNING_SEEDS = (3101, 3102)          # gate (f); predictor and evaluation seeds must avoid them
TUNING_ADAPTER_SEEDS = (4101, 4102)

_PROBE_PATH = Path(__file__).resolve().parent / "c1_noise_probe_analysis.py"
_spec = importlib.util.spec_from_file_location("c1_noise_probe_analysis", _PROBE_PATH)
probe = sys.modules.setdefault("c1_noise_probe_analysis", importlib.util.module_from_spec(_spec))
if not hasattr(probe, "_round_t_b"):
    _spec.loader.exec_module(probe)
Incomplete = probe.Incomplete


class RCheckFailed(Exception):
    """The R check failed and the per-rank noisy arms are missing."""


# --------------------------------------------------------------------------- rules


def ls_slope(x: Sequence[float], y: Sequence[float]) -> float:
    """Least-squares slope of y on x."""
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x_arr.size < 2 or x_arr.size != y_arr.size:
        raise ValueError("ls_slope needs two or more paired points")
    xc = x_arr - x_arr.mean()
    return float((xc * (y_arr - y_arr.mean())).sum() / (xc ** 2).sum())


def log_slope(ranks: Sequence[int], values: Sequence[float]) -> float | None:
    """Slope of log(value) on log(rank); None if any value is not positive."""
    if any(not v > 0 for v in values):
        return None
    return ls_slope(np.log(ranks), np.log(values))


def r_per_column(b_noisy: np.ndarray, b_clip: np.ndarray, noise_per_coord: float) -> np.ndarray:
    """The probe's R: excess column energy over the accumulated noise energy."""
    c_out = b_noisy.shape[0]
    return ((b_noisy ** 2).sum(0) - (b_clip ** 2).sum(0)) / (c_out * noise_per_coord)


def shrink(values: dict[Any, float], band: tuple[float, float] = SHRINK_BAND) -> dict[Any, float]:
    """Set every value to 1 if all lie in ``band``; otherwise keep the measured values."""
    if values and all(band[0] <= v <= band[1] for v in values.values()):
        return {key: 1.0 for key in values}
    return dict(values)


def rule_rank(q_by_rank: dict[int, float], threshold: float = THRESHOLD) -> int:
    """r_hat = max{r : Q(r) >= threshold}, or 0 (head_only) if none qualifies."""
    qualifying = [r for r, q in q_by_rank.items() if q >= threshold]
    return max(qualifying) if qualifying else 0


def r_check(r1: float, r8: float, band: tuple[float, float] = R_CHECK_BAND) -> dict[str, Any]:
    ratio = r1 / r8 if r8 != 0 else math.inf
    return {"R1": r1, "R8": r8, "ratio": ratio, "band": list(band),
            "passed": band[0] <= ratio <= band[1]}


def monotone_noise(cells: Sequence[dict[str, float]]) -> bool:
    """V_cell must grow strictly with the summed sigma^2 within a regime."""
    ordered = sorted(cells, key=lambda c: c["sigma2_sum"])
    return all(b["V"] > a["V"] for a, b in zip(ordered, ordered[1:]))


def extension_decision(rhat_by_eps: dict[float, int], monotone: bool) -> dict[str, Any]:
    """The fixed extension rule for one regime (protocol, Methods)."""
    eps_values = sorted(rhat_by_eps)
    values = set(rhat_by_eps.values())
    below = sum(e < min(EPS_GRID) for e in eps_values)
    above = sum(e > max(EPS_GRID) for e in eps_values)
    done = max(below, above)
    eps16_cut = max(EPS_GRID) not in eps_values
    out: dict[str, Any] = {"constant": len(values) == 1, "extensions_done": done,
                           "eps16_cut": eps16_cut, "propose": [], "decision": "none"}
    if len(values) != 1:
        return out
    if not monotone:
        out["decision"] = "not_applied_monotonicity_violation"
        return out
    if done >= MAX_EXTENSIONS:
        out["decision"] = "exhausted"
        return out
    rhat = values.pop()
    lo, hi = eps_values[0], eps_values[-1]
    if rhat == max(RANKS):
        out.update(decision="halve_smallest", propose=[lo / 2])
    elif rhat == 0:
        out.update(decision="double_largest", propose=[hi * 2])
    else:
        out.update(decision="one_step_each_direction", propose=[lo / 2, hi * 2])
    # With eps = 16 cut, the upward step re-adds the cut cell: it is proposed,
    # and the user decides on the budget (QA, 2026-12-11).
    out["reinstates_cut_eps16"] = eps16_cut and max(EPS_GRID) in out["propose"]
    return out


def overall_status(rhat_cells: Iterable[int], extensions: dict[Any, dict[str, Any]]) -> str:
    if any(ext["propose"] for ext in extensions.values()):
        return "extension_proposed"
    if len(set(rhat_cells)) == 1:
        return "untestable_in_range"
    return "testable"


def beta_per_round(a2_by_rank: dict[int, np.ndarray]) -> np.ndarray:
    """beta_t: slope of log a_t^2 on log r across the rank runs of one seed, per round."""
    ranks = sorted(a2_by_rank)
    stacked = np.vstack([a2_by_rank[r] for r in ranks])
    if not np.isfinite(stacked).all() or (stacked <= 0).any():
        raise Incomplete("non-positive pre-clip adapter norm in telemetry")
    x = np.log(ranks)
    xc = x - x.mean()
    y = np.log(stacked)
    return (xc[:, None] * (y - y.mean(0))).sum(0) / (xc ** 2).sum()


def joint_weights(a: np.ndarray, u: np.ndarray, clip: float) -> np.ndarray:
    return a ** 2 * np.minimum(1.0, clip / np.maximum(u, 1e-12)) ** 2


def split_weights(a: np.ndarray, clip_b: float) -> np.ndarray:
    return a ** 2 * np.minimum(1.0, clip_b / np.maximum(a, 1e-12)) ** 2


def clip_route(telemetry: dict[int, dict[str, dict[str, np.ndarray]]], *, split: bool,
               bound: float) -> dict[str, Any]:
    """beta, m and their energy-weighted per-round forms at one clip level.

    ``telemetry[seed][rank]`` holds round arrays ``a``, ``u``, ``f``, ``s``,
    ``fB``. Joint clip: w = a^2 min(1, C/u)^2, clipped part f*s. Split clip:
    w = a^2 min(1, C_B/a)^2, clipped part fB (no share term).
    """
    per_seed = {}
    for seed, by_rank in sorted(telemetry.items()):
        if sorted(by_rank) != list(RANKS):
            raise Incomplete(f"seed {seed}: clip-only ranks {sorted(by_rank)}, need {RANKS}")
        beta_t = beta_per_round({r: by_rank[r]["a"] ** 2 for r in RANKS})
        beta_prod = ls_slope(np.log(RANKS), [math.log(float((by_rank[r]["a"] ** 2).sum()))
                                             for r in RANKS])
        m_beta, beta_bar, m = {}, {}, {}
        for r in RANKS:
            t = by_rank[r]
            w = split_weights(t["a"], bound) if split else joint_weights(t["a"], t["u"], bound)
            clipped = t["fB"] if split else t["f"] * t["s"]
            m_beta[r] = float((w * clipped * beta_t).sum() / w.sum())
            beta_bar[r] = float((w * beta_t).sum() / w.sum())
            m[r] = float((w * clipped).sum() / w.sum())
        per_seed[seed] = {"beta_t": beta_t.tolist(), "beta_product": beta_prod,
                          "m_beta": m_beta, "beta_bar": beta_bar, "m": m}
    mean = lambda key: statistics.mean(v for s in per_seed.values() for v in s[key].values())
    beta = statistics.mean(s["beta_product"] for s in per_seed.values())
    m_beta, beta_bar, m = mean("m_beta"), mean("beta_bar"), mean("m")
    return {"m_beta": m_beta, "beta_bar": beta_bar, "m": m, "beta": beta,
            "predicted_slope_clip_route": -m_beta, "predicted_slope_product": -beta * m,
            "absolute_slope": (beta_bar - 1.0) - m_beta,
            "absolute_slope_product": (beta - 1.0) - beta * m,
            "by_seed": per_seed}


def contrast_verdict(obs: Sequence[float], pred: float, clip_diff: float) -> str:
    """One pass of the fixed split-arm verdict rules (first match wins)."""
    if abs(clip_diff) < TOO_WEAK_CUT:
        return "manipulation_too_weak"
    if abs(obs[0] - obs[1]) > abs(pred):
        return "unresolved"
    sign = np.sign(pred)
    lo, hi = sorted((CONSISTENT_BAND[0] * pred, CONSISTENT_BAND[1] * pred))
    if sign != 0 and all(np.sign(o) == sign for o in obs) and lo <= statistics.mean(obs) <= hi:
        return "consistent"
    return "inconsistent"


def contrast_verdicts(obs: Sequence[float], pred_primary: float, pred_clip_only: float,
                      clip_diff: float) -> dict[str, Any]:
    primary = contrast_verdict(obs, pred_primary, clip_diff)
    clip_only = contrast_verdict(obs, pred_clip_only, clip_diff)
    return {"primary": primary, "clip_term_only": clip_only,
            "label": primary if primary == clip_only else "route_sensitive"}


def pooled_residual_sd(groups: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Pooled within-cell SD and its one-sided 95% upper bound."""
    from scipy.stats import chi2

    ss = sum(sum((x - statistics.mean(g)) ** 2 for x in g) for g in groups if len(g) > 1)
    df = sum(len(g) - 1 for g in groups if len(g) > 1)
    if df == 0:
        return {"cells": len(groups), "df": 0, "sd": None, "sd_upper95": None}
    sd = math.sqrt(ss / df)
    return {"cells": len(groups), "df": df, "sd": sd,
            "sd_upper95": sd * math.sqrt(df / chi2.ppf(0.05, df))}


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Run:
    path: Path
    regime: int
    seed: int
    adapter_seed: int
    rank: int
    epsilon: float
    split: bool
    clip: float
    lr: float
    local_epochs: int
    test_accuracy: float

    @property
    def clip_only(self) -> bool:
        return self.epsilon >= CLIP_EPS


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_runs(sweep_dirs: Sequence[Path]) -> tuple[list[Run], str]:
    cells = [cell for path in sweep_dirs for cell in probe._cells(path)]
    if not cells:
        raise Incomplete("no completed cells")
    fingerprints = {c["code_sha256"] for c in cells}
    if len(fingerprints) != 1:
        raise Incomplete("cells come from more than one code fingerprint")
    runs, seen = [], set()
    for cell in cells:
        path = Path(cell["run_dir"])
        cfg = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
        if cfg.get("adapter_method") != "ffa_lora" or cfg.get("method") != "smpc_dp":
            raise Incomplete(f"not an smpc_dp FFA-LoRA run: {path}")
        rank = int(cfg["lora_rank"])
        if not math.isclose(float(cfg["lora_alpha"]), 2.0 * rank):
            raise Incomplete(f"lora_alpha must be 2r (protocol): {path}")
        split = cfg.get("clip_groups") == "head_adapter"
        if split and not math.isclose(float(cfg["head_clip_fraction"]), SPLIT_FRACTION):
            raise Incomplete(f"split arm must use head-clip-fraction {SPLIT_FRACTION}: {path}")
        epsilon = float(cfg["epsilon"])
        if int(cfg["seed"]) in TUNING_SEEDS or int(cfg.get("adapter_seed", -1)) in TUNING_ADAPTER_SEEDS:
            raise Incomplete(f"predictor run uses a gate-(f) tuning seed: {path}")
        run = Run(path=path, regime=int(cfg["num_clients"]), seed=int(cfg["seed"]),
                  adapter_seed=int(cfg.get("adapter_seed", -1)), rank=rank,
                  epsilon=CLIP_EPS if epsilon >= CLIP_EPS else epsilon, split=split,
                  clip=float(cfg["client_update_clip"]),
                  lr=float(cfg["local_learning_rate"]), local_epochs=int(cfg["local_epochs"]),
                  test_accuracy=float(cell["test_accuracy"]))
        key = (run.regime, run.seed, run.rank, run.epsilon, run.split)
        if key in seen:
            raise Incomplete(f"two runs for {key}")
        seen.add(key)
        runs.append(run)
    return runs, fingerprints.pop()


def _require_finite(values: Any, what: str, path: Path) -> None:
    """Diverged runs are kept by the protocol; their non-finite values must not flow on."""
    if not np.isfinite(np.asarray(values, dtype=float)).all():
        raise Incomplete(f"non-finite {what} (diverged run?): {path}")


def round_telemetry(path: Path) -> dict[str, np.ndarray]:
    try:
        rows = sorted(_rows(path / "train_rounds.csv"), key=lambda row: int(row["round"]))
        if not rows:
            raise ValueError("no rounds")
        col = lambda name: np.array([float(row[name]) for row in rows])
        active = col("active_clients")
        out = {"a": col("mean_preclip_adapter_norm"), "u": col("mean_preclip_update_norm"),
               "f": col("clients_clipped") / active, "s": col("mean_preclip_adapter_sq_share"),
               "fB": col("clients_adapter_clipped") / active}
    except (KeyError, ValueError, ZeroDivisionError) as error:
        raise Incomplete(f"unreadable telemetry ({error}): {path}") from error
    for name, values in out.items():
        _require_finite(values, f"telemetry {name}", path)
    return out


def b_matrices(path: Path) -> dict[str, np.ndarray]:
    result = {name: tensor.numpy() for name, tensor in probe._round_t_b(path).items()}
    if len(result) != N_LAYERS:
        raise Incomplete(f"expected {N_LAYERS} adapted layers, found {len(result)}: {path}")
    for name, matrix in result.items():
        _require_finite(matrix, f"round-T B in {name}", path)
    return result


def column_energy(b: dict[str, np.ndarray]) -> np.ndarray:
    """S_j = ||b_j||^2 for every column of every layer."""
    return np.concatenate([(m ** 2).sum(0) for m in b.values()])


def noise_sum(path: Path) -> float:
    """Sum over rounds of sigma^2; recomputed as the probe does, checked against the log."""
    total = probe.accumulated_noise(path)
    logged = sum(float(row["aggregate_noise_variance"]) for row in _rows(path / "train_rounds.csv"))
    _require_finite([total, logged], "noise sum", path)
    if not math.isclose(total, logged, rel_tol=1e-6):
        raise Incomplete(f"recomputed noise {total} != logged {logged}: {path}")
    return total


# --------------------------------------------------------------------------- analysis


def _seeds(runs: Sequence[Run]) -> list[int]:
    return sorted({r.seed for r in runs})


def _index(runs: Sequence[Run]) -> dict[tuple, Run]:
    return {(r.seed, r.rank, r.epsilon, r.split): r for r in runs}


def measured_r(noisy: Run, clip: Run, cache: dict) -> np.ndarray:
    if (noisy.seed, noisy.adapter_seed) != (clip.seed, clip.adapter_seed):
        raise Incomplete(f"unpaired noisy/clip runs: {noisy.path} / {clip.path}")
    b_noisy, b_clip = _b(noisy, cache), _b(clip, cache)
    sigma2 = noise_sum(noisy.path)
    return np.concatenate([r_per_column(b_noisy[name], b_clip[name], sigma2) for name in b_noisy])


def _b(run: Run, cache: dict) -> dict[str, np.ndarray]:
    if run.path not in cache:
        cache[run.path] = b_matrices(run.path)
    return cache[run.path]


def analyse_regime(runs: Sequence[Run], cache: dict) -> dict[str, Any]:
    main = [r for r in runs if not r.split]
    seeds = _seeds(main)
    if len(seeds) != 2:
        raise Incomplete(f"regime {runs[0].regime}: predictor seeds {seeds}, need 2")
    clips = {r.clip for r in runs}
    if len(clips) != 1:
        raise Incomplete(f"regime {runs[0].regime}: several clip bounds {sorted(clips)}")
    clip = clips.pop()
    settings = {(r.lr, r.local_epochs) for r in runs}
    if len(settings) != 1:
        raise Incomplete(f"regime {runs[0].regime}: several (lr, local_epochs) {sorted(settings)}")
    lr, local_epochs = settings.pop()
    idx = _index(runs)
    get = lambda seed, rank, eps, split=False: idx.get((seed, rank, eps, split))
    missing = [(s, r) for s in seeds for r in RANKS if get(s, r, CLIP_EPS) is None]
    if missing:
        raise Incomplete(f"main clip-only arms missing (seed, rank): {missing}")

    # Step 1: clean column energy.
    energy = {(s, r): column_energy(_b(get(s, r, CLIP_EPS), cache)) for s in seeds for r in RANKS}
    cell_eps = sorted({r.epsilon for r in main if not r.clip_only})
    if R_CHECK_EPS not in cell_eps:
        raise Incomplete("no eps = 4 cell for the R check")

    # Step 2: noise memory, R check, shrink.
    def r_median(rank: int, eps: float) -> tuple[float, dict[int, float]] | None:
        values, by_seed = [], {}
        for s in seeds:
            noisy = get(s, rank, eps)
            if noisy is None:
                return None
            col = measured_r(noisy, get(s, rank, CLIP_EPS), cache)
            values.append(col)
            by_seed[s] = float(np.median(col))
        return float(np.median(np.concatenate(values))), by_seed

    r8 = {}
    for eps in cell_eps:
        got = r_median(8, eps)
        if got is None:
            raise Incomplete(f"noisy r = 8 arm missing at eps {eps}")
        r8[eps] = got
    r1 = r_median(1, R_CHECK_EPS)
    if r1 is None:
        raise Incomplete("R-check arm (noisy r = 1 at eps 4) missing")
    check = r_check(r1[0], r8[R_CHECK_EPS][0])
    sigma2 = {eps: statistics.mean(noise_sum(get(s, 8, eps).path) for s in seeds)
              for eps in cell_eps}
    return {"clip": clip, "lr": lr, "local_epochs": local_epochs,
            "adapter_seeds": sorted({r.adapter_seed for r in runs}),
            "seeds": seeds, "energy": energy, "cell_eps": cell_eps,
            "r8": r8, "r1": r1, "r_check": check, "sigma2_sum": sigma2,
            "get": get, "r_median": r_median}


def analyse(sweep_dirs: Sequence[Path]) -> dict[str, Any]:
    runs, code_sha = load_runs(sweep_dirs)
    cache: dict = {}
    regimes = sorted({r.regime for r in runs})
    stage1 = {n: analyse_regime([r for r in runs if r.regime == n], cache) for n in regimes}
    checks = {n: s["r_check"] for n, s in stage1.items()}
    passed = all(c["passed"] for c in checks.values())

    # R per (regime, eps, rank): one value per cell if the check passed, per rank if not.
    r_raw: dict[tuple[int, float, int], float] = {}
    for n, s in stage1.items():
        for eps in s["cell_eps"]:
            for rank in RANKS:
                if passed or rank == 8:
                    r_raw[n, eps, rank] = s["r8"][eps][0]
                else:
                    got = s["r_median"](rank, eps)
                    if got is None:
                        raise RCheckFailed(json.dumps({
                            "r_check": checks, "missing": [n, eps, rank],
                            "note": "R check failed: R must be measured at r in {1, 2, 4} in "
                                    "every cell (48-60 runs, protocol step 2). Report to the "
                                    "user before launching."}, default=str))
                    r_raw[n, eps, rank] = got[0]
    if passed:
        shrunk = shrink(r_raw)
    else:
        shrunk = {}
        for rank in RANKS:
            shrunk.update(shrink({k: v for k, v in r_raw.items() if k[2] == rank}))

    report_regimes, rhat_all, extensions = {}, [], {}
    for n, s in stage1.items():
        cells = {}
        for eps in s["cell_eps"]:
            v_by_rank = {r: shrunk[n, eps, r] * s["sigma2_sum"][eps] for r in RANKS}
            q = {r: float(np.median(np.concatenate([s["energy"][seed, r] for seed in s["seeds"]])))
                 / (D_OUT * v_by_rank[r]) for r in RANKS}
            q_seed = {seed: {r: float(np.median(s["energy"][seed, r])) / (D_OUT * v_by_rank[r])
                             for r in RANKS} for seed in s["seeds"]}
            rhat_seed = {seed: rule_rank(q_seed[seed]) for seed in s["seeds"]}
            cells[eps] = {
                "sigma2_sum": s["sigma2_sum"][eps], "R_cell": {r: shrunk[n, eps, r] for r in RANKS},
                "R_measured_r8": s["r8"][eps][0], "R_measured_r8_by_seed": s["r8"][eps][1],
                "V": v_by_rank[8], "V_by_rank": v_by_rank, "Q": q, "Q_by_seed": q_seed,
                "r_hat": rule_rank(q),
                "r_hat_sensitivity": {t: rule_rank(q, t) for t in SENSITIVITY_THRESHOLDS},
                "r_hat_by_seed": rhat_seed,
                "seed_disagreement": len(set(rhat_seed.values())) > 1,
                "log_Q_slope_by_seed": {seed: log_slope(RANKS, [q_seed[seed][r] for r in RANKS])
                                        for seed in s["seeds"]},
            }
            rhat_all.append(cells[eps]["r_hat"])
        mono = monotone_noise([{"sigma2_sum": c["sigma2_sum"], "V": c["V"]} for c in cells.values()])
        extensions[n] = extension_decision({e: c["r_hat"] for e, c in cells.items()}, mono)
        report_regimes[n] = {"clip": s["clip"], "lr": s["lr"], "local_epochs": s["local_epochs"],
                             "seeds": s["seeds"], "adapter_seeds": s["adapter_seeds"], "cells": cells,
                             "monotone_V": mono, "extension": extensions[n],
                             "s3": s3_and_split(n, s, cells, cache)}

    groups_clip, groups_noisy = [], []
    for n, s in stage1.items():
        get = s["get"]
        for r in RANKS:
            groups_clip.append([get(seed, r, CLIP_EPS).test_accuracy for seed in s["seeds"]])
        for eps in s["cell_eps"]:
            for r in RANKS:
                arms = [get(seed, r, eps) for seed in s["seeds"]]
                if all(arms):
                    groups_noisy.append([a.test_accuracy for a in arms])
    sd_clip, sd_noisy = pooled_residual_sd(groups_clip), pooled_residual_sd(groups_noisy)
    uppers = [x["sd_upper95"] for x in (sd_clip, sd_noisy) if x["sd_upper95"] is not None]
    return {"rule": "n1_predictor", "status": overall_status(rhat_all, extensions),
            "r_check": checks, "r_check_passed": passed,
            "shrink_applied": all(v == 1.0 for v in shrunk.values()),
            "regimes": report_regimes,
            "power_sd": {"clip_only": sd_clip, "noisy": sd_noisy,
                         "sd_for_power": max(uppers) if uppers else None,
                         "note": "split arm excluded; residuals from each cell's mean"},
            "code_sha256": code_sha,
            "note": ("predictor seeds only; eps are noise levels until v3 gate (e); S3 and the "
                     "split contrast are secondary and descriptive (2 seeds)")}


def s3_and_split(regime: int, s: dict[str, Any], cells: dict[float, Any], cache: dict) -> dict:
    get, seeds, clip = s["get"], s["seeds"], s["clip"]
    tel_f = {seed: {r: round_telemetry(get(seed, r, CLIP_EPS).path) for r in RANKS}
             for seed in seeds}
    route_f = clip_route(tel_f, split=False, bound=clip)
    s_tilde = {seed: {r: float(np.median(s["energy"][seed, r])) for r in RANKS} for seed in seeds}
    slope_f = {seed: log_slope(RANKS, [s_tilde[seed][r] for r in RANKS]) for seed in seeds}
    clip_binding = {seed: {r: float(tel_f[seed][r]["f"].mean()) for r in RANKS} for seed in seeds}
    out: dict[str, Any] = {
        "joint": {**route_f, "S_tilde_by_seed": s_tilde, "observed_slope_by_seed": slope_f,
                  "observed_slope_mean": _mean_or_none(slope_f.values()),
                  "mean_clients_clipped_fraction": clip_binding}}
    split_clip = [(seed, r) for seed in seeds for r in RANKS if get(seed, r, CLIP_EPS, True) is None]
    if split_clip:
        out["split"] = {"status": "incomplete", "missing_clip_only": split_clip}
        return out
    for seed in seeds:
        for r in RANKS:
            a, b = get(seed, r, CLIP_EPS, True), get(seed, r, CLIP_EPS)
            if a.adapter_seed != b.adapter_seed:
                raise Incomplete(f"split arm not paired with the C_f arm: {a.path}")
    clip_b = clip * math.sqrt(1.0 - SPLIT_FRACTION)
    tel_s = {seed: {r: round_telemetry(get(seed, r, CLIP_EPS, True).path) for r in RANKS}
             for seed in seeds}
    route_s = clip_route(tel_s, split=True, bound=clip_b)
    energy_s = {(seed, r): column_energy(_b(get(seed, r, CLIP_EPS, True), cache))
                for seed in seeds for r in RANKS}
    s_tilde_s = {seed: {r: float(np.median(energy_s[seed, r])) for r in RANKS} for seed in seeds}
    slope_s = {seed: log_slope(RANKS, [s_tilde_s[seed][r] for r in RANKS]) for seed in seeds}
    if any(v is None for v in (*slope_f.values(), *slope_s.values())):
        raise Incomplete("non-positive column-energy median")
    obs = [slope_s[seed] - slope_f[seed] for seed in seeds]
    clip_diff = route_s["m_beta"] - route_f["m_beta"]
    delta_beta = route_s["beta_bar"] - route_f["beta_bar"]
    pred = delta_beta - clip_diff
    sens1 = -clip_diff
    sens2 = (route_s["beta"] - route_f["beta"]) - (route_s["beta"] * route_s["m"]
                                                    - route_f["beta"] * route_f["m"])
    out["split"] = {
        **route_s, "clip_B": clip_b, "S_tilde_by_seed": s_tilde_s,
        "observed_slope_by_seed": slope_s,
        "mean_clients_adapter_clipped_fraction": {
            seed: {r: float(tel_s[seed][r]["fB"].mean()) for r in RANKS} for seed in seeds}}
    out["contrast"] = {
        "delta_slope_obs_by_seed": dict(zip(seeds, obs)), "delta_slope_obs_mean": statistics.mean(obs),
        "delta_slope_pred": pred, "sensitivity_clip_term_only": sens1,
        "sensitivity_product_form": sens2, "delta_beta": delta_beta,
        "clip_part": clip_diff, "verdict": contrast_verdicts(obs, pred, sens1, clip_diff),
        "secondary_Q": split_q_contrast(s, cells, energy_s, cache)}
    return out


def split_q_contrast(s: dict[str, Any], cells: dict[float, Any], energy_s: dict,
                     cache: dict) -> dict[str, Any]:
    get, seeds = s["get"], s["seeds"]
    missing = [(seed, r) for seed in seeds for r in RANKS if get(seed, r, SPLIT_EPS, True) is None]
    if missing or SPLIT_EPS not in cells:
        return {"status": "incomplete", "missing_noisy": missing}
    r_raw, sigma2, r_by_seed = {}, {}, {}
    for r in RANKS:
        cols = []
        for seed in seeds:
            col = measured_r(get(seed, r, SPLIT_EPS, True), get(seed, r, CLIP_EPS, True), cache)
            cols.append(col)
            r_by_seed.setdefault(r, {})[seed] = float(np.median(col))
        r_raw[r] = float(np.median(np.concatenate(cols)))
        sigma2[r] = statistics.mean(noise_sum(get(seed, r, SPLIT_EPS, True).path) for seed in seeds)
    r_cell = shrink(r_raw)
    r_slope = log_slope(RANKS, [r_raw[r] for r in RANKS])
    q_split = {seed: {r: float(np.median(energy_s[seed, r])) / (D_OUT * r_cell[r] * sigma2[r])
                      for r in RANKS} for seed in seeds}
    q_f = cells[SPLIT_EPS]["Q_by_seed"]
    slope = lambda q: log_slope(RANKS, [q[r] for r in RANKS])
    delta = {seed: _diff(slope(q_split[seed]), slope(q_f[seed])) for seed in seeds}
    return {"R_split": r_raw, "R_split_by_seed": r_by_seed, "R_split_cell": r_cell,
            "R_log_slope": r_slope,
            "R_affected": r_slope is None or abs(r_slope) > R_SLOPE_FLAG,
            "Q_split_by_seed": q_split, "delta_log_Q_slope_by_seed": delta,
            "delta_log_Q_slope_mean": _mean_or_none(delta.values())}


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _mean_or_none(values: Iterable[float | None]) -> float | None:
    values = list(values)
    return None if any(v is None for v in values) else statistics.mean(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path,
                        help="report path (default: <first sweep dir>/n1_predictor.json)")
    args = parser.parse_args()
    out = args.out or args.sweep_dirs[0] / "n1_predictor.json"
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        report = analyse(args.sweep_dirs)
        code = 0
    except RCheckFailed as failure:
        report = {"rule": "n1_predictor", "status": "r_check_failed_needs_runs",
                  **json.loads(str(failure))}
        code = 3
    except Incomplete as error:
        print(json.dumps({"rule": "n1_predictor", "status": "incomplete", "reason": str(error)}))
        return 2
    report |= {"sources": [str(p) for p in args.sweep_dirs], "script_sha256": sha,
               "probe_script_sha256": hashlib.sha256(_PROBE_PATH.read_bytes()).hexdigest()}
    text = json.dumps(report, indent=2, default=str)
    out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: report.get(k) for k in ("status", "r_check_passed")}, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
