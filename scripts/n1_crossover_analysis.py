"""N1 evaluation analysis: regret of the rank rule against the best constant rank.

Rules are fixed in ``docs/protocols/2026-12_n1_rank_noise_crossover.md``
("Analysis plan", "Failures"). Reads only each evaluation run's
``run_config.json`` and ``final_metrics.json`` (found through the sweep's
``cells.csv``) and the committed predictor JSON.

    python scripts/n1_crossover_analysis.py --predictor <predictor>/n1_predictor.json \
        results/sweeps/<id>_n1_evaluation --out results/sweeps/<id>_n1_evaluation/n1_crossover.json

Primary statistic: Delta = mean over cells of [A(cell, r_hat) - A(cell, r_const*)],
where A is the mean test accuracy over evaluation (seed, adapter-seed) pairs and
r_const* is the single rank with the lowest mean regret, chosen post hoc. A
10,000-replicate seed bootstrap resamples pair indices jointly for every cell and
rank and recomputes A, the argmax and r_const* in each replicate; the predictor
is held fixed. Verdict on the 90% percentile interval: supported (lower > 0),
contradicted (upper < 0), inconclusive otherwise; untestable if the predictor
said so; incomplete if fewer than 4 complete pairs remain.

Ties: r_const* and the per-cell best rank take the lowest rank among equal
means (``numpy.argmax``). The bootstrap and permutation generators use the
fixed seed ``RNG_SEED``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

RANKS = (0, 1, 2, 4, 8)
BOOTSTRAP = 10_000
PERMUTATIONS = 10_000
INTERVAL = (5.0, 95.0)
MIN_PAIRS = 4
RNG_SEED = 20261210
SENSITIVITY_THRESHOLDS = ("0.5", "2.0")
TUNING_SEEDS = (3101, 3102)          # gate (f)
TUNING_ADAPTER_SEEDS = (4101, 4102)
ANALYSED_METHODS = ("ffa_lora", "head_only")


class Incomplete(Exception):
    pass


# --------------------------------------------------------------------------- statistics


def mean_table(acc: np.ndarray) -> np.ndarray:
    """A(cell, rank) from acc[pair, cell, rank]."""
    return acc.mean(axis=-3)


def best_constant(table: np.ndarray) -> np.ndarray:
    """Index of the rank with the lowest mean regret (= highest mean A over cells)."""
    return table.mean(axis=-2).argmax(axis=-1)


def regret(table: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """Reg(cell) = max_r A(cell, r) - A(cell, picked r)."""
    return table.max(axis=-1) - np.take_along_axis(table, picks[..., None], axis=-1)[..., 0]


def delta(table: np.ndarray, rule: np.ndarray) -> np.ndarray:
    """mean Reg(best constant) - mean Reg(rule), for one table or a stack of tables."""
    const = best_constant(table)
    picked_rule = np.take_along_axis(table, np.broadcast_to(rule, table.shape[:-1])[..., None],
                                     axis=-1)[..., 0]
    picked_const = np.take_along_axis(table, np.broadcast_to(const[..., None],
                                                             table.shape[:-1])[..., None],
                                      axis=-1)[..., 0]
    return (picked_rule - picked_const).mean(axis=-1)


def bootstrap(acc: np.ndarray, rules: dict[str, np.ndarray], replicates: int = BOOTSTRAP,
              seed: int = RNG_SEED) -> dict[str, np.ndarray]:
    """Joint resample of pair indices, applied to every cell and rank."""
    rng = np.random.default_rng(seed)
    pairs = acc.shape[0]
    idx = rng.integers(pairs, size=(replicates, pairs))
    tables = acc[idx].mean(axis=1)            # (replicates, cells, ranks)
    return {name: delta(tables, rule) for name, rule in rules.items()}


def interval(draws: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(draws, INTERVAL)
    return float(lo), float(hi)


def verdict(lower: float, upper: float) -> str:
    if lower > 0:
        return "supported"
    if upper < 0:
        return "contradicted"
    return "inconclusive"


def spearman_permutation(x: Sequence[float], y: Sequence[float],
                         permutations: int = PERMUTATIONS, seed: int = RNG_SEED) -> dict[str, Any]:
    """Spearman rho and a two-sided permutation p over cells, (k + 1) / (B + 1)."""
    from scipy.stats import spearmanr

    x_arr, y_arr = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x_arr) == 0 or np.ptp(y_arr) == 0:
        return {"rho": None, "p": None, "n": len(x_arr), "note": "constant input"}
    rho = float(spearmanr(x_arr, y_arr).statistic)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(permutations):
        perm = rng.permutation(y_arr)
        if np.ptp(perm) and abs(float(spearmanr(x_arr, perm).statistic)) >= abs(rho) - 1e-12:
            hits += 1
    return {"rho": rho, "p": (hits + 1) / (permutations + 1), "n": len(x_arr)}


def sign_test(rule: Sequence[int], best: Sequence[int]) -> dict[str, Any]:
    """S2: among cells where r_hat differs from the observed best r, how many are below."""
    from scipy.stats import binomtest

    differ = [(a, b) for a, b in zip(rule, best) if a != b]
    below = sum(a < b for a, b in differ)
    p = float(binomtest(below, len(differ), 0.5).pvalue) if differ else None
    return {"cells_differ": len(differ), "below": below, "p_two_sided": p}


# --------------------------------------------------------------------------- inputs


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _failed_method(row: dict[str, str]) -> str | None:
    """The adapter method of a failed cell, from its overrides or its run config if present."""
    try:
        method = json.loads(row.get("overrides") or "{}").get("adapter-method")
    except json.JSONDecodeError:
        method = None
    config = Path(row.get("run_dir") or "") / "run_config.json"
    if method is None and row.get("run_dir") and config.is_file():
        method = json.loads(config.read_text(encoding="utf-8")).get("adapter_method")
    return method


def check_run_config(cfg: dict[str, Any], regime: dict[str, Any], path: Path) -> None:
    """Every evaluation run must use the predictor regime's gate-(f) settings."""
    problems = []
    if cfg.get("method") != "smpc_dp":
        problems.append(f"method {cfg.get('method')!r}")
    if cfg.get("clip_groups", "joint") != "joint":
        problems.append(f"clip_groups {cfg.get('clip_groups')!r}")
    if cfg.get("adapter_method") == "ffa_lora" and not math.isclose(
            float(cfg["lora_alpha"]), 2.0 * int(cfg["lora_rank"])):
        problems.append("lora_alpha != 2r")
    for key, expected in (("client_update_clip", regime["clip"]),
                          ("local_learning_rate", regime["lr"])):
        if not math.isclose(float(cfg[key]), float(expected)):
            problems.append(f"{key} {cfg[key]} != {expected}")
    if int(cfg["local_epochs"]) != int(regime["local_epochs"]):
        problems.append(f"local_epochs {cfg['local_epochs']} != {regime['local_epochs']}")
    if problems:
        raise Incomplete(f"evaluation run does not match the predictor regime ({'; '.join(problems)}): {path}")


def check_seed_disjoint(runs: list[dict[str, Any]], predictor: dict[str, Any]) -> None:
    """Evaluation seeds avoid the predictor and tuning seeds; adapter seeds likewise."""
    used_seeds = set(TUNING_SEEDS)
    used_adapter = set(TUNING_ADAPTER_SEEDS)
    for block in predictor["regimes"].values():
        used_seeds |= {int(s) for s in block["seeds"]}
        used_adapter |= {int(s) for s in block.get("adapter_seeds", ()) if int(s) >= 0}
    seeds = {run["seed"] for run in runs}
    adapter = {run["adapter_seed"] for run in runs if run["adapter_seed"] >= 0}
    clash = sorted(seeds & used_seeds) + sorted(adapter & used_adapter)
    if clash:
        raise Incomplete(f"evaluation seeds overlap predictor or tuning seeds: {clash}")


def load_evaluation(sweep_dirs: Sequence[Path], regimes: dict[int, dict[str, Any]] | None = None,
                    ) -> tuple[list[dict[str, Any]], set[int], list[str]]:
    """Completed FFA/head_only runs, the seeds of failed FFA/head_only cells, skipped notes.

    A failed cell whose method cannot be read is counted as failed (conservative).
    """
    runs, failed_seeds, skipped, fingerprints = [], set(), [], set()
    for sweep in sweep_dirs:
        manifest = json.loads((sweep / "manifest.json").read_text(encoding="utf-8"))
        if not manifest.get("finished"):
            raise Incomplete(f"{sweep.name}: sweep not finished")
        for row in _rows(sweep / "cells.csv"):
            if row["status"] not in ("completed", "reused"):
                if _failed_method(row) in (*ANALYSED_METHODS, None):
                    failed_seeds.add(int(row["seed"]))
                continue
            fingerprints.add(row["code_sha256"])
            path = Path(row["run_dir"])
            cfg = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
            method = cfg.get("adapter_method")
            if method == "head_only":
                rank = 0
            elif method == "ffa_lora":
                rank = int(cfg["lora_rank"])
            else:
                skipped.append(f"{method}: {path}")
                continue
            if regimes is not None:
                regime = regimes.get(int(cfg["num_clients"]))
                if regime is None:
                    raise Incomplete(f"regime N = {cfg['num_clients']} is not in the predictor: {path}")
                check_run_config(cfg, regime, path)
            metrics = json.loads((path / "final_metrics.json").read_text(encoding="utf-8"))
            runs.append({"regime": int(cfg["num_clients"]), "epsilon": float(cfg["epsilon"]),
                         "rank": rank, "seed": int(cfg["seed"]),
                         "adapter_seed": int(cfg.get("adapter_seed", -1)),
                         "test": float(metrics["test_accuracy"]),
                         "validation": float(metrics["selected_validation_accuracy"])})
    if len(fingerprints) > 1:
        raise Incomplete("evaluation runs come from more than one code fingerprint")
    return runs, failed_seeds, skipped


def build_table(runs: list[dict[str, Any]], failed_seeds: set[int], cells: list[tuple[int, float]],
                field: str) -> tuple[np.ndarray, list[int], list[int]]:
    """acc[pair, cell, rank] over complete pairs; a pair missing anywhere is dropped everywhere."""
    by_key: dict[tuple, dict[str, Any]] = {}
    adapter_seed: dict[int, int] = {}
    for run in runs:
        key = (run["seed"], run["regime"], run["epsilon"], run["rank"])
        if key in by_key:
            raise Incomplete(f"two evaluation runs for {key}")
        by_key[key] = run
        if adapter_seed.setdefault(run["seed"], run["adapter_seed"]) != run["adapter_seed"]:
            raise Incomplete(f"seed {run['seed']} is not paired with one adapter seed across runs")
    seeds = sorted({run["seed"] for run in runs} | failed_seeds)
    complete = [s for s in seeds if s not in failed_seeds and all(
        (s, n, e, r) in by_key for (n, e) in cells for r in RANKS)]
    dropped = [s for s in seeds if s not in complete]
    acc = np.array([[[by_key[s, n, e, r][field] for r in RANKS] for (n, e) in cells]
                    for s in complete]).reshape(len(complete), len(cells), len(RANKS))
    return acc, complete, dropped


def predictor_cells(predictor: dict[str, Any]) -> dict[tuple[int, float], dict[str, Any]]:
    cells = {}
    for regime, block in predictor["regimes"].items():
        for eps, cell in block["cells"].items():
            cells[int(regime), float(eps)] = cell
    return cells


# --------------------------------------------------------------------------- analysis


def _rank_index(ranks: Sequence[int]) -> np.ndarray:
    return np.array([RANKS.index(int(r)) for r in ranks])


def analyse_table(acc: np.ndarray, rule_ranks: dict[str, Sequence[int]]) -> dict[str, Any]:
    table = mean_table(acc)
    rules = {name: _rank_index(r) for name, r in rule_ranks.items()}
    draws = bootstrap(acc, rules)
    const = int(best_constant(table))
    regrets = {name: float(regret(table, rule).mean()) for name, rule in rules.items()}
    regrets |= {"best_constant": float(regret(table, np.full(table.shape[0], const)).mean()),
                "always_8": float(regret(table, np.full(table.shape[0], RANKS.index(8))).mean()),
                "head_only": float(regret(table, np.zeros(table.shape[0], dtype=int)).mean())}
    out = {"A": table.tolist(), "best_constant_rank": RANKS[const], "mean_regret": regrets,
           "observed_best_rank": [RANKS[i] for i in table.argmax(axis=-1)]}
    for name, rule in rules.items():
        lo, hi = interval(draws[name])
        out[f"delta_{name}"] = {"point": float(delta(table, rule)), "ci90": [lo, hi],
                                "verdict": verdict(lo, hi)}
    return out


def analyse(predictor: dict[str, Any], sweep_dirs: Sequence[Path]) -> dict[str, Any]:
    if predictor.get("status") == "untestable_in_range":
        return {"verdict": "untestable_in_range", "note": "decided from predictor arms; "
                "no evaluation stage runs"}
    if predictor.get("status") != "testable":
        raise Incomplete(f"predictor status is {predictor.get('status')!r}, not 'testable'")
    pcells = predictor_cells(predictor)
    cells = sorted(pcells)
    regimes = {int(n): block for n, block in predictor["regimes"].items()}
    runs, failed, skipped = load_evaluation(sweep_dirs, regimes)
    check_seed_disjoint(runs, predictor)
    acc, pairs, dropped = build_table(runs, failed, cells, "test")
    base = {"cells": [list(c) for c in cells], "pairs": pairs, "dropped_pairs": dropped,
            "skipped_runs": skipped}
    if len(pairs) < MIN_PAIRS:
        return base | {"verdict": "incomplete", "note": f"fewer than {MIN_PAIRS} complete pairs"}
    rhat = [pcells[c]["r_hat"] for c in cells]
    rule_ranks = {"r_hat": rhat} | {
        f"r_hat_threshold_{t}": [pcells[c]["r_hat_sensitivity"][t] for c in cells]
        for t in SENSITIVITY_THRESHOLDS}
    primary = analyse_table(acc, rule_ranks)
    val_acc, _, _ = build_table(runs, failed, cells, "validation")
    table = np.asarray(primary["A"])
    q8 = [math.log(pcells[c]["Q"]["8"] if "8" in pcells[c]["Q"] else pcells[c]["Q"][8])
          for c in cells]
    best = primary["observed_best_rank"]
    gain_8_vs_1 = (table[:, RANKS.index(8)] - table[:, RANKS.index(1)]).tolist()
    return base | {
        "verdict": primary["delta_r_hat"]["verdict"], "primary": primary,
        "secondary": {
            "S1_logQ8_vs_best_rank": spearman_permutation(q8, best),
            "S1_logQ8_vs_A8_minus_A1": spearman_permutation(q8, gain_8_vs_1),
            "S2_bias_direction": sign_test(rhat, best),
            "selected_validation": analyse_table(val_acc, {"r_hat": rhat}),
        },
        "r_hat": rhat, "seed_disagreement": [pcells[c]["seed_disagreement"] for c in cells],
        "note": "one primary test (delta_r_hat); everything under secondary is descriptive"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dirs", type=Path, nargs="*")
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    predictor = json.loads(args.predictor.read_text(encoding="utf-8"))
    try:
        report = analyse(predictor, args.sweep_dirs)
    except Incomplete as error:
        print(json.dumps({"rule": "n1_crossover", "status": "incomplete", "reason": str(error)}))
        return 2
    report = {"rule": "n1_crossover", **report, "predictor": str(args.predictor),
              "predictor_sha256": hashlib.sha256(args.predictor.read_bytes()).hexdigest(),
              "predictor_script_sha256": predictor.get("script_sha256"),
              "sources": [str(p) for p in args.sweep_dirs],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
