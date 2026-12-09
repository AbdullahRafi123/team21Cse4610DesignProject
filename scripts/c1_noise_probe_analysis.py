"""Apply the fixed C1 noise-probe reading to the two finished probe sweeps.

Rules are fixed in ``docs/protocols/2026-12_c1_dp_aware_rank.md`` ("C1 noise
probe"). EXPLORATORY: 2 seeds, a direction only.

    python scripts/c1_noise_probe_analysis.py results/sweeps/<id>T_c1_noise_probe_v1 \
        results/sweeps/<id>T_c1_noise_probe_ext_v1

For each noise level eps in {1e4, 1e3}, seed, adapted layer and B column, with
``N_eps = C_out * sum_r sigma2_r`` (the per-round aggregate noise variance the
server applied, recomputed from the run's own configuration and active-client
counts):

* ``R     = (||b_eps||^2 - ||b_clip||^2) / N_eps``   (energy excess)
* ``R_vec = ||b_eps - b_clip||^2 / N_eps``           (vector difference; the same
  seed gives the same frozen A and data order)

Reading: contraction if median R_vec < 0.5 at both levels; linear adequate if
median R >= 0.5 at eps = 1e3; otherwise inconclusive. Writes
``c1_noise_probe.json`` into the first sweep directory. Exit 0, or 2 if incomplete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any

CLIP_EPS = 1e9
LEVELS = (1e4, 1e3)
CUT = 0.5


class Incomplete(Exception):
    pass


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cells(sweep_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("finished"):
        raise Incomplete(f"{sweep_dir.name}: sweep not finished")
    return [{**row, "overrides": json.loads(row["overrides"])}
            for row in _rows(sweep_dir / "cells.csv") if row["status"] in ("completed", "reused")]


def _quartiles(values: list[float]) -> dict[str, float]:
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {"q1": q1, "median": q2, "q3": q3, "n": len(values)}


def accumulated_noise(run_dir: Path) -> float:
    """Sum over rounds of the per-coordinate aggregate noise variance the server applied."""
    from lightdp_fl.privacy import aggregate_noise_variance, calibrate

    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    calibration = calibrate(cfg["epsilon"], cfg["delta"], cfg["num_server_rounds"],
                            2.0 * cfg["client_update_clip"], cfg["num_clients"],
                            cfg["max_colluders"], cfg["max_stragglers"])
    total = 0.0
    for row in _rows(run_dir / "train_rounds.csv"):
        total += aggregate_noise_variance(cfg["method"], calibration, int(row["active_clients"]),
                                          cfg["num_clients"], cfg["max_colluders"],
                                          cfg["max_stragglers"])
    return total


def final_b(run_dir: Path) -> dict[str, Any]:
    import torch

    state = torch.load(run_dir / "checkpoints" / "final_model.pt", map_location="cpu",
                       weights_only=False)
    return {name.removesuffix(".lora_B"): tensor.reshape(tensor.shape[0], -1).double()
            for name, tensor in state.items() if name.endswith("lora_B")}


def analyse(probe_dir: Path, ext_dir: Path) -> dict[str, Any]:
    cells = _cells(probe_dir) + _cells(ext_dir)
    if len({c["code_sha256"] for c in cells}) != 1:
        raise Incomplete("cells come from more than one code fingerprint")
    ffa = {(float(c["overrides"]["epsilon"]), int(c["seed"])): Path(c["run_dir"])
           for c in cells if c["overrides"].get("adapter-method") == "ffa_lora"}
    seeds = sorted({seed for (_, seed) in ffa})
    needed = [(eps, s) for eps in (*LEVELS, CLIP_EPS) for s in seeds]
    if len(seeds) != 2 or any(key not in ffa for key in needed):
        raise Incomplete(f"FFA-LoRA cells present: {sorted(ffa)}")
    report: dict[str, Any] = {}
    for eps in LEVELS:
        r_values, r_vec_values, per_seed = [], [], {}
        for seed in seeds:
            noisy, clip = final_b(ffa[eps, seed]), final_b(ffa[CLIP_EPS, seed])
            n_eps_per_coord = accumulated_noise(ffa[eps, seed])
            layers = {}
            for name, b_eps in noisy.items():
                b_clip = clip[name]
                c_out = b_eps.shape[0]
                n_eps = c_out * n_eps_per_coord
                r = (((b_eps ** 2).sum(0) - (b_clip ** 2).sum(0)) / n_eps).tolist()
                r_vec = (((b_eps - b_clip) ** 2).sum(0) / n_eps).tolist()
                r_values += r
                r_vec_values += r_vec
                layers[name] = {"R": r, "R_vec": r_vec, "N_eps": n_eps,
                                "clip_column_energy": (b_clip ** 2).sum(0).tolist()}
            if len(layers) != 5:
                raise Incomplete(f"expected 5 adapted layers, found {len(layers)}")
            per_seed[seed] = layers
        report[f"eps{eps:g}"] = {"R": _quartiles(r_values), "R_vec": _quartiles(r_vec_values),
                                 "by_seed": per_seed}
    contraction = all(report[f"eps{e:g}"]["R_vec"]["median"] < CUT for e in LEVELS)
    linear = report["eps1000"]["R"]["median"] >= CUT
    reading = ("contraction" if contraction else "linear_adequate" if linear
               else "inconclusive")
    debiased = [{"seed": int(c["seed"]), "run_dir": c["run_dir"]} for c in cells
                if c["overrides"].get("rank-policy") == "debiased"]
    return {"rule": "c1_noise_probe", "reading": reading, "cut": CUT, "levels": report,
            "debiased_runs": debiased, "code_sha256": cells[0]["code_sha256"],
            "note": "exploratory; 2 seeds; a direction only (protocol)"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("probe_dir", type=Path)
    parser.add_argument("ext_dir", type=Path)
    args = parser.parse_args()
    try:
        report = analyse(args.probe_dir, args.ext_dir)
    except Incomplete as error:
        print(json.dumps({"rule": "c1_noise_probe", "status": "incomplete", "reason": str(error)}))
        return 2
    report["sources"] = [str(args.probe_dir), str(args.ext_dir)]
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = json.dumps(report, indent=2, default=str)
    print(json.dumps({k: report[k] for k in ("rule", "reading")} | {
        lvl: {"R": v["R"], "R_vec": v["R_vec"]} for lvl, v in report["levels"].items()}, indent=2))
    (args.probe_dir / "c1_noise_probe.json").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
