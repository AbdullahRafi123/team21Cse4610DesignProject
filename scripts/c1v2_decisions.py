"""Apply the pre-registered C1 v2 analysis rules to a finished sweep.

Rules and thresholds are fixed in ``docs/protocols/2026-12_c1_dp_aware_rank.md``
("C1 v2"). Prints a JSON report, writes ``c1v2_<rule>.json`` into the sweep
directory, and exits 0, or 2 if the records are incomplete.

    python scripts/c1v2_decisions.py informative results/sweeps/<id>T_c1_dp_rank_v2
    python scripts/c1v2_decisions.py summary     results/sweeps/<id>T_c1_dp_rank_v2

``informative`` A noise level is informative for H1.2 if, for every noise
                seed, at least 3 of the 5 adapted layers of the no-DP
                FFA-LoRA r = 8 run have a final ``B`` column whose squared
                norm exceeds that level's accumulated per-column noise plus
                the debiased margin, ``N (1 + z sqrt(2 / C_out))``, with
                ``N = C_out * sum_r sigma2_r``. ``sigma2_r`` is read from the
                debiased run's ``rank_schedule.csv`` at that level and seed.
``summary``     Descriptive H1.2 table (needs ``c1v2_informative.json``): per
                noise level and variant, selected and final validation
                accuracy, mean per-layer trainable rank, cumulative uplink and
                bytes to 90% of the same seed's no-DP FFA-LoRA plateau (the
                primary outcome), paired (by seed) differences, the H1.2
                direction rule at informative levels, and the no-DP
                byte-matched comparison (FFA-LoRA at round k and best through
                round k, where k is the first round its uplink reaches
                head-only's total).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

MIN_LAYERS = 3
STAGE = "noise"


class Incomplete(Exception):
    pass


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cells(sweep_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("finished"):
        raise Incomplete("manifest.json: sweep not finished")
    cells = [{**row, "overrides": json.loads(row["overrides"])}
             for row in _rows(sweep_dir / "cells.csv") if row["status"] in ("completed", "reused")]
    if len({c["code_sha256"] for c in cells}) != 1:
        raise Incomplete("cells come from more than one code fingerprint")
    return cells


def _variant(overrides: dict[str, Any]) -> str:
    method = overrides.get("adapter-method", "")
    return f"{method}_{overrides['rank-policy']}" if method == "dynamic_ffa_lora" else method


def _level(overrides: dict[str, Any]) -> str:
    return "no_dp" if overrides.get("method") == "no_dp" else f"eps{float(overrides['epsilon']):g}"


def _noise_cells(cells: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    """(level, variant, seed) -> cell, for the noise stage (no-DP cells may be reused)."""
    table = {}
    for cell in cells:
        if cell["stage"] == STAGE:
            table[_level(cell["overrides"]), _variant(cell["overrides"]), int(cell["seed"])] = cell
    return table


# ----------------------------------------------------------- informative
def informative(sweep_dir: Path) -> dict[str, Any]:
    import torch

    table = _noise_cells(_cells(sweep_dir))
    seeds = sorted({seed for (_, _, seed) in table})
    levels = sorted({lvl for (lvl, _, _) in table if lvl != "no_dp"})
    if len(seeds) != 2 or len(levels) != 3:
        raise Incomplete(f"noise stage seeds {seeds}, levels {levels}")
    report: dict[str, Any] = {}
    for level in levels:
        per_seed = {}
        for seed in seeds:
            signal_cell = table.get(("no_dp", "ffa_lora", seed))
            noise_cell = table.get((level, "dynamic_ffa_lora_debiased", seed))
            if signal_cell is None or noise_cell is None:
                raise Incomplete(f"missing no-DP ffa_lora or debiased cell for {level}/{seed}")
            state = torch.load(Path(signal_cell["run_dir"]) / "checkpoints" / "final_model.pt",
                               map_location="cpu", weights_only=False)
            schedule = _rows(Path(noise_cell["run_dir"]) / "rank_schedule.csv")
            sigma2 = {}
            for row in schedule:
                sigma2[int(row["round"])] = float(row["aggregate_noise_variance"])
            z = float(json.loads((Path(noise_cell["run_dir"]) / "run_config.json")
                                 .read_text(encoding="utf-8"))["rank_noise_z"])
            layers = {}
            for name, tensor in state.items():
                if not name.endswith("lora_B"):
                    continue
                b = tensor.reshape(tensor.shape[0], -1).double()
                c_out = b.shape[0]
                accumulated = c_out * sum(sigma2.values())
                threshold = accumulated * (1.0 + z * math.sqrt(2.0 / c_out))
                energy = float((b ** 2).sum(0).max())
                layers[name.removesuffix(".lora_B")] = {
                    "max_column_energy": energy, "threshold": threshold, "above": energy > threshold,
                }
            if len(layers) != 5:
                raise Incomplete(f"expected 5 adapted layers, found {len(layers)}")
            count = sum(layer["above"] for layer in layers.values())
            per_seed[seed] = {"layers_above": count, "informative": count >= MIN_LAYERS,
                              "layers": layers}
        report[level] = {"informative": all(s["informative"] for s in per_seed.values()),
                         "by_seed": per_seed}
    return {"rule": "informative", "min_layers": MIN_LAYERS, "levels": report}


# --------------------------------------------------------------- summary
DEBIASED, ENERGY, FFA, HEAD = ("dynamic_ffa_lora_debiased", "dynamic_ffa_lora_energy",
                               "ffa_lora", "head_only")
H12_ACCURACY_MARGIN_PP = 1.0   # deviation from H1.2's "one SD across seeds" (protocol)
TARGET_FRACTION = 0.9          # primary outcome: 90% of the no-DP FFA-LoRA plateau


def _history(run: Path) -> dict[int, float]:
    return {int(r["round"]): float(r["val_accuracy"]) for r in _rows(run / "history.csv")}


def _run_summary(cell: dict[str, Any], target: float | None) -> dict[str, Any]:
    run = Path(cell["run_dir"])
    train = _rows(run / "train_rounds.csv")
    lora_rank = int(json.loads((run / "run_config.json").read_text(encoding="utf-8"))["lora_rank"])
    # Mean over all rounds 1..R (warm-up included) of the per-layer trainable rank.
    per_layer = [int(r["rank_trainable_total"]) / 5 for r in train if r.get("rank_trainable_total")]
    history = _history(run)
    bytes_to_target = None
    if target is not None:
        for row in train:
            if history.get(int(row["round"]), -math.inf) >= target:
                bytes_to_target = int(float(row["cumulative_uplink_bytes"]))
                break
    return {
        "selected_val": float(cell["selected_validation_accuracy"]),
        "selected_round": int(float(cell["selected_validation_round"])),
        "final_val": float(cell["final_validation_accuracy"]),
        "lora_rank": lora_rank,
        "mean_trainable_rank_per_layer": statistics.fmean(per_layer) if per_layer else None,
        "uplink_bytes": int(float(cell["cumulative_uplink_bytes"])),
        "target_val": target,
        "bytes_to_target": bytes_to_target,   # None: target never reached
    }


def _byte_matched(ffa: dict[str, Any], head: dict[str, Any]) -> dict[str, Any] | None:
    """FFA-LoRA at the first round k whose cumulative uplink reaches head-only's total.

    Reports FFA's accuracy at round k and its best over rounds <= k. Head-only's
    selected accuracy is a best-over-all-rounds value, so only the second FFA
    number is the like-for-like comparison.
    """
    budget = int(float(head["cumulative_uplink_bytes"]))
    history = _history(Path(ffa["run_dir"]))
    for row in _rows(Path(ffa["run_dir"]) / "train_rounds.csv"):
        if int(float(row["cumulative_uplink_bytes"])) >= budget:
            k = int(row["round"])
            return {"round": k, "ffa_uplink_bytes": int(float(row["cumulative_uplink_bytes"])),
                    "head_only_uplink_bytes": budget,
                    "ffa_val_at_round": history.get(k),
                    "ffa_best_val_through_round": max(v for r, v in history.items() if 1 <= r <= k),
                    "head_only_selected_val": float(head["selected_validation_accuracy"]),
                    "head_only_final_val": float(head["final_validation_accuracy"])}
    return None


def _h12_direction(runs: dict[str, dict[int, dict[str, Any]]], seeds: list[int]
                   ) -> dict[str, Any] | None:
    if not (DEBIASED in runs and FFA in runs
            and set(runs[DEBIASED]) == set(runs[FFA]) == set(seeds)):
        return None
    by_seed = {}
    for seed in seeds:
        deb, ffa = runs[DEBIASED][seed], runs[FFA][seed]
        rank_ok = deb["mean_trainable_rank_per_layer"] <= deb["lora_rank"] / 2
        gap = deb["selected_val"] - ffa["selected_val"]
        by_seed[seed] = {"rank_ok": rank_ok, "debiased_minus_ffa_pp": gap,
                         "accuracy_ok": gap >= -H12_ACCURACY_MARGIN_PP}
    return {"supported": all(s["rank_ok"] and s["accuracy_ok"] for s in by_seed.values()),
            "by_seed": by_seed}


def summary(sweep_dir: Path) -> dict[str, Any]:
    informative_path = sweep_dir / "c1v2_informative.json"
    if not informative_path.is_file():
        raise Incomplete("run the 'informative' rule first (c1v2_informative.json missing)")
    informative_levels = json.loads(informative_path.read_text(encoding="utf-8"))["levels"]
    table = _noise_cells(_cells(sweep_dir))
    seeds = sorted({seed for (_, _, seed) in table})
    targets = {}
    for seed in seeds:
        if ("no_dp", FFA, seed) not in table:
            raise Incomplete(f"missing no-DP ffa_lora cell for seed {seed}")
        plateau = float(table["no_dp", FFA, seed]["selected_validation_accuracy"])
        targets[seed] = TARGET_FRACTION * plateau
    report: dict[str, Any] = {}
    for level in sorted({lvl for (lvl, _, _) in table}):
        variants = sorted({v for (lvl, v, _) in table if lvl == level})
        runs = {v: {s: _run_summary(table[level, v, s], targets[s])
                    for s in seeds if (level, v, s) in table} for v in variants}
        paired = {}
        for a, b in ((DEBIASED, ENERGY), (DEBIASED, FFA), (FFA, HEAD)):
            if a in runs and b in runs and set(runs[a]) == set(runs[b]) == set(seeds):
                diffs = [runs[a][s]["selected_val"] - runs[b][s]["selected_val"] for s in seeds]
                paired[f"{a}-{b}"] = {"by_seed": diffs, "mean": statistics.fmean(diffs)}
        informative_flag = (informative_levels.get(level, {}).get("informative")
                            if level != "no_dp" else None)
        report[level] = {"informative": informative_flag, "runs": runs,
                         "paired_selected_val_pp": paired,
                         "h12_direction": (_h12_direction(runs, seeds)
                                           if informative_flag else None)}
    matched = {}
    for seed in seeds:
        ffa, head = table.get(("no_dp", FFA, seed)), table.get(("no_dp", HEAD, seed))
        if ffa and head:
            matched[seed] = _byte_matched(ffa, head)
    return {"rule": "summary", "targets_val_pct": targets, "levels": report,
            "no_dp_byte_matched": matched,
            "h12_rule": {"rank": "mean over rounds 1..R of rank_trainable_total/5 <= lora_rank/2",
                         "accuracy_pp": f"debiased - ffa_lora selected_val >= -{H12_ACCURACY_MARGIN_PP}",
                         "seeds": "both must hold on every seed"},
            "note": "descriptive; 2 seeds; exploratory (protocol)"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rule", choices=("informative", "summary"))
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    try:
        report = {"informative": informative, "summary": summary}[args.rule](args.sweep_dir)
    except Incomplete as error:
        print(json.dumps({"rule": args.rule, "status": "incomplete", "reason": str(error)}))
        return 2
    report["source"] = str(args.sweep_dir)
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = json.dumps(report, indent=2, default=str)
    print(text)
    (args.sweep_dir / f"c1v2_{args.rule}.json").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
