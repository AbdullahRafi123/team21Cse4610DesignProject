"""N1 gate (f): apply the fixed regime-selection rule to the tuning sweep.

Rule (``docs/protocols/2026-12_n1_rank_noise_crossover.md``, "Gate (f) rule"):
per regime (``num_clients``), group the tuning runs by (lr, local epochs, clip C);
exclude a configuration if any of its runs diverged (a non-finite ``val_loss`` in
``history.csv``) or did not complete; among the rest, take the highest mean
``selected_validation_accuracy`` over the tuning seeds; exact ties go to the
smaller C, then fewer epochs, then the lower lr. Test accuracy is never read. If
every configuration of a regime is excluded, the regime is blocked.

    python scripts/n1_gate_f_select.py results/sweeps/<id>_n1_gate_f_tuning_v1

Writes ``n1_gate_f.json`` and ``n1_gate_f.md`` (the tuning table) into the sweep
directory. TUNING RECORDS, not results. Exit 0, or 2 if the sweep is unfinished.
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

TUNING_SEEDS = (3101, 3102)


class Incomplete(Exception):
    pass


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def diverged(run_dir: Path) -> bool:
    """True if any validation loss in history.csv is non-finite (or unreadable)."""
    for row in _rows(run_dir / "history.csv"):
        try:
            if not math.isfinite(float(row["val_loss"])):
                return True
        except (KeyError, ValueError):
            return True
    return False


def load_tuning(sweep_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("finished"):
        raise Incomplete(f"{sweep_dir.name}: sweep not finished")
    runs = []
    for row in _rows(sweep_dir / "cells.csv"):
        overrides = json.loads(row["overrides"])
        run = {"regime": int(overrides["num-clients"]),
               "lr": float(overrides["local-learning-rate"]),
               "epochs": int(overrides["local-epochs"]),
               "clip": float(overrides["client-update-clip"]),
               "seed": int(row["seed"]), "status": row["status"],
               "run_dir": row["run_dir"], "diverged": None, "validation": None}
        if run["seed"] not in TUNING_SEEDS:
            raise Incomplete(f"run on a non-tuning seed {run['seed']}: {row['run_dir']}")
        if row["status"] in ("completed", "reused"):
            path = Path(row["run_dir"])
            run["diverged"] = diverged(path)
            metrics = json.loads((path / "final_metrics.json").read_text(encoding="utf-8"))
            run["validation"] = float(metrics["selected_validation_accuracy"])
        runs.append(run)
    return runs


def select(runs: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """The fixed rule, per regime. Pure: takes the loaded run records."""
    out: dict[int, dict[str, Any]] = {}
    for regime in sorted({r["regime"] for r in runs}):
        configs: dict[tuple, list[dict[str, Any]]] = {}
        for run in (r for r in runs if r["regime"] == regime):
            configs.setdefault((run["clip"], run["epochs"], run["lr"]), []).append(run)
        table = []
        for (clip, epochs, lr), members in sorted(configs.items()):
            seeds = sorted(m["seed"] for m in members)
            reasons = []
            if any(m["status"] not in ("completed", "reused") for m in members):
                reasons.append("run not completed")
            if any(m["diverged"] for m in members):
                reasons.append("diverged run")
            if seeds != sorted(TUNING_SEEDS):
                reasons.append(f"seeds {seeds}")
            values = [m["validation"] for m in members if m["validation"] is not None]
            table.append({"clip": clip, "epochs": epochs, "lr": lr,
                          "validation_by_seed": {m["seed"]: m["validation"] for m in members},
                          "mean_validation": statistics.mean(values) if values else None,
                          "excluded": bool(reasons), "reasons": reasons})
        eligible = [row for row in table if not row["excluded"]]
        if not eligible:
            out[regime] = {"status": "blocked", "table": table, "selected": None}
            continue
        best = max(row["mean_validation"] for row in eligible)
        tied = [row for row in eligible if row["mean_validation"] == best]
        tied.sort(key=lambda row: (row["clip"], row["epochs"], row["lr"]))
        chosen = tied[0]
        out[regime] = {"status": "selected", "table": table,
                       "selected": {"lr": chosen["lr"], "local_epochs": chosen["epochs"],
                                    "clip": chosen["clip"],
                                    "mean_validation": chosen["mean_validation"]},
                       "ties": len(tied)}
    return out


def markdown(result: dict[int, dict[str, Any]]) -> str:
    lines = ["# N1 gate (f) tuning table (tuning records, not results)", ""]
    for regime, block in result.items():
        lines += [f"## N = {regime}: {block['status']}", "",
                  "| C | epochs | lr | val. acc. by seed | mean | excluded |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for row in block["table"]:
            by_seed = ", ".join(f"{s}: {v:.2f}" if v is not None else f"{s}: -"
                                for s, v in sorted(row["validation_by_seed"].items()))
            mean = f"{row['mean_validation']:.2f}" if row["mean_validation"] is not None else "-"
            lines.append(f"| {row['clip']:g} | {row['epochs']} | {row['lr']:g} | {by_seed} | "
                         f"{mean} | {'; '.join(row['reasons']) or 'no'} |")
        if block["selected"]:
            s = block["selected"]
            lines += ["", f"Selected: lr {s['lr']:g}, {s['local_epochs']} local epochs, "
                          f"C_f = {s['clip']:g} (mean validation {s['mean_validation']:.2f})."]
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    try:
        result = select(load_tuning(args.sweep_dir))
    except Incomplete as error:
        print(json.dumps({"rule": "n1_gate_f", "status": "incomplete", "reason": str(error)}))
        return 2
    report = {"rule": "n1_gate_f", "regimes": result,
              "note": "tuning records, not results; validation accuracy only",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.sweep_dir / "n1_gate_f.json").write_text(json.dumps(report, indent=2) + "\n",
                                                   encoding="utf-8")
    (args.sweep_dir / "n1_gate_f.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
