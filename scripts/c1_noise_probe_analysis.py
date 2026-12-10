"""Apply the fixed C1 noise-probe reading to the two finished probe sweeps.

Rules are fixed in ``docs/protocols/2026-12_c1_dp_aware_rank.md`` ("C1 noise
probe"). EXPLORATORY: 2 seeds, a direction only.

    python scripts/c1_noise_probe_analysis.py results/sweeps/<id>T_c1_noise_probe_v1 \
        results/sweeps/<id>T_c1_noise_probe_ext_v1
    python scripts/c1_noise_probe_analysis.py results/sweeps/<id>T_c1_noise_probe_steps_v1

The FFA-LoRA cells may come from one sweep or several; all directories given
must be finished sweeps with one code fingerprint, and the FFA-LoRA runs read
together must share one local regime (local epochs and records per client).
A sweep with several regimes is read once per regime with ``--local-epochs``
and ``--out``. ``--trend`` then applies the fixed dose-response read to two or
more reports (see ``trend`` below).

For each noise level eps in {1e4, 1e3}, seed, adapted layer and B column, with
``N_eps = C_out * sum_r sigma2_r`` (the per-round aggregate noise variance the
server applied, recomputed from the run's own configuration and active-client
counts):

* ``R     = (||b_eps||^2 - ||b_clip||^2) / N_eps``   (energy excess)
* ``R_vec = ||b_eps - b_clip||^2 / N_eps``           (vector difference; the same
  seed gives the same frozen A and data order)

R and R_vec are reported as continuous estimates: the median and IQR over the
80 (seed, layer, column) cells per level, plus each seed's median. Only the 2
seeds are independent, so there is no CI. The verdict is advice on a
noise-memory factor, applied in this order (first match wins):

1. ``contraction``: median R_vec < 0.5 at both levels (conservative:
   divergence between trajectories only raises R_vec);
2. ``linear_adequate``: median R >= 0.8 at eps = 1e3;
3. ``partial_contraction_calibrate_factor``: median R in [0.5, 0.8) at 1e3;
4. ``inconclusive`` otherwise.

Descriptive only (does not change the verdict): each (seed, layer, column) cell
is also classed with the same cuts and precedence -- ``contracted`` (R_vec <
0.5), ``linear`` (R >= 0.8), ``partial`` (0.5 <= R < 0.8), ``unclassified`` --
and the fraction of cells in each class is reported per level, overall and per
seed, so that a split across columns is not hidden by the median.

Each FFA-LoRA run's local optimizer steps per round, E, are computed from its
own record: ``train_rounds.csv`` ``examples / active_clients`` (records per
client after the validation split and cap), its ``batch_size`` and
``local_epochs``. The first-order momentum pull-back factor ``c_E =
sum_{k=1..E} (1 - beta^k) / (1 - beta)`` uses its ``local_momentum``. Both are
reported so the transfer of the verdict to another regime can be judged.

The verdict holds for this regime only (N = 10, 1,024 records per client); it
must be re-checked in v3's clip-only pilot before use there. Writes
``c1_noise_probe.json`` into the first sweep directory. Exit 0, or 2 if incomplete.

Which B is read (correction, 2026-12-09). ``b_eps`` and ``b_clip`` must be the
round-T global B, because ``N_eps`` sums the noise over all T rounds. The
default ``--b-source round_t`` reads ``checkpoints/fedavg_server_checkpoint.pt``
and checks that its ``round`` equals ``num_server_rounds``. The reports written
before this correction read ``final_model.pt``, which the server writes from the
*validation-selected* checkpoint (``server_app.py``), so they paired B from
different rounds against T rounds of noise. ``--b-source final_model``
reproduces those reports and is kept only for that purpose.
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

CLIP_EPS = 1e9
LEVELS = (1e4, 1e3)
CONTRACTION_CUT = 0.5   # median R_vec below this at both levels
LINEAR_CUT = 0.8        # median R at eps 1e3 at or above this
CLASSES = ("contracted", "partial", "linear", "unclassified")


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
    return {"q1": q1, "median": q2, "q3": q3, "iqr": q3 - q1, "n": len(values)}


def column_class(r: float, r_vec: float) -> str:
    """Class one column with the verdict's cuts and precedence (descriptive only)."""
    if r_vec < CONTRACTION_CUT:
        return "contracted"
    if r >= LINEAR_CUT:
        return "linear"
    if r >= CONTRACTION_CUT:
        return "partial"
    return "unclassified"


def class_fractions(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    counts = {name: 0 for name in CLASSES}
    for r, r_vec in pairs:
        counts[column_class(r, r_vec)] += 1
    return {"n": len(pairs), **{name: counts[name] / len(pairs) for name in CLASSES}}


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


def pullback_factor(steps: int, momentum: float) -> float:
    """First-order momentum pull-back factor over one local loop of ``steps`` steps."""
    if momentum == 0.0:
        return float(steps)
    return sum((1.0 - momentum ** k) / (1.0 - momentum) for k in range(1, steps + 1))


def local_steps(run_dir: Path) -> dict[str, Any]:
    """Local optimizer steps per round from the run's own config and round records."""
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    per_client = {int(row["examples"]) / int(row["active_clients"])
                  for row in _rows(run_dir / "train_rounds.csv") if int(row["active_clients"]) > 0}
    equal = all(float(n).is_integer() for n in per_client)
    steps = sorted({cfg["local_epochs"] * math.ceil(n / cfg["batch_size"]) for n in per_client})
    momentum = float(cfg.get("local_momentum", 0.9))
    return {"records_per_client": sorted(per_client), "equal_shards": equal,
            "batch_size": cfg["batch_size"], "local_epochs": cfg["local_epochs"],
            "momentum": momentum, "steps_per_round": steps,
            "pullback_factor": [pullback_factor(e, momentum) for e in steps]}


B_SOURCES = ("round_t", "final_model")
B_SOURCE = "round_t"   # set by --b-source; see the module docstring


def _final_model_b(run_dir: Path) -> dict[str, Any]:
    """B from ``final_model.pt``: the validation-selected model, not round T."""
    import torch

    state = torch.load(run_dir / "checkpoints" / "final_model.pt", map_location="cpu",
                       weights_only=False)
    return {name.removesuffix(".lora_B"): tensor.reshape(tensor.shape[0], -1).double()
            for name, tensor in state.items() if name.endswith("lora_B")}


def _round_t_b(run_dir: Path) -> dict[str, Any]:
    """Round-T global B from the server checkpoint, in the codec's global order.

    For ``ffa_lora`` the global arrays are the head parameters followed by each
    adapter's ``lora_B`` in ``lora_modules`` order (``adapters/codec.py``), the
    same order as the ``lora_B`` keys of the model state dict.
    """
    import torch

    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    if cfg.get("adapter_method") != "ffa_lora":
        raise Incomplete(f"round-T B read is defined for ffa_lora only: {run_dir}")
    checkpoint = torch.load(run_dir / "checkpoints" / "fedavg_server_checkpoint.pt",
                            map_location="cpu", weights_only=False)
    if int(checkpoint["round"]) != int(cfg["num_server_rounds"]):
        raise Incomplete(f"server checkpoint is round {checkpoint['round']}, "
                         f"not {cfg['num_server_rounds']}: {run_dir}")
    names = list(_final_model_b(run_dir))   # layer names, in state-dict order
    arrays = list(checkpoint["parameters"])[-len(names):]
    result = {}
    for name, tensor in zip(names, arrays, strict=True):
        if tensor.ndim != 4 or tuple(tensor.shape[2:]) != (1, 1):
            raise Incomplete(f"unexpected B array shape {tuple(tensor.shape)} in {run_dir}")
        result[name] = tensor.reshape(tensor.shape[0], -1).double()
    return result


def final_b(run_dir: Path) -> dict[str, Any]:
    """The B matrices the reading uses (``B_SOURCE``)."""
    return _round_t_b(run_dir) if B_SOURCE == "round_t" else _final_model_b(run_dir)


def _run_epochs(run_dir: Path) -> int:
    return int(json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["local_epochs"])


def analyse(probe_dir: Path, *extra_dirs: Path, local_epochs: int | None = None) -> dict[str, Any]:
    cells = [cell for path in (probe_dir, *extra_dirs) for cell in _cells(path)]
    if len({c["code_sha256"] for c in cells}) != 1:
        raise Incomplete("cells come from more than one code fingerprint")
    ffa_cells = [c for c in cells if c["overrides"].get("adapter-method") == "ffa_lora"
                 and (local_epochs is None or _run_epochs(Path(c["run_dir"])) == local_epochs)]
    ffa: dict[tuple[float, int], Path] = {}
    for c in ffa_cells:
        key = (float(c["overrides"]["epsilon"]), int(c["seed"]))
        if key in ffa:
            raise Incomplete(f"two FFA-LoRA runs for {key}: several regimes; use --local-epochs")
        ffa[key] = Path(c["run_dir"])
    seeds = sorted({seed for (_, seed) in ffa})
    needed = [(eps, s) for eps in (*LEVELS, CLIP_EPS) for s in seeds]
    if len(seeds) != 2 or any(key not in ffa for key in needed):
        raise Incomplete(f"FFA-LoRA cells present: {sorted(ffa)}")
    report: dict[str, Any] = {}
    steps = {f"eps{eps:g}_s{seed}": local_steps(path) for (eps, seed), path in sorted(ffa.items())}
    regimes = {(tuple(v["records_per_client"]), v["local_epochs"], tuple(v["steps_per_round"]))
               for v in steps.values()}
    if len(regimes) != 1:
        raise Incomplete(f"FFA-LoRA runs span several local regimes: {sorted(regimes)}")
    for eps in LEVELS:
        r_values, r_vec_values, per_seed, seed_medians, seed_classes = [], [], {}, {}, {}
        for seed in seeds:
            seed_r, seed_r_vec = [], []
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
                seed_r += r
                seed_r_vec += r_vec
                layers[name] = {"R": r, "R_vec": r_vec, "N_eps": n_eps,
                                "clip_column_energy": (b_clip ** 2).sum(0).tolist()}
            if len(layers) != 5:
                raise Incomplete(f"expected 5 adapted layers, found {len(layers)}")
            per_seed[seed] = layers
            seed_medians[seed] = {"R": statistics.median(seed_r),
                                  "R_vec": statistics.median(seed_r_vec)}
            seed_classes[seed] = class_fractions(list(zip(seed_r, seed_r_vec)))
        report[f"eps{eps:g}"] = {"R": _quartiles(r_values), "R_vec": _quartiles(r_vec_values),
                                 "seed_medians": seed_medians,
                                 "column_classes": {
                                     "all": class_fractions(list(zip(r_values, r_vec_values))),
                                     "by_seed": seed_classes},
                                 "by_seed": per_seed}
    r_1e3 = report["eps1000"]["R"]["median"]
    if all(report[f"eps{e:g}"]["R_vec"]["median"] < CONTRACTION_CUT for e in LEVELS):
        reading = "contraction"
    elif r_1e3 >= LINEAR_CUT:
        reading = "linear_adequate"
    elif r_1e3 >= CONTRACTION_CUT:
        reading = "partial_contraction_calibrate_factor"
    else:
        reading = "inconclusive"
    debiased = [{"seed": int(c["seed"]), "run_dir": c["run_dir"]} for c in cells
                if c["overrides"].get("rank-policy") == "debiased"]
    return {"rule": "c1_noise_probe", "reading": reading,
            "cuts": {"contraction_R_vec": CONTRACTION_CUT, "linear_R_eps1e3": LINEAR_CUT},
            "levels": report, "local_steps": steps,
            "debiased_runs": debiased, "code_sha256": cells[0]["code_sha256"],
            "note": ("exploratory; 2 independent seeds, no CI; advice on a noise-memory "
                     "factor for this regime only; re-check in v3's clip-only pilot")}


TREND_LEVEL = "eps10000"   # primary: per-seed median R_vec at eps 1e4
TREND_SECONDARY = "eps1000"  # secondary: per-seed median R at eps 1e3 (reported only)


def trend(paths: list[Path]) -> dict[str, Any]:
    """Fixed dose-response read across reports of different local regimes.

    Each report is one regime with one step count E and pull-back factor c_E.
    Reports are ordered by c_E, largest first. For each seed, the primary series
    is that seed's median R_vec at eps 1e4; it is "monotone" if it never falls
    as c_E falls (weaker pull-back should leave more noise). The label is
    ``consistent_with_monotone`` if every seed is monotone, ``inconsistent`` if
    none is, else ``mixed``. The R series at eps 1e3 is reported, not labelled.
    2 seeds: a direction only, no significance claim. Shard size and curvature
    also differ between regimes, so a monotone trend supports but does not
    isolate c_E.
    """
    points = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        factors = {f for run in report["local_steps"].values() for f in run["pullback_factor"]}
        steps = {e for run in report["local_steps"].values() for e in run["steps_per_round"]}
        if len(factors) != 1 or len(steps) != 1:
            raise Incomplete(f"{path}: not a single local regime")
        points.append({"source": str(path), "steps_per_round": steps.pop(),
                       "pullback_factor": factors.pop(),
                       "R_vec_eps1e4": report["levels"][TREND_LEVEL]["seed_medians"],
                       "R_eps1e3": report["levels"][TREND_SECONDARY]["seed_medians"]})
    if len(points) < 2:
        raise Incomplete("trend needs at least two reports")
    points.sort(key=lambda point: point["pullback_factor"], reverse=True)
    seeds = [set(point["R_vec_eps1e4"]) for point in points]
    if any(seed_set != seeds[0] for seed_set in seeds):
        raise Incomplete("reports do not share the same seeds")
    monotone = {}
    for seed in sorted(seeds[0]):
        series = [point["R_vec_eps1e4"][seed]["R_vec"] for point in points]
        monotone[seed] = all(later >= earlier for earlier, later in zip(series, series[1:]))
    hits = sum(monotone.values())
    label = ("consistent_with_monotone" if hits == len(monotone)
             else "inconsistent" if hits == 0 else "mixed")
    chance_per_seed = 1.0 / math.factorial(len(points))
    return {"rule": "c1_noise_probe_trend", "reading": label, "monotone_by_seed": monotone,
            "points": points,
            "chance_monotone": {"per_seed": chance_per_seed,
                                "all_seeds": chance_per_seed ** len(monotone)},
            "note": ("exploratory; 2 seeds, direction only. With no effect and exchangeable "
                     "values, a k-point series is non-decreasing by chance with probability "
                     "1/k! per seed (see chance_monotone). No tie tolerance: near-equal R_vec "
                     "values decide the label by noise; read the per-point series. Shard size "
                     "and curvature differ between regimes, so the trend supports but does "
                     "not isolate c_E")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("probe_dir", type=Path, nargs="?")
    parser.add_argument("extra_dirs", type=Path, nargs="*")
    parser.add_argument("--local-epochs", type=int,
                        help="read only FFA-LoRA runs with this local_epochs")
    parser.add_argument("--out", type=Path,
                        help="report path (default: <probe_dir>/c1_noise_probe.json)")
    parser.add_argument("--trend", type=Path, nargs="+", metavar="REPORT",
                        help="apply the fixed trend read to two or more reports")
    parser.add_argument("--b-source", choices=B_SOURCES, default="round_t",
                        help="round_t (default; correct) or final_model (reproduces the "
                             "pre-correction reports only)")
    args = parser.parse_args()
    global B_SOURCE
    B_SOURCE = args.b_source
    if args.trend:
        try:
            result = trend(args.trend)
        except Incomplete as error:
            print(json.dumps({"rule": "c1_noise_probe_trend", "status": "incomplete",
                              "reason": str(error)}))
            return 2
        result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        text = json.dumps(result, indent=2, default=str)
        print(text)
        if args.out:
            args.out.write_text(text + "\n", encoding="utf-8")
        return 0
    if args.probe_dir is None:
        parser.error("probe_dir is required unless --trend is given")
    try:
        report = analyse(args.probe_dir, *args.extra_dirs, local_epochs=args.local_epochs)
    except Incomplete as error:
        print(json.dumps({"rule": "c1_noise_probe", "status": "incomplete", "reason": str(error)}))
        return 2
    report["sources"] = [str(path) for path in (args.probe_dir, *args.extra_dirs)]
    report["b_source"] = B_SOURCE
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = json.dumps(report, indent=2, default=str)
    print(json.dumps({k: report[k] for k in ("rule", "reading", "local_steps")} | {
        lvl: {"R": v["R"], "R_vec": v["R_vec"], "seed_medians": v["seed_medians"],
              "column_classes": v["column_classes"]}
        for lvl, v in report["levels"].items()}, indent=2))
    report_path = args.out or args.probe_dir / "c1_noise_probe.json"
    report_path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
