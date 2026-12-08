"""Apply the pre-registered W2/W3 decision rules to finished sweeps.

Every rule and threshold below is fixed in
``docs/protocols/2026-12_w2_w3_clip_split_adapter_seed.md`` (revision 3).
Each subcommand prints a JSON report, writes it into the sweep directory,
and exits 0 (rule passes / ran), 3 (rule fails) or 2 (records incomplete).

    python scripts/w2w3_decisions.py gate    results/sweeps/<id>T_w3_adapter_seed_v1
    python scripts/w2w3_decisions.py w3      results/sweeps/<id>T_w3_adapter_seed_v1
    python scripts/w2w3_decisions.py control results/sweeps/<id>T_w2_clip_split_v1

``gate``    W2 runs only if, in W3's FFA r = 8 runs, the adapter's mean
            squared-norm share is in [0.05, 0.95], the mean fraction of
            clients over the clip is >= 0.5, and FFA r = 8 beats head-only
            by >= 1.0 pp.
``w3``      Crossed random-effects ANOVA (10 adapter seeds x 3 run seeds)
            per variant: exact F test for the A-draw component and a
            conservative upper bound on its SD.
``control`` W2 control falsifiers: the head learning-rate ratio and the
            joint clip C, each chosen on the selection seed, compared with
            head_adapter by a paired 90% CI on the confirm seeds.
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

from scipy import stats

SHARE_BAND = (0.05, 0.95)
MIN_BINDING_FRACTION = 0.5
MIN_B_GAIN_PP = 1.0
ALPHA = 0.05
NEGLIGIBLE_SD_PP = 0.5
CONTROL_MARGIN_PP = 0.5
PRIMARY = "ffa_lora_r8"
METRIC = "selected_validation_accuracy"


class Incomplete(Exception):
    pass


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cells(sweep_dir: Path) -> list[dict[str, Any]]:
    """Finished, single-code cells of a sweep, with parsed overrides."""
    manifest = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("finished"):
        raise Incomplete("manifest.json: sweep not finished")
    cells = []
    for row in _rows(sweep_dir / "cells.csv"):
        if row["status"] not in ("completed", "reused"):
            continue
        cells.append({**row, "overrides": json.loads(row["overrides"])})
    codes = {cell["code_sha256"] for cell in cells}
    if len(codes) != 1:
        raise Incomplete(f"cells come from {len(codes)} code fingerprints")
    return cells


def _variant(overrides: dict[str, Any]) -> str:
    method = overrides.get("adapter-method", "")
    if method == "head_only":
        return "head_only"
    return f"{method}_r{overrides.get('lora-rank')}"


def _w3_tables(cells: list[dict[str, Any]], required: tuple[str, ...] | None = None
               ) -> tuple[dict[str, dict[tuple[int, int], float]], dict[int, float]]:
    """Adapter-seed x run-seed tables per variant, and head-only by run seed.

    ``required`` limits the completeness check (and the tables) to those
    variants; by default all three measured variants are required.
    """
    tables: dict[str, dict[tuple[int, int], float]] = {}
    for cell in cells:
        if cell["stage"] == "measure":
            key = (int(cell["overrides"]["adapter-seed"]), int(cell["seed"]))
            tables.setdefault(_variant(cell["overrides"]), {})[key] = float(cell[METRIC])
    head = {int(c["seed"]): float(c[METRIC]) for c in cells if c["stage"] == "anchor"}
    if required is not None:
        tables = {name: tables.get(name, {}) for name in required}
    if len(tables) != (len(required) if required else 3) or any(
            len(t) != 30 for t in tables.values()) or len(head) != 3:
        raise Incomplete(f"measure cells {[len(t) for t in tables.values()]}, anchor {len(head)}")
    return tables, head


def _b_gain(table: dict[tuple[int, int], float], head: dict[int, float]) -> float:
    return statistics.fmean(
        statistics.fmean(v for (_, s), v in table.items() if s == seed) - head[seed]
        for seed in sorted(head)
    )


# ------------------------------------------------------------------ gate
def gate(sweep_dir: Path) -> tuple[dict[str, Any], int]:
    cells = _cells(sweep_dir)
    tables, head = _w3_tables(cells, required=(PRIMARY,))  # only FFA r8 and the anchor
    ffa = [c for c in cells if c["stage"] == "measure" and _variant(c["overrides"]) == PRIMARY]
    shares, binding = [], []
    for cell in ffa:
        for record in _rows(Path(cell["run_dir"]) / "train_rounds.csv"):
            shares.append(float(record["mean_preclip_adapter_sq_share"]))
            binding.append(int(record["clients_over_clip"]) / max(int(record["active_clients"]), 1))
    share, bind, gain = statistics.fmean(shares), statistics.fmean(binding), _b_gain(tables[PRIMARY], head)
    checks = {
        "adapter_sq_share_in_band": SHARE_BAND[0] <= share <= SHARE_BAND[1],
        "clipping_binds": bind >= MIN_BINDING_FRACTION,
        "b_beats_head_only": gain >= MIN_B_GAIN_PP,
    }
    report = {
        "rule": "gate", "status": "pass" if all(checks.values()) else "fail", "checks": checks,
        "mean_adapter_sq_share": share, "mean_fraction_clients_over_clip": bind,
        "ffa_r8_minus_head_only_pp": gain, "code_sha256": ffa[0]["code_sha256"],
        "thresholds": {"share_band": SHARE_BAND, "min_binding_fraction": MIN_BINDING_FRACTION,
                       "min_b_gain_pp": MIN_B_GAIN_PP},
    }
    return report, 0 if report["status"] == "pass" else 3


# -------------------------------------------------------------------- w3
def anova(table: dict[tuple[int, int], float]) -> dict[str, Any]:
    """Two-way crossed random effects, one observation per cell."""
    adapters = sorted({i for i, _ in table})
    seeds = sorted({j for _, j in table})
    a, d = len(adapters), len(seeds)
    grand = statistics.fmean(table.values())
    row = {i: statistics.fmean(table[i, j] for j in seeds) for i in adapters}
    col = {j: statistics.fmean(table[i, j] for i in adapters) for j in seeds}
    df_a, df_d, df_e = a - 1, d - 1, (a - 1) * (d - 1)
    ms_a = d * sum((row[i] - grand) ** 2 for i in adapters) / df_a
    ms_d = a * sum((col[j] - grand) ** 2 for j in seeds) / df_d
    ms_e = sum((table[i, j] - row[i] - col[j] + grand) ** 2
               for i in adapters for j in seeds) / df_e
    f_obs = ms_a / ms_e if ms_e > 0 else math.inf
    # F = MS_A/MS_E ~ (1 + d*theta) F(df_a, df_e), theta = sigma2_a / sigma2_e.
    theta_lower = max(0.0, (f_obs / stats.f.ppf(1 - ALPHA, df_a, df_e) - 1) / d)
    theta_upper = max(0.0, (f_obs / stats.f.ppf(ALPHA, df_a, df_e) - 1) / d)
    sigma2_e_upper = df_e * ms_e / stats.chi2.ppf(ALPHA, df_e)
    # Bonferroni: both one-sided 95% bounds hold together with >= 90% probability.
    sd_a_upper = math.sqrt(theta_upper * sigma2_e_upper)
    return {
        "levels": {"adapter_seeds": a, "run_seeds": d}, "df": [df_a, df_d, df_e],
        "ms": {"a": ms_a, "d": ms_d, "e": ms_e},
        "sigma2_estimates_truncated": {"a": max(0.0, (ms_a - ms_e) / d),
                                       "d": max(0.0, (ms_d - ms_e) / a), "e": ms_e},
        "f_a": f_obs, "p_a": float(stats.f.sf(f_obs, df_a, df_e)),
        "theta_a_90ci": [theta_lower, theta_upper],
        "sd_a_upper_pp_conservative_90": sd_a_upper,
        "grand_mean": grand,
    }


def w3(sweep_dir: Path) -> tuple[dict[str, Any], int]:
    cells = _cells(sweep_dir)
    tables, head = _w3_tables(cells)
    results = {name: anova(table) for name, table in sorted(tables.items())}
    order = sorted(results, key=lambda n: results[n]["p_a"])  # Holm over the 3 variants
    for rank, name in enumerate(order):
        adjusted = min(1.0, results[name]["p_a"] * (len(order) - rank))
        previous = results[order[rank - 1]]["p_a_holm"] if rank else 0.0
        results[name]["p_a_holm"] = max(adjusted, previous)
    primary = results[PRIMARY]
    gain = _b_gain(tables[PRIMARY], head)
    detectable = primary["p_a"] < ALPHA
    negligible = primary["sd_a_upper_pp_conservative_90"] < NEGLIGIBLE_SD_PP
    if gain < MIN_B_GAIN_PP:
        outcome = "uninformative_b_does_not_matter"
    elif detectable:
        outcome = "detectable"
    elif negligible:
        outcome = "negligible"
    else:
        outcome = "inconclusive"
    report = {
        "rule": "w3", "status": "ran", "primary_variant": PRIMARY, "outcome": outcome,
        "ffa_r8_minus_head_only_pp": gain,
        "secondary_detectable_holm": {n: r["p_a_holm"] < ALPHA for n, r in results.items()
                                      if n != PRIMARY},
        "variants": results, "code_sha256": cells[0]["code_sha256"],
    }
    return report, 0


# --------------------------------------------------------------- control
CONTROLS = (  # (name, select stage, evaluation stage, key, levels); LR first
    ("lr", "lr_select", "lr_control", "head-lr-multiplier", (0.25, 0.5, 2.0, 4.0)),
    ("clip", "c_select", "joint_c_control", "client-update-clip", (0.5, 2.0)),
)


def _paired_verdict(control: dict[int, float], treated: dict[int, float]) -> dict[str, Any]:
    """Paired 90% CI of control - head_adapter over the confirm seeds."""
    seeds = sorted(treated)
    diffs = [control[s] - treated[s] for s in seeds]
    mean = statistics.fmean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    half = float(stats.t.ppf(1 - ALPHA, len(diffs) - 1)) * se
    low, high = mean - half, mean + half
    if low > -CONTROL_MARGIN_PP:
        verdict = "reproduces_gain"        # control at most 0.5 pp worse (one-sided 95%)
    elif high < 0.0:
        verdict = "split_better"           # split better than control (one-sided 95%)
    else:
        verdict = "inconclusive"
    return {"diff_by_seed": dict(zip(seeds, diffs)), "mean_diff": mean, "se": se,
            "ci90": [low, high], "verdict": verdict}


def control(sweep_dir: Path) -> tuple[dict[str, Any], int]:
    decisions = json.loads((sweep_dir / "decisions.json").read_text(encoding="utf-8"))
    confirm = decisions.get("confirm", {}).get("status")
    if confirm != "confirmed":
        return {"rule": "control", "status": "not_applicable", "confirm": confirm}, 0
    cells = _cells(sweep_dir)
    treated = {int(c["seed"]): float(c[METRIC]) for c in cells if c["stage"] == "confirm"
               and c["overrides"].get("clip-groups") == "head_adapter"}
    if len(treated) != 3:
        raise Incomplete("confirm head_adapter cells missing")
    results: dict[str, Any] = {}
    for name, select_stage, eval_stage, key, levels in CONTROLS:
        chosen = {float(c["overrides"][key]): float(c[METRIC]) for c in cells
                  if c["stage"] == select_stage}
        if set(chosen) != set(levels):
            raise Incomplete(f"{select_stage} cells missing")
        # Best on the selection seed; ties go to the level closest to the default
        # 1.0 (log scale), then to the smaller level.
        level = max(levels, key=lambda v: (chosen[v], -abs(math.log(v)), -v))
        evaluated = {int(c["seed"]): float(c[METRIC]) for c in cells if c["stage"] == eval_stage
                     and float(c["overrides"][key]) == level}
        if set(evaluated) != set(treated):
            raise Incomplete(f"{eval_stage} cells missing for {key}={level}")
        results[name] = {"key": key, "level": level, "selection_seed_scores": chosen,
                         **_paired_verdict(evaluated, treated)}
    joint = {int(c["seed"]): float(c[METRIC]) for c in cells if c["stage"] == "confirm"
             and c["overrides"].get("clip-groups") == "joint"}
    # Descriptive: the default joint arm on the same paired-CI scale (no decision).
    default_joint = _paired_verdict(joint, treated) if set(joint) == set(treated) else None
    verdicts = {name: r["verdict"] for name, r in results.items()}
    if verdicts["lr"] == "reproduces_gain":
        status = "falsified_per_group_step_size"
    elif verdicts["clip"] == "reproduces_gain":
        status = "falsified_clip_tuning"
    elif all(v == "split_better" for v in verdicts.values()):
        status = "survives"
    else:
        status = "inconclusive"
    report = {
        "rule": "control", "status": status, "head_adapter_by_seed": treated,
        "controls": results, "default_joint_descriptive": default_joint,
        "margin_pp": CONTROL_MARGIN_PP, "ci": "paired t, 90%, df 2",
    }
    return report, 0 if status == "survives" else 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rule", choices=("gate", "w3", "control"))
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    try:
        report, code = {"gate": gate, "w3": w3, "control": control}[args.rule](args.sweep_dir)
    except Incomplete as error:
        print(json.dumps({"rule": args.rule, "status": "incomplete", "reason": str(error)}))
        return 2
    report["source"] = str(args.sweep_dir)
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = json.dumps(report, indent=2, default=str)
    print(text)
    out = "w2_gate.json" if args.rule == "gate" else f"{args.rule}_decision.json"
    (args.sweep_dir / out).write_text(text + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
