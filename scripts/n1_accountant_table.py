"""N1 gate (b): the SMPC-DP accountant table for the N1 noise grid.

Rules are in ``docs/protocols/2026-12_n1_rank_noise_crossover.md`` ("Gates
before approval", gate (b)). Every entry is derived from the repo's own
``calibrate`` and ``aggregate_noise_variance`` with the N1 settings
(delta = 1e-5, T = 32, Cmax = Smax = 1, sensitivity 2C). Values are noise
levels, not validated privacy guarantees, until C1 v3 gate (e) is passed.

    python scripts/n1_accountant_table.py --clip 1.0 --out results/n1/accountant_table_clip1p0.json

The split B-clip arm (``clip-groups = head_adapter``, f = 0.99) keeps the
joint bound: the server calibrates to ``2 * client-update-clip`` whatever the
clip groups (``server_app.py``), and ``group_clip_bounds`` makes the squared
group bounds sum to the joint bound squared. Its eps = 4 entry is therefore
the joint-clip eps = 4 entry; ``split_clip_check`` asserts the bounds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

DELTA = 1e-5
ROUNDS = 32
CMAX = SMAX = 1
EPSILONS = (1.0, 2.0, 4.0, 8.0, 16.0)
POPULATIONS = (300, 1000)
B_ROWS = 512            # output channels of every adapted layer4 conv
UPLOAD_VALUES_R8 = 25_610   # FFA r = 8 upload (head + five B), as in the C1 table
SPLIT_HEAD_FRACTION = 0.99


def table(clip: float) -> list[dict[str, Any]]:
    from lightdp_fl.privacy import aggregate_noise_variance, calibrate

    rows = []
    for n in POPULATIONS:
        for eps in EPSILONS:
            calibration = calibrate(eps, DELTA, ROUNDS, 2.0 * clip, n, CMAX, SMAX)
            for m in (n, n - 1):
                sigma2 = aggregate_noise_variance("smpc_dp", calibration, m, n, CMAX, SMAX)
                rows.append({
                    "N": n, "epsilon": eps, "method": "smpc_dp", "active_clients": m,
                    "sigma2_per_coord": sigma2,
                    "noise_norm_per_round_r8": math.sqrt(sigma2 * UPLOAD_VALUES_R8),
                    # expected noise energy in one B column after T rounds
                    "per_column_noise_energy_32_rounds": B_ROWS * ROUNDS * sigma2,
                    # the debiased rule's bar: that energy times the margin 1 + 2*sqrt(2/512)
                    "per_column_threshold_32_rounds_with_margin":
                        B_ROWS * ROUNDS * sigma2 * (1.0 + 2.0 * math.sqrt(2.0 / B_ROWS)),
                    "rho_per_round": calibration.rho_round, "sensitivity": calibration.sensitivity,
                })
    return rows


def split_clip_check(clip: float) -> dict[str, Any]:
    """The f = 0.99 group bounds and their joint bound, from the package itself."""
    from lightdp_fl.config import RunConfig
    from lightdp_fl.training import group_clip_bounds

    cfg = RunConfig(client_update_clip=clip, clip_groups="head_adapter",
                    head_clip_fraction=SPLIT_HEAD_FRACTION, method="smpc_dp", epsilon=4.0,
                    adapter_method="ffa_lora")
    bounds = group_clip_bounds(cfg)
    joint = math.hypot(bounds["head"], bounds["adapter"])
    if not math.isclose(joint, clip, rel_tol=1e-12):
        raise RuntimeError(f"group bounds {bounds} do not keep the joint bound {clip}")
    return {"head_clip_fraction": SPLIT_HEAD_FRACTION, "bounds": bounds,
            "joint_bound": joint, "sensitivity": 2.0 * clip,
            "eps4_entry": "identical to the joint-clip eps = 4 rows (same calibrate inputs)"}


def markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["| N | ε | m | σ² per coord | noise norm / round (r = 8) | "
             "per-column noise energy, 32 rounds | threshold with 1.125 margin |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['N']} | {row['epsilon']:g} | {row['active_clients']} | "
                     f"{row['sigma2_per_coord']:.3g} | {row['noise_norm_per_round_r8']:.3g} | "
                     f"{row['per_column_noise_energy_32_rounds']:.3g} | "
                     f"{row['per_column_threshold_32_rounds_with_margin']:.3g} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clip", type=float, default=1.0,
                        help="client-update-clip C (gate (f)'s C_f; the table scales with C^2)")
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    args = parser.parse_args()
    rows = table(args.clip)
    report = {"rule": "n1_gate_b_accountant", "clip": args.clip, "delta": DELTA,
              "rounds": ROUNDS, "max_colluders": CMAX, "max_stragglers": SMAX,
              "rows": rows, "split_clip": split_clip_check(args.clip),
              "note": "noise levels from calibrate(); not validated guarantees before v3 gate (e)",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    print(markdown(rows))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
