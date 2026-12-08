"""Run plain FedAvg and its client-update privacy variants (hybrid CNN model).

Suite: No-DP, then Vanilla DP, SMPC-DP and LightDP at epsilon 3, 6 and 9
(or one epsilon with --epsilon). Every run is verified before the next starts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from lightdp_fl.experiments import PlannedRun, run_suite, utc_run_id

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIVATE_METHODS = (
    ("vanilla_dp", "Vanilla_local_noise_adding"),
    ("smpc_dp", "SMPC_DP"),
    ("lightdp", "LightDP"),
)


def planned_runs(epsilon: float | None) -> list[PlannedRun]:
    epsilons = (3.0, 6.0, 9.0) if epsilon is None else (epsilon,)
    runs = [PlannedRun("No_DP", {"method": "no_dp", "epsilon": 6.0})]
    runs += [
        PlannedRun(f"{label}_eps{int(eps)}", {"method": method, "epsilon": eps})
        for eps in epsilons
        for method, label in PRIVATE_METHODS
    ]
    return runs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=8, help="Executed source results used 8 rounds.")
    p.add_argument(
        "--algorithm", choices=("fedavg", "clipped_fedavg"), default="fedavg",
        help="fedavg is local SGD; clipped_fedavg clips per-example gradients during local SGD.",
    )
    p.add_argument("--partition-method", choices=("iid", "label_shards", "dirichlet"), default="iid")
    p.add_argument("--dirichlet-alpha", type=float, default=0.5)
    p.add_argument("--epsilon", type=float, choices=(3.0, 6.0, 9.0),
                   help="Run the no-DP baseline and the three private methods at this epsilon.")
    p.add_argument("--run-id", help="Optional output prefix. Defaults to the current UTC timestamp.")
    p.add_argument("--gpu", action="store_true",
                   help="Use the CUDA simulation profile (requires CUDA-enabled PyTorch).")
    p.add_argument("--gpu-fraction", choices=("1.0", "0.5", "0.25"), default="1.0",
                   help="Per-client GPU scheduling reservation for a one-GPU throughput pilot.")
    args = p.parse_args()
    if not args.gpu and args.gpu_fraction != "1.0":
        p.error("--gpu-fraction requires --gpu")
    run_suite(
        planned_runs(args.epsilon),
        project_root=PROJECT_ROOT,
        run_id=args.run_id or utc_run_id(),
        rounds=args.rounds,
        gpu=args.gpu,
        gpu_fraction=args.gpu_fraction,
        base={
            "training-algorithm": args.algorithm,
            "partition-method": args.partition_method,
            "dirichlet-alpha": args.dirichlet_alpha,
        },
    )


if __name__ == "__main__":
    main()
