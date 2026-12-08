"""Exploratory one-factor-at-a-time sweeps around the LightDP reference run."""
from __future__ import annotations

import argparse
from pathlib import Path

from lightdp_fl.experiments import PlannedRun, run_suite, utc_run_id

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SWEEPS = [
    PlannedRun("Sweep_Reference"),
    PlannedRun("Sweep_epsilon_3", {"epsilon": 3.0}),
    PlannedRun("Sweep_epsilon_9", {"epsilon": 9.0}),
    PlannedRun("Sweep_clients_25", {"num-clients": 25}),
    PlannedRun("Sweep_clients_100", {"num-clients": 100}),
    PlannedRun("Sweep_colluders_20", {"max-colluders": 20}),
    PlannedRun("Sweep_stragglers_20", {"max-stragglers": 20}),
    PlannedRun("Sweep_client_update_clip_0.5", {"client-update-clip": 0.5}),
    PlannedRun("Sweep_local_lr_0.005", {"local-learning-rate": 0.005}),
    PlannedRun("Sweep_nonIID_dirichlet", {"partition-method": "dirichlet"}),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--run-id", help="Optional output prefix. Defaults to the current UTC timestamp.")
    p.add_argument("--gpu", action="store_true",
                   help="Use the CUDA simulation profile (requires CUDA-enabled PyTorch).")
    args = p.parse_args()
    run_suite(
        SWEEPS,
        project_root=PROJECT_ROOT,
        run_id=args.run_id or utc_run_id(microseconds=False),
        rounds=args.rounds,
        gpu=args.gpu,
        base={"method": "lightdp", "epsilon": 6.0},
    )


if __name__ == "__main__":
    main()
