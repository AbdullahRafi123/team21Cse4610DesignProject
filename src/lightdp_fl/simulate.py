"""Run the Flower app through the in-process simulation engine.

Equivalent to ``flower-simulation`` / ``flwr run`` for local simulations, but
started as ``python -m lightdp_fl.simulate`` so it works where policy blocks
the ``flwr`` executables (for example Windows App Control). Used by the
sweep engine's ``simulation`` backend.
"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--app", required=True, help="Path to the Flower app (project root).")
    p.add_argument("--num-supernodes", type=int, required=True)
    p.add_argument("--run-config", required=True, help="Flower run-config override string.")
    p.add_argument("--backend-config", default='{"client_resources": {"num_cpus": 1, "num_gpus": 0.0}}')
    args = p.parse_args(argv)
    from flwr.simulation.run_simulation import run_simulation_from_cli

    sys.argv = [
        "flower-simulation", "--app", args.app,
        "--num-supernodes", str(args.num_supernodes),
        "--run-config", args.run_config,
        "--backend-config", args.backend_config,
    ]
    run_simulation_from_cli()


if __name__ == "__main__":
    main()
