"""Run a pre-registered, staged sweep end to end without human intervention.

The spec (configs/sweeps/*.toml) fixes every run and every decision rule.
Completed runs with an identical configuration are reused, so an interrupted
sweep resumes by rerunning the same command with the same --sweep-run-id.
See docs/SWEEPS.md.

Examples::

    python scripts/run_sweep.py --spec configs/sweeps/c1_dp_rank.toml --dry-run
    python scripts/run_sweep.py --spec configs/sweeps/c1_dp_rank.toml --backend flwr --gpu
    python scripts/run_sweep.py --spec configs/sweeps/c1_dp_rank.toml \
        --backend simulation --set cache-dir=/data/lightdp_cache
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from lightdp_fl.experiments import utc_run_id
from lightdp_fl.sweep import (
    OPERATIONAL_KEYS, SweepEngine, flwr_backend, load_spec, simulation_backend,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_set(items: list[str]) -> dict[str, object]:
    allowed = {key.replace("_", "-") for key in OPERATIONAL_KEYS} - {"tag", "resume"}
    values: dict[str, object] = {}
    for item in items:
        key, _, raw = item.partition("=")
        if key not in allowed:
            raise SystemExit(f"--set accepts only operational keys {sorted(allowed)}; "
                             f"change the spec for {key!r}")
        values[key] = raw
    return values


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--backend", choices=("simulation", "flwr"), default="simulation",
                   help="simulation: python -m lightdp_fl.simulate (no flwr executable); "
                        "flwr: the flwr CLI with pyproject federation profiles.")
    p.add_argument("--sweep-run-id", help="Reuse to resume. Default: <UTC timestamp>_<spec id>.")
    p.add_argument("--dry-run", action="store_true", help="Plan and report reuse; run nothing.")
    p.add_argument("--max-runs", type=int, help="Stop launching new runs after this many.")
    p.add_argument("--device", default="auto")
    p.add_argument("--gpu", action="store_true", help="flwr backend: use a GPU profile.")
    p.add_argument("--gpu-fraction", default="1.0",
                   help="simulation backend: GPUs per client; flwr backend: profile fraction.")
    p.add_argument("--num-cpus", type=float, default=1.0, help="simulation backend: CPUs per client.")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Operational run-config key (e.g. cache-dir); never changes cells.")
    args = p.parse_args()

    spec = load_spec(args.spec)
    spec.base.update(_parse_set(args.set))
    sweep_run_id = args.sweep_run_id or f"{utc_run_id(microseconds=False)}_{spec.id}"
    runner = None
    if not args.dry_run:
        if args.backend == "simulation":
            gpus = float(args.gpu_fraction) if args.device != "cpu" and args.gpu else 0.0
            runner = simulation_backend(PROJECT_ROOT, args.num_cpus, gpus, print)
        else:
            runner = flwr_backend(PROJECT_ROOT, args.gpu, args.gpu_fraction)
    device = "cuda" if args.gpu else args.device
    engine = SweepEngine(spec, args.spec.resolve(), PROJECT_ROOT, sweep_run_id, runner,
                         device=device, dry_run=args.dry_run, max_runs=args.max_runs)
    decisions = engine.run()
    print(f"\nSweep {sweep_run_id}: report at {engine.out / 'report.md'}")
    for name, decision in decisions.items():
        print(f"  {name}: {decision.get('status')}")
    failed = any(d.get("status") in ("incomplete",) for d in decisions.values())
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
