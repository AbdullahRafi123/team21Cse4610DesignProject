"""Compare LoRA, FFA-LoRA and Dynamic FFA-LoRA under one protocol.

Each (method, seed) pair is a separate Flower run tagged
``<run-id>_<method>_r<rank>_s<seed>``. All runs share the frozen ResNet-18
stem, data partition, rounds, optimizer and client count; only the adapter
method (and seed) varies. Use several --seeds for confirmatory comparisons;
a single seed is exploratory (docs/RESEARCH_STANDARDS.md).

Examples::

    python scripts/run_adapter_suite.py --rounds 30 --seeds 2026 2027 2028 --gpu
    python scripts/run_adapter_suite.py --methods ffa_lora dynamic_ffa_lora \\
        --partition-method dirichlet --dirichlet-alpha 0.3 --rounds 30
    python scripts/run_adapter_suite.py --method lightdp --epsilon 6 --rounds 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

from lightdp_fl.experiments import ADAPTER_BASE_CONFIG, PlannedRun, run_suite, utc_run_id

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_METHODS = ("lora", "ffa_lora", "dynamic_ffa_lora")


def planned_runs(methods: list[str], seeds: list[int], rank: int) -> list[PlannedRun]:
    return [
        PlannedRun(f"{method}_r{rank}_s{seed}", {"adapter-method": method, "seed": seed})
        for seed in seeds
        for method in methods
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", choices=ADAPTER_METHODS, default=list(ADAPTER_METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[2026])
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--num-clients", type=int, choices=(25, 50, 100), default=50)
    p.add_argument("--lora-rank", type=int, default=8,
                   help="Static rank for lora/ffa_lora and the maximum rank for dynamic_ffa_lora.")
    p.add_argument("--rank-init", type=int, default=2)
    p.add_argument("--image-size", type=int, default=ADAPTER_BASE_CONFIG["image-size"])
    p.add_argument("--local-learning-rate", type=float, default=0.01)
    p.add_argument("--partition-method", choices=("iid", "label_shards", "dirichlet"), default="iid")
    p.add_argument("--dirichlet-alpha", type=float, default=0.5)
    p.add_argument("--algorithm", choices=("fedavg", "clipped_fedavg"), default="fedavg")
    p.add_argument("--method", choices=("no_dp", "vanilla_dp", "smpc_dp", "lightdp"),
                   default="no_dp", help="Optional privacy mechanism applied to adapter updates.")
    p.add_argument("--epsilon", type=float, default=6.0)
    p.add_argument("--run-id", help="Optional output prefix. Defaults to the current UTC timestamp.")
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    if args.rank_init > args.lora_rank:
        p.error("--rank-init cannot exceed --lora-rank")
    run_suite(
        planned_runs(args.methods, args.seeds, args.lora_rank),
        project_root=PROJECT_ROOT,
        run_id=args.run_id or utc_run_id(),
        rounds=args.rounds,
        gpu=args.gpu,
        base={
            **ADAPTER_BASE_CONFIG,
            "num-clients": args.num_clients,
            "lora-rank": args.lora_rank,
            "rank-init": args.rank_init,
            "image-size": args.image_size,
            "local-learning-rate": args.local_learning_rate,
            "partition-method": args.partition_method,
            "dirichlet-alpha": args.dirichlet_alpha,
            "training-algorithm": args.algorithm,
            "method": args.method,
            "epsilon": args.epsilon if args.method != "no_dp" else 0.0,
        },
    )


if __name__ == "__main__":
    main()
