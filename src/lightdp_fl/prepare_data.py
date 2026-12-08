"""Download CIFAR-10 / ResNet-18 weights and optionally pre-build feature caches.

Examples::

    python -m lightdp_fl.prepare_data                       # hybrid-CNN test features
    python -m lightdp_fl.prepare_data --cache-all           # + every client's features
    python -m lightdp_fl.prepare_data --adapter-features --cache-all --num-clients 10
"""
from __future__ import annotations

import argparse

from .config import RunConfig
from .data import (
    all_pixels_labels,
    load_client_data,
    load_test_data,
    load_validation_data,
    resolve_device,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num-clients", type=int, default=50)
    p.add_argument("--cache-all", action="store_true",
                   help="Build the feature cache for every client (can take several minutes).")
    p.add_argument("--adapter-features", action="store_true",
                   help="Cache ResNet-18 layer3 activations used by the LoRA adapter methods.")
    p.add_argument("--image-size", type=int,
                   help="Backbone input size (default: 224, or 64 with --adapter-features).")
    p.add_argument("--partition-method", choices=("iid", "label_shards", "dirichlet"), default="iid")
    p.add_argument("--dirichlet-alpha", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    collusion_bound = min(10, max(0, args.num_clients // 5))
    cfg = RunConfig(
        num_clients=args.num_clients,
        max_colluders=collusion_bound,
        max_stragglers=collusion_bound,
        device=args.device,
        partition_method=args.partition_method,
        dirichlet_alpha=args.dirichlet_alpha,
        # Any adapter method selects the shared layer3 feature stage.
        adapter_method="ffa_lora" if args.adapter_features else "none",
        image_size=args.image_size or (64 if args.adapter_features else 224),
    )
    cfg.validate()
    device = resolve_device(cfg.device)
    all_pixels_labels(True, cfg)
    all_pixels_labels(False, cfg)
    print("CIFAR-10 downloaded/cached.")
    load_validation_data(cfg, device)
    load_test_data(cfg, device)
    print(f"Validation and test features cached (stage={cfg.feature_stage}, "
          f"image-size={cfg.image_size}).")
    if args.cache_all:
        for pid in range(cfg.num_clients):
            load_client_data(cfg, pid, device)
            print(f"Cached client {pid + 1}/{cfg.num_clients}")
    print("Preparation complete.")


if __name__ == "__main__":
    main()
