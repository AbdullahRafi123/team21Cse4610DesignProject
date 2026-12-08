"""Shared experiment-suite machinery for the ``scripts/run_*`` entry points.

Scripts declare *which* runs to perform; this module owns the common base
configuration, the choice of Flower federation profile, completion checks,
and result collection.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable, Mapping

from .flower_cli import collect_results, find_flower_cli, run_flower_app, serialize_run_config

def runs_dir(project_root: Path) -> Path:
    return project_root / "results" / "experiments"

# Settings shared by every local-simulation suite; per-run overrides win.
BASE_SIMULATION_CONFIG: dict[str, Any] = {
    "num-clients": 50,
    "max-colluders": 10,
    "max-stragglers": 10,
    "max-records-per-client": 0,
    "client-update-clip": 1.0,
    "simulate-stragglers": True,
    "partition-method": "iid",
    "dirichlet-alpha": 0.5,
    "validation-fraction": 0.1,
    "training-algorithm": "fedavg",
}

# Adapter defaults (see docs/DYNAMIC_FFA_LORA.md and configs/adapters/).
ADAPTER_BASE_CONFIG: dict[str, Any] = {
    "image-size": 64,
    "lora-rank": 8,
    "lora-alpha": 16.0,
}

SUPPORTED_CLIENT_COUNTS = (25, 50, 100)


@dataclass(frozen=True)
class PlannedRun:
    """One Flower run of a suite: a tag suffix and its run-config overrides."""

    name: str
    overrides: Mapping[str, Any] = field(default_factory=dict)


def utc_run_id(microseconds: bool = True) -> str:
    fmt = "%Y%m%dT%H%M%S%fZ" if microseconds else "%Y%m%dT%H%M%SZ"
    return datetime.now(timezone.utc).strftime(fmt)


def simulation_federation(num_clients: int, gpu: bool, gpu_fraction: str = "1.0") -> str:
    """Return the ``pyproject.toml`` federation profile for a client count."""
    if num_clients not in SUPPORTED_CLIENT_COUNTS:
        raise ValueError(
            f"No simulation profile for {num_clients} clients; add one to pyproject.toml "
            f"(supported: {SUPPORTED_CLIENT_COUNTS})"
        )
    if not gpu:
        if gpu_fraction != "1.0":
            raise ValueError("A GPU fraction requires the GPU profile")
        return "local-simulation-suite" if num_clients == 50 else f"local-simulation-suite-{num_clients}"
    if num_clients == 50:
        return {
            "1.0": "local-simulation-gpu",
            "0.5": "local-simulation-gpu-half",
            "0.25": "local-simulation-gpu-quarter",
        }[gpu_fraction]
    if gpu_fraction != "1.0":
        raise ValueError("Fractional GPU profiles exist only for 50 clients")
    return f"local-simulation-gpu-{num_clients}"


def verify_completed_run(tag: str, rounds: int, project_root: Path) -> Path:
    """Reject Flower's zero-exit startup errors and incomplete runs."""
    run_dirs = list(runs_dir(project_root).glob(f"*/{tag}"))
    if len(run_dirs) != 1:
        raise RuntimeError(
            f"Expected one machine-partitioned output directory for {tag}, found {len(run_dirs)}"
        )
    run_dir = run_dirs[0]
    required = ("run_config.json", "history.csv", "train_rounds.csv", "training.log",
                "final_metrics.json")
    if not all((run_dir / name).is_file() for name in required):
        raise RuntimeError(
            f"Flower returned without creating all required run records under {run_dir}; "
            "missing train_rounds.csv means no client aggregation was recorded"
        )
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as history_file:
        completed_rounds = [int(row["round"]) for row in csv.DictReader(history_file)]
    with (run_dir / "train_rounds.csv").open(newline="", encoding="utf-8") as train_file:
        train_rows = list(csv.DictReader(train_file))
    final_metrics = json.loads((run_dir / "final_metrics.json").read_text(encoding="utf-8"))
    machine = config.get("machine_id")
    if (
        config.get("tag") != tag
        or config.get("num_server_rounds") != rounds
        or not machine
        or machine != run_dir.parent.name
    ):
        raise RuntimeError(f"Run configuration does not match the requested run in {run_dir}")
    if completed_rounds != list(range(rounds + 1)):
        last_round = completed_rounds[-1] if completed_rounds else "none"
        raise RuntimeError(
            f"Run {tag} stopped before all rounds completed: last logged round={last_round}, "
            f"expected={rounds}"
        )
    if len(train_rows) != rounds:
        raise RuntimeError(
            f"Run {tag} recorded {len(train_rows)} successful aggregation rounds; expected {rounds}"
        )
    if final_metrics.get("round") != rounds or final_metrics.get("test_evaluations") != 1:
        raise RuntimeError(f"Run {tag} is missing its single final test evaluation")
    failures = sum(int(row["failures"]) for row in train_rows)
    active_clients = min(int(row["active_clients"]) for row in train_rows)
    if failures or active_clients <= 0:
        raise RuntimeError(
            f"Run {tag} contains failed client updates (failures={failures}, "
            f"minimum active clients per round={active_clients})"
        )
    return run_dir


def run_suite(
    runs: Iterable[PlannedRun],
    *,
    project_root: Path,
    run_id: str,
    rounds: int,
    gpu: bool,
    gpu_fraction: str = "1.0",
    base: Mapping[str, Any] | None = None,
) -> list[str]:
    """Run each planned experiment sequentially, verify it, then collect results.

    Stops at the first failure so an incomplete suite is never summarized as
    if it were complete. Returns the completed tags.
    """
    planned = list(runs)
    flower_cli = find_flower_cli()
    completed: list[str] = []
    for index, run in enumerate(planned, start=1):
        values = {
            **BASE_SIMULATION_CONFIG,
            **(base or {}),
            **run.overrides,
            "tag": f"{run_id}_{run.name}",
            "num-server-rounds": rounds,
            "device": "cuda" if gpu else "auto",
        }
        tag = str(values["tag"])
        federation = simulation_federation(int(values["num-clients"]), gpu, gpu_fraction)
        started = time.monotonic()
        print(
            f"\nRUN {index}/{len(planned)} START: tag={tag}, federation={federation}, "
            f"rounds={rounds}",
            flush=True,
        )
        # Avoid CLI federation overrides: Flower replaces the full nested
        # `options` table, which would drop backend GPU reservations.
        try:
            run_flower_app(
                federation, run_config=serialize_run_config(values),
                cwd=project_root, cli=flower_cli,
            )
            verify_completed_run(tag, rounds, project_root)
        except subprocess.CalledProcessError as exc:
            print(f"RUN {index}/{len(planned)} FAILED after {time.monotonic() - started:.1f}s "
                  f"(exit={exc.returncode}); stopping suite.", flush=True)
            raise
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"RUN {index}/{len(planned)} FAILED validation after "
                  f"{time.monotonic() - started:.1f}s: {exc}", flush=True)
            raise
        completed.append(tag)
        print(f"RUN {index}/{len(planned)} COMPLETE in {time.monotonic() - started:.1f}s: {tag}",
              flush=True)
    print("Collecting results for completed runs...", flush=True)
    collect_results(cwd=project_root)
    return completed
