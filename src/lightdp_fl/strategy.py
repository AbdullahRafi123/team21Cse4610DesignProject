"""Server strategies: FedAvg bookkeeping, adapter layouts, and private aggregation.

Both strategies keep the *global layout* (see :mod:`lightdp_fl.adapters.codec`)
as Flower's global parameters, so centralized evaluation and checkpoints
always see full-size tensors. Each round they:

1. slice the global state into the round's download layout (``configure_fit``);
2. aggregate client uploads in the upload layout (``aggregate_fit``);
3. merge the aggregate back into the global layout;
4. for Dynamic FFA-LoRA, let the rank controller choose the next round's plan;
5. record training, communication, and rank provenance, then checkpoint.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
from flwr.common import (
    FitIns,
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from .adapters.codec import ParameterCodec, array_bytes
from .adapters.rank import RankController, RankPlan
from .config import RunConfig, comparable_config
from .model import arrays_to_flat, flat_to_arrays
from .privacy import Calibration, aggregate_noise_variance
from .run_tracking import machine_id

CHECKPOINT_SCHEMA_VERSION = 2


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write records whose keys may differ (e.g. after resuming older runs)."""
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv_through(path: Path, through_round: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as history_file:
        return [row for row in csv.DictReader(history_file) if int(row["round"]) <= through_round]


class StandardFedAvgStrategy(FedAvg):
    """Flower FedAvg with adapter layouts, provenance, and resumable state."""

    aggregation_name = "example_weighted_fedavg"

    def __init__(
        self,
        cfg: RunConfig,
        initial_arrays: list[np.ndarray],
        codec: ParameterCodec | None = None,
        rank_controller: RankController | None = None,
        **kwargs: Any,
    ) -> None:
        self.cfg = cfg
        self.codec = codec
        self.rank_controller = rank_controller
        if cfg.dynamic_rank and (codec is None or rank_controller is None):
            raise ValueError("Dynamic FFA-LoRA needs a parameter codec and a rank controller")
        self.out = cfg.run_output_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = cfg.checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.checkpoint_dir / "fedavg_server_checkpoint.pt"
        self.resume_round = 0
        self.round_start_arrays: list[np.ndarray] | None = None
        self.round_plan: RankPlan | None = None
        self.round_download_bytes = 0
        self.round_clients_configured = 0
        self.cumulative_uplink_bytes = 0
        self.cumulative_downlink_bytes = 0
        if cfg.resume:
            initial_arrays = self._restore_checkpoint()
        self.train_history = (
            _read_csv_through(self.out / "train_rounds.csv", self.resume_round) if cfg.resume else []
        )
        self.rank_history = (
            _read_csv_through(self.out / "rank_schedule.csv", self.resume_round) if cfg.resume else []
        )
        super().__init__(initial_parameters=ndarrays_to_parameters(initial_arrays), **kwargs)

    # ------------------------------------------------------------ checkpoint
    def _restore_checkpoint(self) -> list[np.ndarray]:
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("schema_version") not in {1, CHECKPOINT_SCHEMA_VERSION}:
            raise ValueError("Unsupported FedAvg checkpoint schema")
        if checkpoint.get("machine_id") != machine_id():
            raise RuntimeError("FedAvg checkpoints can only be resumed on their originating machine")
        saved_config = checkpoint.get("config")
        if isinstance(saved_config, dict):
            saved, expected = comparable_config(saved_config, self.cfg)
            if saved != expected:
                raise ValueError("FedAvg resume configuration differs from the saved run")
        self.resume_round = int(checkpoint["round"])
        if self.resume_round >= self.cfg.num_server_rounds:
            raise ValueError("FedAvg checkpoint has already reached the configured round count")
        self.cumulative_uplink_bytes = int(checkpoint.get("cumulative_uplink_bytes", 0))
        self.cumulative_downlink_bytes = int(checkpoint.get("cumulative_downlink_bytes", 0))
        if self.rank_controller is not None:
            state = checkpoint.get("rank_controller")
            if state is None:
                raise ValueError("Dynamic FFA-LoRA checkpoint has no rank-controller state")
            self.rank_controller.load_state_dict(state)
        return [tensor.cpu().numpy().copy() for tensor in checkpoint["parameters"]]

    def _save_checkpoint(self, server_round: int, parameters: Parameters) -> None:
        checkpoint = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "machine_id": machine_id(),
            "round": server_round,
            "parameters": [
                torch.from_numpy(array.copy()) for array in parameters_to_ndarrays(parameters)
            ],
            "config": self.cfg.snapshot(),
            "cumulative_uplink_bytes": self.cumulative_uplink_bytes,
            "cumulative_downlink_bytes": self.cumulative_downlink_bytes,
        }
        if self.rank_controller is not None:
            checkpoint["rank_controller"] = self.rank_controller.state_dict()
        with NamedTemporaryFile(dir=self.checkpoint_dir, suffix=".tmp", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            torch.save(checkpoint, temp_path)
            os.replace(temp_path, self.checkpoint_path)
        finally:
            temp_path.unlink(missing_ok=True)

    # --------------------------------------------------------------- layouts
    def _download(self, arrays: list[np.ndarray]) -> list[np.ndarray]:
        return arrays if self.codec is None else self.codec.download(arrays, self.round_plan)

    def _round_start_upload(self) -> list[np.ndarray]:
        assert self.round_start_arrays is not None
        if self.codec is None:
            return self.round_start_arrays
        return self.codec.upload_from_global(self.round_start_arrays, self.round_plan)

    def _merge(self, upload: list[np.ndarray]) -> list[np.ndarray]:
        assert self.round_start_arrays is not None
        if self.codec is None:
            return [np.asarray(array).copy() for array in upload]
        return self.codec.merge_upload(self.round_start_arrays, upload, self.round_plan)

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> list[tuple[ClientProxy, FitIns]]:
        self.round_start_arrays = [array.copy() for array in parameters_to_ndarrays(parameters)]
        self.round_plan = (
            None if self.rank_controller is None
            else RankPlan.from_json(self.rank_controller.plan.to_json())
        )
        download = self._download(self.round_start_arrays)
        self.round_download_bytes = array_bytes(download)
        instructions = super().configure_fit(
            server_round, ndarrays_to_parameters(download), client_manager
        )
        if self.round_plan is not None:
            for _, fit_ins in instructions:
                fit_ins.config["rank_plan"] = self.round_plan.to_json()
        self.round_clients_configured = len(instructions)
        return instructions

    # ----------------------------------------------------------- aggregation
    def _communication_row(self, uploads: list[FitRes]) -> dict[str, Any]:
        upload_bytes = [array_bytes(parameters_to_ndarrays(result.parameters)) for result in uploads]
        uplink = int(sum(upload_bytes))
        downlink = int(self.round_download_bytes * self.round_clients_configured)
        self.cumulative_uplink_bytes += uplink
        self.cumulative_downlink_bytes += downlink
        row: dict[str, Any] = {
            "download_bytes_per_client": self.round_download_bytes,
            "upload_bytes_per_client": float(np.mean(upload_bytes)) if upload_bytes else 0.0,
            "uplink_bytes": uplink,
            "downlink_bytes": downlink,
            "cumulative_uplink_bytes": self.cumulative_uplink_bytes,
            "cumulative_downlink_bytes": self.cumulative_downlink_bytes,
        }
        if self.round_plan is not None:
            row.update(self.round_plan.summary())
        return row

    def _group_norm_row(self, uploads: list[FitRes], include_joint: bool = False) -> dict[str, Any]:
        """Pre-clip client delta norms of the head and adapter groups.

        ``mean_preclip_adapter_sq_share`` is the client mean of
        ``|adapter|^2 / |delta|^2``: the share of the joint clip budget the
        adapter uses when clipping binds. ``include_joint`` adds the joint
        norm and the number of clients above ``client-update-clip`` for runs
        without DP, whose rows do not otherwise carry them. A simulation
        diagnostic (clients report it unprivatized). Empty for the
        non-adapter model, whose train_rounds.csv schema is unchanged.
        """
        if not self.cfg.uses_adapters:
            return {}

        def mean(key: str) -> float:
            values = [float(r.metrics[key]) for r in uploads if key in r.metrics]
            return float(np.mean(values)) if values else 0.0

        shares = [
            float(r.metrics["adapter_update_norm"]) ** 2 / float(r.metrics["update_norm"]) ** 2
            for r in uploads
            if "adapter_update_norm" in r.metrics and float(r.metrics.get("update_norm", 0.0)) > 0.0
        ]
        row: dict[str, Any] = {
            "mean_preclip_head_norm": mean("head_update_norm"),
            "mean_preclip_adapter_norm": mean("adapter_update_norm"),
            "mean_preclip_adapter_sq_share": float(np.mean(shares)) if shares else 0.0,
        }
        if include_joint:
            row["mean_preclip_update_norm"] = mean("update_norm")
            row["clients_over_clip"] = sum(
                int(float(r.metrics.get("update_norm", 0.0)) > self.cfg.client_update_clip)
                for r in uploads
            )
        return row

    def _finish_round(self, global_round: int, merged: list[np.ndarray],
                      row: dict[str, Any], noise_variance: float = 0.0) -> Parameters:
        if self.rank_controller is not None and self.codec is not None:
            b_matrices = self.codec.b_matrices(merged)
            self.rank_controller.update(global_round, b_matrices, noise_variance)
            next_plan = self.rank_controller.plan
            for name, layer in next_plan.layers.items():
                importance = self.rank_controller.importance(name, b_matrices[name])
                signal = self.rank_controller.signal_energy(name, b_matrices[name])
                noise = self.rank_controller.noise_total[name]
                self.rank_history.append({
                    "round": global_round,
                    "layer": name,
                    "rank_policy": self.rank_controller.settings.policy,
                    "aggregate_noise_variance": noise_variance,
                    "allocated_next": layer.allocated,
                    "trainable_next": len(layer.trainable),
                    "trainable_indices_next": " ".join(map(str, layer.trainable)),
                    "importance": " ".join(f"{value:.6g}" for value in importance[:layer.allocated]),
                    "signal_energy": " ".join(f"{value:.6g}" for value in signal[:layer.allocated]),
                    "accumulated_noise_variance": " ".join(
                        f"{value:.6g}" for value in noise[:layer.allocated]
                    ),
                })
            write_csv(self.out / "rank_schedule.csv", self.rank_history)
        self.train_history.append(row)
        write_csv(self.out / "train_rounds.csv", self.train_history)
        parameters = ndarrays_to_parameters(merged)
        self._save_checkpoint(global_round, parameters)
        return parameters

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        global_round = self.resume_round + server_round
        if failures and not self.accept_failures:
            raise RuntimeError(f"FedAvg round {global_round} had client failures")
        if not results:
            raise RuntimeError(f"FedAvg round {global_round} returned no client results")
        averaged, metrics = super().aggregate_fit(server_round, results, failures)
        if averaged is None:
            return None, metrics
        merged = self._merge(parameters_to_ndarrays(averaged))

        successful = [fit_res for _, fit_res in results]
        examples = sum(result.num_examples for result in successful)
        train_times = [float(result.metrics.get("local_seconds", 0.0)) for result in successful]
        weighted_loss = sum(
            float(result.metrics.get("train_loss", 0.0)) * result.num_examples
            for result in successful
        ) / max(examples, 1)
        row: dict[str, Any] = {
            "round": global_round,
            "active_clients": len(successful),
            "examples": examples,
            "training_algorithm": self.cfg.training_algorithm,
            "adapter_method": self.cfg.adapter_method,
            "aggregation": self.aggregation_name,
            "local_epochs": self.cfg.local_epochs,
            "learning_rate": self.cfg.local_learning_rate,
            "weighted_train_loss": weighted_loss,
            "mean_client_local_seconds": float(np.mean(train_times)) if train_times else 0.0,
            "failures": len(failures),
            **self._group_norm_row(successful, include_joint=True),
            **self._communication_row(successful),
        }
        parameters = self._finish_round(global_round, merged, row)
        return parameters, {**metrics, "weighted_train_loss": weighted_loss}


class PrivateFedAvgStrategy(StandardFedAvgStrategy):
    """Apply privacy mechanisms to clipped local-SGD client deltas.

    Private updates are uniformly averaged across participating clients. This
    is intentionally distinct from example-weighted FedAvg because the current
    research mechanisms and calibration assume equal client contribution.
    """

    aggregation_name = "uniform_client_mean"

    def __init__(self, *args: Any, calibration: Calibration | None = None, **kwargs: Any) -> None:
        if calibration is None:
            raise ValueError("Private FedAvg needs the privacy calibration")
        self.calibration = calibration
        super().__init__(*args, **kwargs)

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        global_round = self.resume_round + server_round
        active_results = [
            result for _, result in results if int(result.metrics.get("active", 1)) == 1
        ]
        missing = len(failures) + len(results) - len(active_results)
        if missing > self.cfg.max_stragglers:
            raise RuntimeError(
                f"Private FedAvg round {global_round} observed {missing} missing clients; "
                f"configured privacy bound is {self.cfg.max_stragglers}"
            )
        if not active_results:
            raise RuntimeError(f"Private FedAvg round {global_round} has no client updates")
        if self.round_start_arrays is None:
            raise RuntimeError("Private FedAvg has no saved round-start model parameters")

        device = torch.device("cpu")
        mean_update = torch.stack([
            arrays_to_flat(parameters_to_ndarrays(result.parameters), device)
            for result in active_results
        ]).mean(dim=0)
        base_upload = self._round_start_upload()
        new_upload = flat_to_arrays(arrays_to_flat(base_upload, device) + mean_update, base_upload)
        merged = self._merge(new_upload)

        noise_variance = aggregate_noise_variance(
            self.cfg.method,
            self.calibration,
            len(active_results),
            self.cfg.num_clients,
            self.cfg.max_colluders,
            self.cfg.max_stragglers,
        )
        examples = sum(result.num_examples for result in active_results)
        losses = [float(result.metrics.get("train_loss", 0.0)) for result in active_results]
        update_norms = [float(result.metrics.get("update_norm", 0.0)) for result in active_results]
        train_times = [float(result.metrics.get("local_seconds", 0.0)) for result in active_results]
        row: dict[str, Any] = {
            "round": global_round,
            "active_clients": len(active_results),
            "missing_clients": missing,
            "examples": examples,
            "training_algorithm": self.cfg.training_algorithm,
            "adapter_method": self.cfg.adapter_method,
            "aggregation": self.aggregation_name,
            "privacy_method": self.cfg.method,
            "aggregate_noise_variance": noise_variance,
            "client_update_clip": self.cfg.client_update_clip,
            "mean_preclip_update_norm": float(np.mean(update_norms)) if update_norms else 0.0,
            "clients_clipped": sum(
                int(result.metrics.get("update_clipped", 0)) for result in active_results
            ),
            "clip_groups": self.cfg.clip_groups,
            "head_clip_fraction": (
                self.cfg.head_clip_fraction if self.cfg.clip_groups == "head_adapter" else ""
            ),
            "clients_head_clipped": sum(
                int(result.metrics.get("head_clipped", 0)) for result in active_results
            ),
            "clients_adapter_clipped": sum(
                int(result.metrics.get("adapter_clipped", 0)) for result in active_results
            ),
            **self._group_norm_row(active_results),
            "local_epochs": self.cfg.local_epochs,
            "learning_rate": self.cfg.local_learning_rate,
            "mean_train_loss": float(np.mean(losses)) if losses else 0.0,
            "mean_client_local_seconds": float(np.mean(train_times)) if train_times else 0.0,
            "failures": len(failures),
            **self._communication_row(active_results),
        }
        parameters = self._finish_round(global_round, merged, row, noise_variance)
        return parameters, {
            "active_clients": len(active_results),
            "missing_clients": missing,
            "examples": examples,
        }
