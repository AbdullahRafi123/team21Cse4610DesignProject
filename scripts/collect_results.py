from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "results" / "experiments"
SUMMARY_DIR = PROJECT_ROOT / "results" / "summary"


def main() -> None:
    rows: list[dict] = []
    histories: list[pd.DataFrame] = []
    train_rounds: list[pd.DataFrame] = []

    for config_path in sorted(RUNS_DIR.rglob("run_config.json")):
        folder = config_path.parent
        history_path = folder / "history.csv"
        if not history_path.is_file():
            continue

        history = pd.read_csv(history_path)
        if history.empty:
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        run_key = folder.relative_to(RUNS_DIR).as_posix()
        history["run"] = run_key
        histories.append(history)

        train_path = folder / "train_rounds.csv"
        if train_path.is_file():
            train = pd.read_csv(train_path)
            train["run"] = run_key
            train_rounds.append(train)

        last = history.iloc[-1].to_dict()
        if train_path.is_file() and "cumulative_uplink_bytes" in train.columns:
            last["total_uplink_bytes"] = int(train["cumulative_uplink_bytes"].iloc[-1])
            last["total_downlink_bytes"] = int(train["cumulative_downlink_bytes"].iloc[-1])
        if "val_accuracy" in history.columns:
            best = history.loc[history["val_accuracy"].idxmax()]
            last["best_val_accuracy"] = float(best["val_accuracy"])
            last["best_val_round"] = int(best["round"])
        final_metrics_path = folder / "final_metrics.json"
        final_metrics = (
            json.loads(final_metrics_path.read_text(encoding="utf-8"))
            if final_metrics_path.is_file()
            else {}
        )
        last.update(
            {
                "run": run_key,
                "tag": config.get("tag", folder.name),
                "run_id": config.get("run_id"),
                "run_number": config.get("run_number"),
                "machine_id": config.get("machine_id"),
                "hostname": config.get("hostname"),
                "method": config["method"],
                "training_algorithm": config.get("training_algorithm", "legacy_unknown"),
                "partition_method": config.get("partition_method", "legacy_unknown"),
                "client_data_mode": config.get("client_data_mode", "legacy_unknown"),
                "dirichlet_alpha": config.get("dirichlet_alpha"),
                "validation_fraction": config.get("validation_fraction"),
                "local_epochs": config.get("local_epochs"),
                "batch_size": config.get("batch_size"),
                "local_learning_rate": config.get("local_learning_rate"),
                "epsilon_target": config.get("epsilon"),
                "num_clients": config["num_clients"],
                "max_colluders": config["max_colluders"],
                "max_stragglers": config["max_stragglers"],
                "clip": config["clip"],
                "client_update_clip": config.get("client_update_clip"),
                "privacy_calibration": config.get("privacy_calibration"),
                # Legacy records used `learning_rate`; current ones `local_learning_rate`.
                "learning_rate": config.get("learning_rate", config.get("local_learning_rate")),
                "adapter_method": config.get("adapter_method", "none"),
                "lora_rank": config.get("lora_rank") if config.get("adapter_method", "none") != "none" else None,
                "seed": config.get("seed"),
                "started_at_utc": config.get("started_at_utc"),
                **final_metrics,
            }
        )
        rows.append(last)

    if not rows:
        print(f"No completed runs found under {RUNS_DIR}")
        return

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    final = pd.DataFrame(rows).sort_values("run")
    all_history = pd.concat(histories, ignore_index=True)
    final.to_csv(SUMMARY_DIR / "all_runs.csv", index=False)
    all_history.to_csv(SUMMARY_DIR / "training_history.csv", index=False)
    if train_rounds:
        pd.concat(train_rounds, ignore_index=True).to_csv(
            SUMMARY_DIR / "training_rounds.csv", index=False
        )

    main_runs = final[final["tag"].str.contains("(?:FedAvg|No_DP|Vanilla_local_noise_adding_eps|SMPC(?:_D|\\+D)P_eps|LightDP_eps)", regex=True)]
    if not main_runs.empty:
        figure, axis = plt.subplots(figsize=(11, 6))
        for _, run in main_runs.iterrows():
            values = all_history[all_history["run"] == run["run"]]
            metric = "val_accuracy" if "val_accuracy" in values else "accuracy"
            axis.plot(values["round"], values[metric], marker="o", label=run["tag"])
        axis.set_xlabel("Communication round")
        axis.set_ylabel("Recorded evaluation accuracy (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
        figure.tight_layout()
        figure.savefig(SUMMARY_DIR / "main_accuracy.png", dpi=180)
        plt.close(figure)

    plot_adapter_comparison(final, all_history, train_rounds)
    print(f"Wrote summaries to {SUMMARY_DIR}")


def plot_adapter_comparison(
    final: pd.DataFrame, all_history: pd.DataFrame, train_rounds: list[pd.DataFrame]
) -> None:
    """Validation accuracy against rounds and against cumulative uplink traffic.

    These are the convergence-speed and communication-cost views used to
    compare LoRA, FFA-LoRA, and Dynamic FFA-LoRA. Only adapter runs with
    communication accounting are plotted.
    """
    adapter_runs = final[final["adapter_method"].fillna("none") != "none"]
    if adapter_runs.empty or not train_rounds:
        return
    rounds = pd.concat(train_rounds, ignore_index=True)
    if "cumulative_uplink_bytes" not in rounds.columns:
        return
    figure, (by_round, by_bytes) = plt.subplots(1, 2, figsize=(13, 5))
    for _, run in adapter_runs.iterrows():
        history = all_history[all_history["run"] == run["run"]]
        traffic = rounds[rounds["run"] == run["run"]][["round", "cumulative_uplink_bytes"]]
        joined = history.merge(traffic, on="round", how="inner")
        label = f"{run['adapter_method']} (seed {run.get('seed')})"
        by_round.plot(history["round"], history["val_accuracy"], marker=".", label=label)
        by_bytes.plot(joined["cumulative_uplink_bytes"] / 1e6, joined["val_accuracy"],
                      marker=".", label=label)
    by_round.set_xlabel("Communication round")
    by_bytes.set_xlabel("Cumulative client-to-server payload (MB, float32 arrays)")
    for axis in (by_round, by_bytes):
        axis.set_ylabel("Validation accuracy (%)")
        axis.grid(alpha=0.25)
    by_round.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(SUMMARY_DIR / "adapter_accuracy_vs_rounds_and_uplink.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
