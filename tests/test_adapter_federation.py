"""In-process federation through the real strategies, codec, and local trainer.

Uses random cached-feature tensors and randomly initialized ResNet weights so
no dataset or weight download is needed.
"""
from __future__ import annotations

import csv

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_manager import SimpleClientManager
from flwr.server.client_proxy import ClientProxy

from lightdp_fl.adapters import ParameterCodec, RankController, RankPlan, RankSettings
from lightdp_fl.config import RunConfig
from lightdp_fl.model import build_model
from lightdp_fl.privacy import calibrate
from lightdp_fl.strategy import PrivateFedAvgStrategy, StandardFedAvgStrategy
from lightdp_fl.training import local_trainer, protect_client_update


class _Proxy(ClientProxy):
    def get_properties(self, *args, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError

    def get_parameters(self, *args, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError

    def fit(self, *args, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError

    def evaluate(self, *args, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError

    def reconnect(self, *args, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError


def _config(tmp_path, adapter: str, method: str = "no_dp", **extra) -> RunConfig:
    cfg = RunConfig(
        num_clients=2, num_server_rounds=4, max_colluders=0, max_stragglers=0,
        method=method, epsilon=6.0 if method != "no_dp" else 0.0,
        adapter_method=adapter, lora_rank=4, rank_init=2, rank_step=2,
        rank_warmup_rounds=1, rank_update_interval=1, rank_energy_threshold=0.5,
        use_pretrained=False, image_size=64, batch_size=4, local_learning_rate=0.05,
        simulate_stragglers=False, output_dir=str(tmp_path), tag=f"t_{adapter}_{method}",
        **extra,
    )
    cfg.validate()
    return cfg


def _server(cfg: RunConfig):
    model = build_model(cfg)
    codec = ParameterCodec(model, cfg)
    controller = None
    if cfg.dynamic_rank:
        controller = RankController(
            list(codec.adapters), codec.a_row_norms(model),
            RankSettings(cfg.lora_rank, cfg.rank_init, cfg.rank_step, cfg.rank_min,
                         cfg.rank_energy_threshold, cfg.rank_freeze_tolerance,
                         cfg.rank_warmup_rounds, cfg.rank_update_interval),
        )
    private = {}
    strategy_class = StandardFedAvgStrategy
    if cfg.method != "no_dp":
        strategy_class = PrivateFedAvgStrategy
        private["calibration"] = calibrate(cfg.epsilon, cfg.delta, cfg.num_server_rounds,
                                           2 * cfg.client_update_clip, cfg.num_clients,
                                           cfg.max_colluders, cfg.max_stragglers)
    strategy = strategy_class(
        cfg, codec.global_arrays(model), codec=codec, rank_controller=controller, **private,
        fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=cfg.num_clients,
        min_available_clients=cfg.num_clients, accept_failures=True,
        on_fit_config_fn=lambda rnd: {"server_round": rnd},
    )
    return strategy, codec


def _run_rounds(cfg: RunConfig, rounds: int):
    strategy, server_codec = _server(cfg)
    manager = SimpleClientManager()
    proxies = [_Proxy(f"c{i}") for i in range(cfg.num_clients)]
    for proxy in proxies:
        manager.register(proxy)
    clients = []
    for partition in range(cfg.num_clients):
        model = build_model(cfg)
        generator = torch.Generator().manual_seed(partition)
        data = (
            torch.rand(8, 3, 32, 32, generator=generator),
            torch.randint(0, 10, (8,), generator=generator),
            torch.randn(2, 8, 256, 4, 4, generator=generator).half(),
        )
        clients.append((model, ParameterCodec(model, cfg), data))
    calibration = None
    if cfg.method != "no_dp":
        calibration = calibrate(cfg.epsilon, cfg.delta, cfg.num_server_rounds,
                                2 * cfg.client_update_clip, cfg.num_clients,
                                cfg.max_colluders, cfg.max_stragglers)

    parameters = strategy.initial_parameters
    observed = []
    for server_round in range(1, rounds + 1):
        instructions = strategy.configure_fit(server_round, parameters, manager)
        by_cid = {proxy.cid: ins for proxy, ins in instructions}
        results = []
        for partition, proxy in enumerate(proxies):
            fit_ins = by_cid[proxy.cid]
            model, codec, (pixels, labels, features) = clients[partition]
            plan_json = fit_ins.config.get("rank_plan")
            plan = RankPlan.from_json(str(plan_json)) if plan_json else None
            codec.load_download(model, parameters_to_ndarrays(fit_ins.parameters), plan)
            initial = codec.upload(model, plan)
            metrics = local_trainer(cfg)(model, pixels, labels, features, cfg, partition,
                                         server_round, torch.device("cpu"))
            upload = codec.upload(model, plan)
            if calibration is not None:
                upload, extra = protect_client_update(initial, upload, cfg, partition,
                                                      server_round, calibration, torch.device("cpu"))
                metrics.update(extra)
            results.append((proxy, FitRes(Status(Code.OK, ""), ndarrays_to_parameters(upload),
                                          len(labels), metrics)))
            observed.append((server_round, plan, upload))
        previous = parameters_to_ndarrays(parameters)
        parameters, _ = strategy.aggregate_fit(server_round, results, [])
        observed.append((server_round, "global", previous, parameters_to_ndarrays(parameters)))
    return strategy, server_codec, observed


@pytest.mark.parametrize("adapter", ["lora", "ffa_lora", "dynamic_ffa_lora"])
def test_adapter_methods_train_and_account_communication(tmp_path, adapter) -> None:
    cfg = _config(tmp_path, adapter)
    strategy, codec, observed = _run_rounds(cfg, rounds=3)
    with (cfg.run_output_dir / "train_rounds.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["round"]) for row in rows] == [1, 2, 3]
    globals_ = [entry for entry in observed if entry[1] == "global"]
    assert any(not np.array_equal(a, b) for a, b in zip(globals_[-1][2], globals_[-1][3]))
    first_upload = int(float(rows[0]["upload_bytes_per_client"]))
    if adapter == "lora":
        assert first_upload == int(rows[0]["download_bytes_per_client"])
    if adapter == "ffa_lora":
        names = codec.global_names
        assert not any(name.endswith("lora_A") for name in names)
    if adapter == "dynamic_ffa_lora":
        # Round 1 sends only rank_init columns of each B.
        _, plan, upload = next(entry for entry in observed if entry[1] != "global")
        for name, array in zip(codec.global_names, upload):
            layer = codec.b_layer(name)
            if layer is not None:
                assert array.shape[1] == len(plan.layers[layer].trainable)
        # Columns outside the allocation stay exactly zero in the global state.
        final = globals_[-1][3]
        plan_now = strategy.rank_controller.plan
        for name, array in zip(codec.global_names, final):
            layer = codec.b_layer(name)
            if layer is not None:
                assert np.all(array[:, plan_now.layers[layer].allocated:] == 0)
        assert (cfg.run_output_dir / "rank_schedule.csv").is_file()
        assert "rank_trainable_total" in rows[0]


def test_dynamic_frozen_columns_are_not_changed_by_aggregation(tmp_path) -> None:
    cfg = _config(tmp_path, "dynamic_ffa_lora")
    strategy, codec, observed = _run_rounds(cfg, rounds=4)
    for server_round in range(1, 5):
        plan = next(entry[1] for entry in observed
                    if entry[0] == server_round and entry[1] != "global")
        _, _, before, after = next(entry for entry in observed
                                   if entry[0] == server_round and entry[1] == "global")
        for name, old, new in zip(codec.global_names, before, after):
            layer = codec.b_layer(name)
            if layer is None:
                continue
            frozen = [i for i in range(old.shape[1]) if i not in plan.layers[layer].trainable]
            np.testing.assert_array_equal(old[:, frozen], new[:, frozen])


def test_dynamic_resume_restores_rank_plan(tmp_path) -> None:
    cfg = _config(tmp_path, "dynamic_ffa_lora")
    strategy, _, _ = _run_rounds(cfg, rounds=2)
    resumed, _ = _server(RunConfig(**{**cfg.snapshot(), "resume": True}))
    assert resumed.resume_round == 2
    assert resumed.rank_controller.plan.to_json() == strategy.rank_controller.plan.to_json()


def test_private_ffa_lora_round(tmp_path) -> None:
    cfg = _config(tmp_path, "ffa_lora", method="lightdp", client_update_clip=0.5)
    strategy, _, _ = _run_rounds(cfg, rounds=1)
    row = strategy.train_history[0]
    assert row["aggregation"] == "uniform_client_mean"
    assert row["active_clients"] == 2


def test_head_only_control_sends_head_and_keeps_b_zero(tmp_path) -> None:
    cfg = _config(tmp_path, "head_only")
    strategy, codec, observed = _run_rounds(cfg, rounds=2)
    assert all(name.startswith("head.") for name in codec.global_names)
    head_params = sum(int(np.prod(a.shape)) for a in codec.global_arrays(build_model(cfg)))
    uploads = [entry[2] for entry in observed if entry[1] != "global"]
    assert all(sum(a.size for a in upload) == head_params for upload in uploads)
    model = build_model(cfg)
    model_codec = ParameterCodec(model, cfg)
    model_codec.load_global(model, observed[-1][3])
    for module in model_codec.adapters.values():
        assert not module.lora_B.requires_grad
        assert float(module.lora_B.abs().sum()) == 0.0
