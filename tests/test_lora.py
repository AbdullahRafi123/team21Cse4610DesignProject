"""Invariants of the LoRA convolution and the adapter model (no downloads)."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from lightdp_fl.adapters.lora import LoRAConv2d
from lightdp_fl.config import RunConfig
from lightdp_fl.model import build_model


def _layer(train_a: bool = False, seed: int = 7) -> LoRAConv2d:
    torch.manual_seed(0)
    base = nn.Conv2d(6, 5, 3, stride=2, padding=1)
    return LoRAConv2d(base, rank=4, alpha=8.0, seed=seed, name="probe", train_a=train_a)


def test_zero_b_preserves_pretrained_output() -> None:
    layer = _layer()
    x = torch.randn(2, 6, 9, 9)
    torch.testing.assert_close(layer(x), layer.base(x))


def test_lora_update_equals_dense_low_rank_kernel() -> None:
    layer = _layer()
    with torch.no_grad():
        layer.lora_B.normal_()
    x = torch.randn(3, 6, 9, 9)
    merged = F.conv2d(
        x, layer.base.weight + layer.delta_weight(), layer.base.bias,
        stride=layer.base.stride, padding=layer.base.padding,
    )
    torch.testing.assert_close(layer(x), merged, rtol=1e-4, atol=1e-5)


def test_a_is_seeded_and_ffa_freezes_it() -> None:
    first, second = _layer(seed=11), _layer(seed=11)
    torch.testing.assert_close(first.lora_A, second.lora_A)
    assert not first.lora_A.requires_grad and first.lora_B.requires_grad
    assert not any(p.requires_grad for p in first.base.parameters())
    assert not torch.equal(first.lora_A, _layer(seed=12).lora_A)


def test_column_mask_zeroes_frozen_b_gradients() -> None:
    layer = _layer()
    layer.set_trainable_columns([1, 3])
    gradient = torch.ones(5, 4, 1, 1)
    masked = layer.mask_b_gradient(gradient)
    assert masked[:, [0, 2]].abs().sum() == 0
    assert torch.all(masked[:, [1, 3]] == 1)
    per_example = layer.mask_b_gradient(torch.ones(7, 5, 4, 1, 1))
    assert per_example[:, :, 0].abs().sum() == 0


def test_adapter_model_is_identical_across_processes_and_keeps_bn_frozen() -> None:
    cfg = RunConfig(adapter_method="ffa_lora", use_pretrained=False, image_size=64)
    first, second = build_model(cfg), build_model(cfg)
    for (name, a), (_, b) in zip(first.state_dict().items(), second.state_dict().items()):
        torch.testing.assert_close(a, b, msg=name)
    first.train()
    assert not first.layer4.training
    before = first.layer4[0].bn1.running_mean.clone()
    first(torch.zeros(2, 3, 32, 32), torch.randn(2, 256, 4, 4).half())
    torch.testing.assert_close(first.layer4[0].bn1.running_mean, before)


def test_layer3_feature_stage_matches_adapter_model_input() -> None:
    from lightdp_fl.data import make_backbone, public_features

    cfg = RunConfig(adapter_method="ffa_lora", use_pretrained=False, image_size=64)
    backbone = make_backbone(cfg, torch.device("cpu"))
    features = public_features(backbone, torch.rand(2, 3, 32, 32), cfg.image_size, cfg.feature_stage)
    assert features.shape == (2, 256, 4, 4) and features.dtype == torch.float16
    logits = build_model(cfg)(torch.zeros(2, 3, 32, 32), features)
    assert logits.shape == (2, 10)


def test_clipped_fedavg_updates_only_adapter_parameters() -> None:
    from lightdp_fl.adapters import ParameterCodec
    from lightdp_fl.training import train_clipped_fedavg_client

    cfg = RunConfig(adapter_method="dynamic_ffa_lora", use_pretrained=False, image_size=64,
                    num_clients=1, max_colluders=0, max_stragglers=0, batch_size=2,
                    lora_rank=4, local_learning_rate=0.1)
    model = build_model(cfg)
    codec = ParameterCodec(model, cfg)
    from lightdp_fl.adapters import RankPlan
    plan = RankPlan.full(list(codec.adapters), 4)
    for layer in plan.layers.values():
        layer.trainable = [0, 2]
    codec.load_download(model, codec.download(codec.global_arrays(model), plan), plan)
    # Give B nonzero values so A receives a (masked-out) gradient signal.
    with torch.no_grad():
        for module in codec.adapters.values():
            module.lora_B.fill_(0.01)
    frozen_before = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    b_before = {n: m.lora_B.clone() for n, m in codec.adapters.items()}
    train_clipped_fedavg_client(
        model, torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 2, 3]),
        torch.randn(2, 4, 256, 4, 4).half(), cfg, 0, 1, torch.device("cpu"),
    )
    for name, parameter in model.named_parameters():
        if name in frozen_before:
            torch.testing.assert_close(parameter, frozen_before[name], msg=name)
    for name, module in codec.adapters.items():
        torch.testing.assert_close(module.lora_B[:, [1, 3]], b_before[name][:, [1, 3]])
        assert not torch.equal(module.lora_B[:, [0, 2]], b_before[name][:, [0, 2]])
