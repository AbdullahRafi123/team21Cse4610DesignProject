"""ResNet-18 layer4 with LoRA adapters over cached frozen layer3 activations.

Split of the pretrained network::

    pixels -> [conv1 .. layer3]  frozen, computed once and cached on disk
           -> [layer4]           frozen weights + LoRA on all 5 convolutions
           -> avgpool -> head    head is a new, fully trained Linear(512, 10)

Caching the layer3 boundary keeps the project's existing feature-cache design
(each client pays the expensive backbone forward pass once) while leaving a
pretrained stage for the adapters to modify. BatchNorm layers in layer4 stay in
inference mode with their pretrained statistics, so no client-specific running
statistics are created and nothing but the adapters and head can drift.
"""
from __future__ import annotations

import copy

import torch
from torch import nn
from torchvision import models

from .lora import LoRAConv2d, lora_modules


def _resnet18(use_pretrained: bool) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None
    try:
        return models.resnet18(weights=weights)
    except Exception as exc:
        if use_pretrained:
            raise RuntimeError(
                "Could not load/download pretrained ResNet-18 weights. Connect to the "
                "internet once or pre-populate the PyTorch cache."
            ) from exc
        raise


class ResNetAdapterClassifier(nn.Module):
    """LoRA-adapted ResNet-18 layer4 and a linear classification head.

    ``seed`` fixes the head (and any random-initialization fallback).
    ``adapter_seed`` fixes only the LoRA ``A`` draw; ``None`` reuses ``seed``,
    which reproduces models built before the key existed.
    """

    def __init__(
        self,
        *,
        rank: int,
        alpha: float,
        seed: int,
        train_a: bool,
        adapter_seed: int | None = None,
        use_pretrained: bool = True,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        # Seed the CPU RNG so random-initialization fallbacks (use_pretrained
        # = false) and the head are identical on every process.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            resnet = _resnet18(use_pretrained)
            self.layer4 = copy.deepcopy(resnet.layer4)
            self.head = nn.Linear(512, num_classes)
        del resnet
        a_seed = seed if adapter_seed is None else adapter_seed
        for parameter in self.layer4.parameters():
            parameter.requires_grad_(False)
        for block_name, block in self.layer4.named_children():
            for conv_name in ("conv1", "conv2"):
                conv = getattr(block, conv_name)
                setattr(block, conv_name, LoRAConv2d(
                    conv, rank, alpha, seed=a_seed,
                    name=f"layer4.{block_name}.{conv_name}", train_a=train_a,
                ))
            if block.downsample is not None:
                block.downsample[0] = LoRAConv2d(
                    block.downsample[0], rank, alpha, seed=a_seed,
                    name=f"layer4.{block_name}.downsample.0", train_a=train_a,
                )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def train(self, mode: bool = True) -> "ResNetAdapterClassifier":
        super().train(mode)
        # Frozen BatchNorm: always use the pretrained running statistics.
        self.layer4.eval()
        return self

    def forward(self, pixels: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        del pixels  # the frozen stem's output is supplied as cached features
        hidden = self.layer4(features.float())
        return self.head(self.pool(hidden).flatten(1))

    def adapters(self) -> dict[str, LoRAConv2d]:
        return lora_modules(self)
