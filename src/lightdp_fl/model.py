"""Model definitions, the model factory, and flat-vector helpers."""
from __future__ import annotations
from typing import Iterable, Sequence
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .config import RunConfig


class HybridClassifier(nn.Module):
    """Source notebook model: trainable CNN branch + classifier over frozen ResNet features."""
    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(), nn.Linear(128, 64), nn.SiLU(),
        )
        self.head = nn.Linear(512 + 64, 10)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, pixels: torch.Tensor, public: torch.Tensor) -> torch.Tensor:
        learned = self.branch((pixels - 0.5) / 0.5)
        learned = F.normalize(learned, dim=-1)
        return self.head(torch.cat([public, learned], dim=-1))


def build_model(cfg: RunConfig) -> nn.Module:
    """Construct the model selected by ``adapter-method`` on the CPU.

    ``none`` keeps the original hybrid CNN (comparable with earlier runs);
    every adapter method uses the LoRA-adapted ResNet-18 layer4 model.
    Construction is seeded so server and clients build identical models.
    """
    if not cfg.uses_adapters:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            return HybridClassifier()
    from .adapters.resnet import ResNetAdapterClassifier

    return ResNetAdapterClassifier(
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        seed=cfg.seed,
        adapter_seed=cfg.effective_adapter_seed,
        train_a=cfg.adapter_method == "lora",
        use_pretrained=cfg.use_pretrained,
    )


def model_description(cfg: RunConfig) -> dict[str, object]:
    """Human-readable model definition recorded in ``run_config.json``."""
    if not cfg.uses_adapters:
        return {
            "name": "HybridClassifier",
            "trainable_parameters": "CNN branch and classifier head",
            "backbone_frozen": True,
            "backbone_features": "ResNet-18 global-pooled features (cached)",
        }
    return {
        "name": "ResNetAdapterClassifier",
        "trainable_parameters": (
            "linear head only (LoRA B fixed at zero; control)"
            if cfg.adapter_method == "head_only"
            else "LoRA adapters on ResNet-18 layer4 convolutions and a linear head"
        ),
        "backbone_frozen": True,
        "backbone_features": "ResNet-18 layer3 activations (cached)",
        "batchnorm": "layer4 BatchNorm frozen with pretrained statistics",
    }


def parameter_names_shapes_sizes(
    model: nn.Module,
) -> tuple[list[str], list[tuple[int, ...]], list[int]]:
    names = [name for name, _ in model.named_parameters()]
    shapes = [tuple(p.shape) for p in model.parameters()]
    sizes = [p.numel() for p in model.parameters()]
    return names, shapes, sizes


def get_parameters(model: nn.Module) -> list[np.ndarray]:
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def set_parameters(model: nn.Module, arrays: Iterable[np.ndarray]) -> None:
    with torch.no_grad():
        for p, arr in zip(model.parameters(), arrays, strict=True):
            p.copy_(torch.as_tensor(arr, device=p.device, dtype=p.dtype))


def arrays_to_flat(arrays: Iterable[np.ndarray], device: torch.device) -> torch.Tensor:
    return torch.cat([torch.as_tensor(a, device=device, dtype=torch.float32).reshape(-1) for a in arrays])


def flat_to_arrays(vector: torch.Tensor, like: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Split a flat vector into arrays shaped like ``like`` (inverse of arrays_to_flat)."""
    result: list[np.ndarray] = []
    offset = 0
    for reference in like:
        n = int(np.prod(reference.shape))
        result.append(
            vector[offset:offset + n].reshape(reference.shape).detach().cpu().numpy().copy()
        )
        offset += n
    if offset != vector.numel():
        raise ValueError("Flat vector size does not match the reference arrays")
    return result
