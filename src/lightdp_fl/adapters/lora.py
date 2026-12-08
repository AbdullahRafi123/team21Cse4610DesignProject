"""Low-rank adapters for frozen convolution layers.

A LoRA-adapted convolution computes ``W x + s * B (A x)`` where ``W`` is the
frozen pretrained kernel, ``A`` has shape ``(r, C_in, k, k)``, ``B`` has shape
``(C_out, r, 1, 1)`` and ``s = alpha / r`` (Hu et al., 2022). Viewed as
matrices this is the update ``ΔW = s · B · A`` over the flattened kernel.

Three training regimes are supported:

``lora``
    ``A`` and ``B`` are both trained and both communicated.
``ffa_lora``
    ``A`` stays frozen at its seeded random initialization and only ``B`` is
    trained and communicated (Sun et al., ICLR 2024). Because ``A`` is a
    deterministic function of the adapter seed (``adapter-seed``, by default
    the run seed) and the layer name, it never has to
    be transmitted.
``dynamic_ffa_lora``
    As ``ffa_lora``, but a per-component gradient mask selects which columns of
    ``B`` are trainable in the current round (see :mod:`.rank`).
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from ..privacy import stable_seed


class LoRAConv2d(nn.Module):
    """A frozen ``nn.Conv2d`` plus a rank-``r`` additive update."""

    def __init__(
        self,
        base: nn.Conv2d,
        rank: int,
        alpha: float,
        *,
        seed: int,
        name: str,
        train_a: bool,
    ) -> None:
        super().__init__()
        if base.groups != 1:
            raise ValueError("LoRAConv2d supports ungrouped convolutions only")
        if rank <= 0:
            raise ValueError("LoRA rank must be > 0")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        kernel = base.kernel_size
        generator = torch.Generator(device="cpu").manual_seed(
            stable_seed(seed, "lora-A", name)
        )
        lora_a = torch.empty(rank, base.in_channels, *kernel)
        # kaiming_uniform_(a=sqrt(5)) as in the reference LoRA code reduces to
        # U(-1/sqrt(fan_in), 1/sqrt(fan_in)). A CPU generator keyed by the run
        # seed and layer name makes every process build the same A.
        fan_in = base.in_channels * kernel[0] * kernel[1]
        bound = 1.0 / math.sqrt(fan_in)
        lora_a.uniform_(-bound, bound, generator=generator)
        self.lora_A = nn.Parameter(lora_a, requires_grad=train_a)
        self.lora_B = nn.Parameter(torch.zeros(base.out_channels, rank, 1, 1))
        # 1 = column of B is trainable this round. Kept as a buffer so it moves
        # with the module, but excluded from the state dict exchange.
        self.register_buffer("b_column_mask", torch.ones(rank), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base(x)
        projected = F.conv2d(
            x,
            self.lora_A,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
        )
        return base + self.scaling * F.conv2d(projected, self.lora_B)

    def delta_weight(self) -> torch.Tensor:
        """Return the dense kernel update ``s · B · A`` (for tests and analysis)."""
        a = self.lora_A.reshape(self.rank, -1)
        b = self.lora_B.reshape(self.base.out_channels, self.rank)
        return (self.scaling * b @ a).reshape_as(self.base.weight)

    def component_importance(self) -> torch.Tensor:
        """Return ``||b_i|| * ||a_i||`` for each rank-one component ``i``.

        For a rank-one term ``b_i a_i^T`` this is exactly its Frobenius norm,
        i.e. its contribution to ``ΔW`` before scaling.
        """
        a = self.lora_A.detach().reshape(self.rank, -1)
        b = self.lora_B.detach().reshape(self.base.out_channels, self.rank)
        return b.norm(dim=0) * a.norm(dim=1)

    def set_trainable_columns(self, columns: list[int] | None) -> None:
        """Restrict training to the listed B columns (``None`` = all)."""
        mask = torch.zeros(self.rank, device=self.b_column_mask.device)
        if columns is None:
            mask.fill_(1.0)
        else:
            mask[list(columns)] = 1.0
        self.b_column_mask.copy_(mask)

    def mask_b_gradient(self, gradient: torch.Tensor) -> torch.Tensor:
        """Zero the gradient of frozen B columns; supports a leading batch dim."""
        shape = [1] * gradient.ndim
        shape[-3] = self.rank
        return gradient * self.b_column_mask.reshape(shape)


def lora_modules(model: nn.Module) -> dict[str, LoRAConv2d]:
    """Return LoRA layers keyed by their module path, in registration order."""
    return {
        name: module for name, module in model.named_modules()
        if isinstance(module, LoRAConv2d)
    }
