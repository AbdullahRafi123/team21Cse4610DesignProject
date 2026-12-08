"""What each federated method communicates, and how it is merged.

Three layouts of the communicated parameters are used:

global layout
    Fixed list of full-size tensors held by the server, checkpointed, and
    passed to centralized evaluation. Frozen pretrained weights are never part
    of it.
download layout
    What the server sends to a client in a round. For Dynamic FFA-LoRA each
    ``B`` is cut to its allocated columns; otherwise it equals the global
    layout.
upload layout
    What a client returns. For Dynamic FFA-LoRA each ``B`` is cut to the
    round's trainable columns; otherwise it equals the global layout.

=================  =====================  =====================
Method             global/download        upload
=================  =====================  =====================
none (hybrid CNN)  all model parameters   all model parameters
head_only          head                   head
lora               head + A + B           head + A + B
ffa_lora           head + B               head + B
dynamic_ffa_lora   head + B[:, :alloc]    head + B[:, trainable]
=================  =====================  =====================

``A`` is regenerated from ``adapter-seed`` (by default the run seed) for the
FFA variants and never sent.
``head_only`` is the control for every adapter method: the same frozen
backbone and LoRA layers, but ``B`` stays at its zero initialization, so the
model is a linear probe on frozen ``layer4`` features.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from torch import nn

from ..config import RunConfig
from .lora import LoRAConv2d, lora_modules
from .rank import RankPlan


class ParameterCodec:
    """Translate between a model and the arrays exchanged through Flower."""

    def __init__(self, model: nn.Module, cfg: RunConfig) -> None:
        self.cfg = cfg
        self.adapters: dict[str, LoRAConv2d] = lora_modules(model)
        parameters = dict(model.named_parameters())
        if not cfg.uses_adapters:
            self.global_names = list(parameters)
        else:
            if not self.adapters:
                raise ValueError("adapter-method requires a model with LoRA layers")
            train_a = cfg.adapter_method == "lora"
            names = [name for name in parameters if name.startswith("head.")]
            for module_name in self.adapters if cfg.adapter_method != "head_only" else ():
                if train_a:
                    names.append(f"{module_name}.lora_A")
                names.append(f"{module_name}.lora_B")
            self.global_names = names
        missing = [name for name in self.global_names if name not in parameters]
        if missing:
            raise ValueError(f"Model is missing communicated parameters: {missing}")
        self._b_names = {f"{name}.lora_B": name for name in self.adapters}
        self.configure_trainable(model)

    # ------------------------------------------------------------------ setup
    def configure_trainable(self, model: nn.Module) -> None:
        """Make exactly the communicated parameters trainable."""
        communicated = set(self.global_names)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in communicated)

    @property
    def dynamic(self) -> bool:
        return self.cfg.dynamic_rank

    def b_layer(self, parameter_name: str) -> str | None:
        """Return the adapter layer name if ``parameter_name`` is a B matrix."""
        return self._b_names.get(parameter_name) if self.dynamic else None

    # ------------------------------------------------------------ global state
    def global_arrays(self, model: nn.Module) -> list[np.ndarray]:
        parameters = dict(model.named_parameters())
        return [parameters[name].detach().cpu().numpy().copy() for name in self.global_names]

    def load_global(self, model: nn.Module, arrays: Iterable[np.ndarray]) -> None:
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, array in zip(self.global_names, arrays, strict=True):
                target = parameters[name]
                target.copy_(torch.as_tensor(array, device=target.device, dtype=target.dtype))

    def b_matrices(self, global_arrays: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Return each adapter's B as an ``out x R`` matrix from global arrays."""
        result = {}
        for name, array in zip(self.global_names, global_arrays, strict=True):
            layer = self._b_names.get(name)
            if layer is not None:
                result[layer] = array.reshape(array.shape[0], array.shape[1])
        return result

    def a_row_norms(self, model: nn.Module) -> dict[str, np.ndarray]:
        return {
            name: module.lora_A.detach().reshape(module.rank, -1).norm(dim=1).cpu().numpy()
            for name, module in self.adapters.items()
        }

    # ------------------------------------------------------------- per round
    def download(self, global_arrays: list[np.ndarray], plan: RankPlan | None) -> list[np.ndarray]:
        if not self.dynamic:
            return [array.copy() for array in global_arrays]
        plan = _require(plan)
        out = []
        for name, array in zip(self.global_names, global_arrays, strict=True):
            layer = self.b_layer(name)
            out.append(
                array.copy() if layer is None
                else np.ascontiguousarray(array[:, :plan.layers[layer].allocated])
            )
        return out

    def load_download(self, model: nn.Module, arrays: list[np.ndarray],
                      plan: RankPlan | None) -> None:
        """Load a round's download into a client model and set gradient masks."""
        if not self.dynamic:
            self.load_global(model, arrays)
            return
        plan = _require(plan)
        full = []
        parameters = dict(model.named_parameters())
        for name, array in zip(self.global_names, arrays, strict=True):
            layer = self.b_layer(name)
            if layer is None:
                full.append(array)
                continue
            expanded = np.zeros(tuple(parameters[name].shape), dtype=array.dtype)
            expanded[:, :array.shape[1]] = array
            full.append(expanded)
        self.load_global(model, full)
        for layer, module in self.adapters.items():
            module.set_trainable_columns(plan.layers[layer].trainable)

    def upload(self, model: nn.Module, plan: RankPlan | None) -> list[np.ndarray]:
        return self.upload_from_global(self.global_arrays(model), plan)

    def upload_from_global(self, global_arrays: list[np.ndarray],
                           plan: RankPlan | None) -> list[np.ndarray]:
        if not self.dynamic:
            return [array.copy() for array in global_arrays]
        plan = _require(plan)
        out = []
        for name, array in zip(self.global_names, global_arrays, strict=True):
            layer = self.b_layer(name)
            out.append(
                array.copy() if layer is None
                else np.ascontiguousarray(array[:, plan.layers[layer].trainable])
            )
        return out

    def merge_upload(self, global_arrays: list[np.ndarray], upload: list[np.ndarray],
                     plan: RankPlan | None) -> list[np.ndarray]:
        """Write aggregated upload-layout arrays back into the global layout."""
        if not self.dynamic:
            return [np.asarray(array).copy() for array in upload]
        plan = _require(plan)
        merged = []
        for name, current, update in zip(self.global_names, global_arrays, upload, strict=True):
            layer = self.b_layer(name)
            if layer is None:
                merged.append(np.asarray(update).copy())
                continue
            result = current.copy()
            result[:, plan.layers[layer].trainable] = update
            merged.append(result)
        return merged

    # --------------------------------------------------------------- metadata
    def describe(self, model: nn.Module) -> dict[str, object]:
        parameters = dict(model.named_parameters())
        total = sum(p.numel() for p in parameters.values())
        communicated = sum(parameters[name].numel() for name in self.global_names)
        return {
            "adapter_method": self.cfg.adapter_method,
            "total_parameters": int(total),
            "global_state_parameters": int(communicated),
            "communicated_tensors": list(self.global_names),
            "adapter_layers": list(self.adapters),
            "lora_rank": self.cfg.lora_rank if self.cfg.uses_adapters else None,
            "lora_alpha": self.cfg.lora_alpha if self.cfg.uses_adapters else None,
            "lora_A": (
                None if not self.cfg.uses_adapters
                else "unused: B fixed at zero (head-only control)"
                if self.cfg.adapter_method == "head_only"
                else "trained and communicated" if self.cfg.adapter_method == "lora"
                else "frozen; regenerated from seed, never communicated"
            ),
        }


def apply_gradient_masks(model: nn.Module) -> None:
    """Zero gradients of frozen B columns after ``loss.backward()``."""
    for module in lora_modules(model).values():
        if module.lora_B.grad is not None:
            module.lora_B.grad.copy_(module.mask_b_gradient(module.lora_B.grad))


def mask_per_example_gradients(model: nn.Module, grads: dict[str, torch.Tensor]) -> None:
    """Apply B-column masks to per-example gradients (leading batch axis)."""
    for module_name, module in lora_modules(model).items():
        key = f"{module_name}.lora_B"
        if key in grads:
            grads[key] = module.mask_b_gradient(grads[key])


def array_bytes(arrays: Iterable[np.ndarray]) -> int:
    return int(sum(np.asarray(array).nbytes for array in arrays))


def _require(plan: RankPlan | None) -> RankPlan:
    if plan is None:
        raise ValueError("Dynamic FFA-LoRA requires a rank plan for every round")
    return plan
