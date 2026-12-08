"""Client-side local training and centralized evaluation.

The local loops are model-agnostic: any model with ``forward(pixels, features)``
works. Only parameters with ``requires_grad=True`` are optimized, so frozen
backbones and frozen LoRA ``A`` matrices are never updated. For Dynamic
FFA-LoRA, gradients of frozen ``B`` columns are masked to zero.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .adapters.codec import apply_gradient_masks, mask_per_example_gradients
from .config import RunConfig
from .model import arrays_to_flat, flat_to_arrays
from .privacy import Calibration, add_private_noise, active_client_ids

ProgressCallback = Callable[[int, int], None]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def trainable_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def local_batches(
    pixels: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor,
    cfg: RunConfig,
    partition_id: int,
    server_round: int,
    device: torch.device,
) -> Iterator[Batch]:
    """Yield seeded, horizontally flipped local minibatches for every epoch.

    ``features`` holds two cached views (unflipped, flipped); the view matching
    each example's flip is selected so pixels and features stay consistent.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed + partition_id * 1_000_003 + server_round * 9_176)
    for _ in range(cfg.local_epochs):
        order = torch.randperm(len(labels), generator=generator)
        for start in range(0, len(order), cfg.batch_size):
            ids = order[start:start + cfg.batch_size]
            x = pixels[ids].to(device)
            y = labels[ids].to(device)
            flips = torch.rand(len(ids), generator=generator) < 0.5
            x = torch.where(flips.to(device)[:, None, None, None], x.flip(-1), x)
            feat = features[flips.long(), ids].to(device)
            yield x, feat, y


def _parameter_groups(parameters: dict[str, nn.Parameter], cfg: RunConfig) -> list[Any]:
    """SGD parameter groups: one group, or the head at ``head-lr-multiplier`` x lr.

    The default multiplier 1.0 keeps the original single group (identical
    optimizer state and arithmetic).
    """
    if cfg.head_lr_multiplier == 1.0:
        return list(parameters.values())
    head = [p for name, p in parameters.items() if name.startswith("head.")]
    rest = [p for name, p in parameters.items() if not name.startswith("head.")]
    if not head:
        raise ValueError("head-lr-multiplier needs a model with 'head.' parameters")
    groups: list[dict[str, Any]] = [
        {"params": head, "lr": cfg.local_learning_rate * cfg.head_lr_multiplier}
    ]
    if rest:
        groups.append({"params": rest})
    return groups


def _run_local_loop(
    model: nn.Module,
    pixels: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor,
    cfg: RunConfig,
    partition_id: int,
    server_round: int,
    device: torch.device,
    step: Callable[[torch.optim.Optimizer, Batch], torch.Tensor],
    progress_callback: ProgressCallback | None,
) -> dict[str, float]:
    started = time.monotonic()
    model.train()
    optimizer = torch.optim.SGD(
        _parameter_groups(trainable_parameters(model), cfg),
        lr=cfg.local_learning_rate,
        momentum=cfg.local_momentum,
    )
    total_batches = cfg.local_epochs * math.ceil(len(labels) / cfg.batch_size)
    loss_sum = torch.zeros((), device=device)
    example_count = 0
    for completed, batch in enumerate(
        local_batches(pixels, labels, features, cfg, partition_id, server_round, device),
        start=1,
    ):
        loss = step(optimizer, batch)
        batch_size = len(batch[2])
        loss_sum.add_(loss.detach() * batch_size)
        example_count += batch_size
        if progress_callback is not None:
            progress_callback(completed, total_batches)
    return {
        "train_loss": float((loss_sum / max(example_count, 1)).item()),
        "local_seconds": time.monotonic() - started,
    }


def train_fedavg_client(
    model: nn.Module,
    pixels: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor,
    cfg: RunConfig,
    partition_id: int,
    server_round: int,
    device: torch.device,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, float]:
    """Train locally with minibatch SGD as in FedAvg."""
    def step(optimizer: torch.optim.Optimizer, batch: Batch) -> torch.Tensor:
        x, feat, y = batch
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x, feat), y)
        loss.backward()
        apply_gradient_masks(model)
        optimizer.step()
        return loss

    return _run_local_loop(
        model, pixels, labels, features, cfg, partition_id, server_round, device,
        step, progress_callback,
    )


def train_clipped_fedavg_client(
    model: nn.Module,
    pixels: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor,
    cfg: RunConfig,
    partition_id: int,
    server_round: int,
    device: torch.device,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, float]:
    """Run local SGD with per-example gradient clipping (L2 bound ``clip``).

    Only trainable parameters enter the per-example norm, so frozen backbone
    weights and frozen LoRA components do not consume the clipping budget.
    """
    parameters = trainable_parameters(model)
    names = list(parameters)
    frozen = {name: p for name, p in model.named_parameters() if not p.requires_grad}
    frozen.update(dict(model.named_buffers()))

    def one_loss(params, frozen_, x, feat, y):
        logits = functional_call(model, (params, frozen_), (x[None], feat[None]))
        return F.cross_entropy(logits, y[None])

    per_example = vmap(grad(one_loss), in_dims=(None, None, 0, 0, 0), randomness="error")

    def step(optimizer: torch.optim.Optimizer, batch: Batch) -> torch.Tensor:
        x, feat, y = batch
        grads = per_example(parameters, frozen, x, feat, y)
        mask_per_example_gradients(model, grads)
        norm_sq = torch.zeros(len(y), device=x.device)
        for name in names:
            norm_sq.add_(grads[name].flatten(1).square().sum(dim=1))
        factors = (cfg.clip / norm_sq.sqrt().clamp_min(1e-12)).clamp(max=1.0)
        optimizer.zero_grad(set_to_none=True)
        for name in names:
            grad_part = grads[name]
            view_shape = (len(y),) + (1,) * (grad_part.ndim - 1)
            parameters[name].grad = (grad_part * factors.reshape(view_shape)).mean(dim=0).detach()
        with torch.no_grad():
            loss = F.cross_entropy(model(x, feat), y)
        optimizer.step()
        return loss

    return _run_local_loop(
        model, pixels, labels, features, cfg, partition_id, server_round, device,
        step, progress_callback,
    )


def local_trainer(cfg: RunConfig) -> Callable[..., dict[str, float]]:
    """Return the local update rule selected by ``training-algorithm``."""
    return train_clipped_fedavg_client if cfg.training_algorithm == "clipped_fedavg" else train_fedavg_client


def upload_head_mask(
    names: Sequence[str], arrays: Sequence[np.ndarray], device: torch.device
) -> torch.Tensor:
    """Boolean mask over the flattened upload: ``True`` on ``head.*`` coordinates."""
    if len(names) != len(arrays):
        raise ValueError("upload names and arrays differ in length")
    parts = [
        torch.full((int(np.asarray(array).size),), name.startswith("head."), dtype=torch.bool)
        for name, array in zip(names, arrays)
    ]
    mask = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.bool)
    return mask.to(device)


def group_clip_bounds(cfg: RunConfig) -> dict[str, float]:
    """L2 bounds of the head and adapter groups for ``clip-groups = head_adapter``.

    The squared bounds sum to ``client-update-clip ** 2``, so a group-clipped
    delta keeps the joint L2 bound and the calibrated sensitivity is unchanged.
    """
    total = cfg.client_update_clip
    fraction = cfg.head_clip_fraction
    return {"head": total * math.sqrt(fraction), "adapter": total * math.sqrt(1.0 - fraction)}


def _l2(vector: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(vector).item()) if vector.numel() else 0.0


def update_group_norms(delta: torch.Tensor, head_mask: torch.Tensor | None) -> dict[str, float]:
    """Pre-clip L2 norm of the delta and, given a mask, of its head and adapter parts."""
    norms = {"update_norm": _l2(delta)}
    if head_mask is not None:
        norms["head_update_norm"] = _l2(delta[head_mask])
        norms["adapter_update_norm"] = _l2(delta[~head_mask])
    return norms


def clip_client_delta(
    delta: torch.Tensor, cfg: RunConfig, head_mask: torch.Tensor | None
) -> dict[str, float | int]:
    """Clip ``delta`` in place so that its L2 norm is at most ``client-update-clip``.

    ``joint`` scales the whole delta (the original behaviour, numerically
    unchanged). ``head_adapter`` scales the head and the adapter coordinates
    separately, to bounds whose squares sum to the joint bound squared
    (:func:`group_clip_bounds`). Returns pre-clip norms and clipping flags:
    simulation diagnostics that are reported to the server unprivatized.
    """
    metrics: dict[str, float | int] = dict(update_group_norms(delta, head_mask))
    if cfg.clip_groups == "joint":
        scale = min(1.0, cfg.client_update_clip / max(float(metrics["update_norm"]), 1e-12))
        delta.mul_(scale)
        metrics["update_clipped"] = int(scale < 1.0)
        return metrics
    if head_mask is None:
        raise ValueError("clip-groups=head_adapter needs the upload parameter names")
    bounds = group_clip_bounds(cfg)
    for group, mask in (("head", head_mask), ("adapter", ~head_mask)):
        scale = min(1.0, bounds[group] / max(float(metrics[f"{group}_update_norm"]), 1e-12))
        if scale < 1.0:
            delta[mask] = delta[mask] * scale
        metrics[f"{group}_clipped"] = int(scale < 1.0)
    metrics["update_clipped"] = int(bool(metrics["head_clipped"] or metrics["adapter_clipped"]))
    return metrics


def protect_client_update(
    initial: list[np.ndarray],
    updated: list[np.ndarray],
    cfg: RunConfig,
    partition_id: int,
    server_round: int,
    calibration: Calibration,
    device: torch.device,
    upload_names: Sequence[str] | None = None,
) -> tuple[list[np.ndarray], dict[str, float | int]]:
    """Clip the client delta ``updated - initial`` and apply the privacy mechanism.

    Both inputs are in the round's upload layout, so for adapter methods only
    the communicated adapter/head coordinates are clipped and noised. The
    returned arrays are a protected *delta*; the private server strategy
    averages deltas uniformly and adds them to the round-start state.

    ``upload_names`` (the codec's ``global_names``) identifies head and
    adapter coordinates for per-group norms and ``clip-groups = head_adapter``.
    """
    delta = arrays_to_flat(updated, device) - arrays_to_flat(initial, device)
    head_mask = (
        upload_head_mask(upload_names, initial, device) if upload_names is not None else None
    )
    clip_metrics = clip_client_delta(delta, cfg, head_mask)

    noise_started = time.monotonic()
    protected = add_private_noise(
        delta,
        cfg.method,
        partition_id,
        server_round - 1,
        cfg.num_clients,
        cfg.max_colluders,
        cfg.max_stragglers,
        calibration,
        cfg.seed + 33,
    )
    noise_seconds = time.monotonic() - noise_started
    active, stragglers = active_client_ids(
        cfg.seed, server_round - 1, cfg.num_clients, cfg.max_stragglers
    )
    is_active = int(not cfg.simulate_stragglers or np.any(active == partition_id))
    metrics: dict[str, float | int] = {
        "active": is_active,
        "stragglers": stragglers if cfg.simulate_stragglers else 0,
        **clip_metrics,
        "noise_seconds": float(noise_seconds),
    }
    return flat_to_arrays(protected, initial), metrics


@torch.inference_mode()
def evaluate_global(
    model: nn.Module,
    pixels: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[float, float]:
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    total_loss = torch.zeros((), device=device)
    n = len(labels)
    for start in range(0, n, batch_size):
        x = pixels[start:start+batch_size].to(device)
        f = features[start:start+batch_size].to(device)
        y = labels[start:start+batch_size].to(device)
        logits = model(x, f)
        total_loss.add_(F.cross_entropy(logits, y, reduction="sum"))
        correct.add_(logits.argmax(1).eq(y).sum())
    return (
        float((total_loss / n).item()),
        100.0 * float((correct / n).item()),
    )
