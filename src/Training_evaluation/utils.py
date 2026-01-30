"""
Shared training utilities.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Subset


def _unpack_batch(batch: Any):
    if not isinstance(batch, (list, tuple)):
        raise ValueError(f"Unexpected batch type: {type(batch)}")
    if len(batch) >= 4:
        images, labels, camids, img_paths = batch[:4]
        attrs = batch[4] if len(batch) > 4 else None
        return images, labels, camids, img_paths, attrs
    if len(batch) == 2:
        images, labels = batch
        return images, labels, None, None, None
    raise ValueError(f"Unexpected batch format length: {len(batch)}")


def _to_tensor(x: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.tensor(x, device=device, dtype=dtype)


def _infer_num_classes(dataset) -> int:
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    if not hasattr(base, "unique_pids"):
        raise ValueError("Dataset does not expose unique_pids for class count inference.")
    return len(base.unique_pids)


def _compute_apan_loss(
    logits_dict: dict[str, torch.Tensor],
    attrs: dict[str, Any] | None,
    device: torch.device,
    criterion_bce: torch.nn.Module,
    criterion_ce: torch.nn.Module,
    binary_keys: list[str],
    multi_keys: dict[str, int],
):
    if attrs is None:
        return None, 0.0, 0.0

    losses = []
    bin_correct = 0
    bin_total = 0
    multi_correct = 0
    multi_total = 0

    for key in binary_keys:
        if key not in logits_dict or key not in attrs:
            continue
        pred = logits_dict[key]
        target = _to_tensor(attrs[key], device=device, dtype=torch.float32)
        if pred.shape != target.shape:
            target = target.view_as(pred)
        losses.append(criterion_bce(pred, target))
        with torch.no_grad():
            bin_correct += ((pred > 0).float() == target).sum().item()
            bin_total += target.numel()

    for key, ncls in multi_keys.items():
        if key not in logits_dict or key not in attrs:
            continue
        pred = logits_dict[key]
        target = _to_tensor(attrs[key], device=device, dtype=torch.long)
        if pred.dim() != 2 or pred.size(1) != ncls:
            continue
        if (target < 0).any() or (target >= ncls).any():
            continue
        losses.append(criterion_ce(pred, target))
        with torch.no_grad():
            multi_correct += (pred.argmax(dim=1) == target).sum().item()
            multi_total += target.numel()

    if not losses:
        return None, 0.0, 0.0
    loss = sum(losses) / len(losses)
    bin_acc = bin_correct / bin_total if bin_total > 0 else 0.0
    multi_acc = multi_correct / multi_total if multi_total > 0 else 0.0
    return loss, bin_acc, multi_acc
