"""
Branch training workflows for APN (appearance) and APAN (attributes).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.blocks.APN.APN import APN
from src.blocks.APAN.APAN import APAN
from src.blocks.APN.resnet import ResNet50Backbone
from src.data_treatment.dataset import get_transforms, load_dataset
from src.Training_evaluation.utils import _infer_num_classes, _to_tensor, _unpack_batch


@dataclass
class BranchTrainConfig:
    epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 0.0
    log_interval: int = 100
    eval_interval: int = 10
    save_dir: str = "checkpoints"
    save_every: int = 5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    train_backbone: bool = True
    metrics_log_path: str | None = None
    metrics_log_dir: str | None = None


class APNBranchModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        apn_in_channels: int = 1024,
        feature_dim: int = 1024,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=pretrained_backbone)
        self.apn = APN(
            in_channels=apn_in_channels,
            num_classes=num_classes,
            feature_dim=feature_dim,
        )

    def forward(self, images: torch.Tensor, is_train: bool = True):
        feats = self.backbone(images)
        apn_x = [
            feats.get("layer1"),
            feats.get("layer2"),
            feats.get("layer3")
        ]
        logits, feat = self.apn(apn_x, is_train=is_train)
        return logits, feat


class APANBranchModel(nn.Module):
    def __init__(
        self,
        num_attributes: int = 30,
        apan_in_channels: int = 2048,
        feature_dim: int = 1024,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=pretrained_backbone)
        self.apan = APAN(
            in_channels=apan_in_channels,
            num_attributes=num_attributes,
            feature_dim=feature_dim,
        )

    def forward(self, images: torch.Tensor):
        feats = self.backbone(images)
        apan_x = feats.get("layer4")
        logits, feat = self.apan(apan_x)
        return logits, feat


def _build_param_groups(module: nn.Module, weight_decay: float):
    decay = []
    no_decay = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias") or "bn" in name or "norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    save_dir: str,
    filename: str,
):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def _extract_apn_features(model: APNBranchModel, loader: DataLoader, device: torch.device):
    model.eval()
    feats = []
    labels = []
    cams = []
    with torch.no_grad():
        for batch in loader:
            images, batch_labels, batch_cams, _, _ = _unpack_batch(batch)
            images = images.to(device)
            batch_labels = batch_labels.to(device)
            _, feat = model(images, is_train=False)
            feats.append(feat.detach().cpu())
            labels.append(batch_labels.detach().cpu())
            if batch_cams is not None:
                cams.append(torch.as_tensor(batch_cams).cpu())
    feats = torch.cat(feats, dim=0)
    labels = torch.cat(labels, dim=0)
    cams = torch.cat(cams, dim=0) if cams else None
    feats = torch.nn.functional.normalize(feats, p=2, dim=1)
    return feats, labels, cams


def evaluate_apn_reid(model: APNBranchModel, query_loader: DataLoader, gallery_loader: DataLoader, device, log_path: str | None = None, log_dir: str | None = None):
    qf, ql, qc = _extract_apn_features(model, query_loader, device)
    gf, gl, gc = _extract_apn_features(model, gallery_loader, device)

    distmat = 1.0 - torch.mm(qf, gf.t()).cpu().numpy()
    ql = ql.numpy()
    gl = gl.numpy()
    qc = qc.numpy() if qc is not None else None
    gc = gc.numpy() if gc is not None else None

    num_q, num_g = distmat.shape
    max_rank = min(10, num_g)
    indices = np.argsort(distmat, axis=1)
    matches = (gl[indices] == ql[:, None])
    if qc is None or gc is None:
        invalid = np.zeros_like(matches, dtype=bool)
    else:
        invalid = (gc[indices] == qc[:, None]) & matches
    cmc = np.zeros(max_rank)
    all_ap = []
    valid_q = 0
    for q_idx in range(num_q):
        valid = ~invalid[q_idx]
        match = matches[q_idx][valid]
        if not np.any(match):
            continue
        valid_q += 1
        first_hit = np.where(match)[0][0]
        if first_hit < max_rank:
            cmc[first_hit:] += 1
        num_rel = match.sum()
        precision = np.cumsum(match) / (np.arange(len(match)) + 1)
        ap = (precision * match).sum() / num_rel
        all_ap.append(ap)
    if valid_q == 0:
        rank1 = rank5 = rank10 = mAP = 0.0
    else:
        cmc = cmc / valid_q
        mAP = float(np.mean(all_ap)) if all_ap else 0.0
        rank1 = cmc[0]
        rank5 = cmc[4] if max_rank >= 5 else cmc[-1]
        rank10 = cmc[9] if max_rank >= 10 else cmc[-1]
    print(
        f"[APN Eval] Rank-1: {rank1:.2%} | Rank-5: {rank5:.2%} | Rank-10: {rank10:.2%} | mAP: {mAP:.2%}",
        flush=True,
    )
    metrics = {"rank1": rank1, "rank5": rank5, "rank10": rank10, "mAP": mAP}
    if log_dir:
        from src.Training_evaluation.utils import _append_metrics_log
        _append_metrics_log(os.path.join(log_dir, "apn.jsonl"), {"scope": "apn", **metrics})
    elif log_path:
        from src.Training_evaluation.utils import _append_metrics_log
        _append_metrics_log(log_path, {"scope": "apn", **metrics})
    return metrics


def evaluate_apan_attrs(model: APANBranchModel, val_loader: DataLoader, device, log_path: str | None = None, log_dir: str | None = None):
    model.eval()
    binary_keys = list(model.apan.binary_keys)
    multi_keys = dict(model.apan.multi_keys)
    bin_correct = 0
    bin_total = 0
    multi_correct = 0
    multi_total = 0
    # Per-attribute accumulators
    bin_stats = {k: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for k in binary_keys}
    multi_conf = {k: np.zeros((ncls, ncls), dtype=np.int64) for k, ncls in multi_keys.items()}
    with torch.no_grad():
        for batch in val_loader:
            images, _, _, _, attrs = _unpack_batch(batch)
            if attrs is None:
                continue
            images = images.to(device)
            logits_dict, _ = model(images)
            # Binary attributes
            for k in binary_keys:
                if k not in logits_dict or k not in attrs:
                    continue
                pred = (logits_dict[k] > 0).long().cpu().numpy()
                target = np.array(attrs[k])
                if pred.shape != target.shape:
                    continue
                valid = (target == 0) | (target == 1)
                if valid.sum() == 0:
                    continue
                p = pred[valid].astype(np.int64)
                t = target[valid].astype(np.int64)
                bin_correct += (pred[valid] == target[valid]).sum()
                bin_total += valid.sum()
                bin_stats[k]["tp"] += int(((p == 1) & (t == 1)).sum())
                bin_stats[k]["fp"] += int(((p == 1) & (t == 0)).sum())
                bin_stats[k]["fn"] += int(((p == 0) & (t == 1)).sum())
                bin_stats[k]["tn"] += int(((p == 0) & (t == 0)).sum())
            # Multi-class attributes
            for k, ncls in multi_keys.items():
                if k not in logits_dict or k not in attrs:
                    continue
                pred = logits_dict[k].argmax(dim=1).cpu().numpy()
                target = np.array(attrs[k])
                if pred.shape != target.shape:
                    continue
                valid = (target >= 0) & (target < ncls)
                if valid.sum() == 0:
                    continue
                p = pred[valid].astype(np.int64)
                t = target[valid].astype(np.int64)
                multi_correct += (p == t).sum()
                multi_total += valid.sum()
                # update confusion matrix
                cm = multi_conf[k]
                for ti, pi in zip(t, p):
                    cm[ti, pi] += 1
    acc_bin = bin_correct / bin_total if bin_total > 0 else 0.0
    acc_multi = multi_correct / multi_total if multi_total > 0 else 0.0
    # Per-binary F1
    bin_f1 = {}
    for k, s in bin_stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        denom = (2 * tp + fp + fn)
        bin_f1[k] = (2 * tp) / denom if denom > 0 else 0.0
    print(f"[APAN Eval] Bin Acc: {acc_bin:.2%} | Multi Acc: {acc_multi:.2%}", flush=True)
    print(f"[APAN Eval] Bin F1: { {k: f'{v:.3f}' for k, v in bin_f1.items()} }", flush=True)
    for k, cm in multi_conf.items():
        print(f"[APAN Eval] Confusion {k}:\n{cm}", flush=True)
    metrics = {"acc_bin": acc_bin, "acc_multi": acc_multi, "bin_f1": bin_f1, "multi_conf": multi_conf}
    if log_dir:
        from src.Training_evaluation.utils import _append_metrics_log
        _append_metrics_log(os.path.join(log_dir, "apan.jsonl"), {"scope": "apan", **metrics})
    elif log_path:
        from src.Training_evaluation.utils import _append_metrics_log
        _append_metrics_log(log_path, {"scope": "apan", **metrics})
    return metrics


def train_apn_branch(
    model: APNBranchModel,
    train_loader: DataLoader,
    config: BranchTrainConfig,
    query_loader: DataLoader | None = None,
    gallery_loader: DataLoader | None = None,
):
    device = torch.device(config.device)
    model.to(device)

    if not config.train_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False

    optimizer = optim.AdamW(
        _build_param_groups(model, config.weight_decay),
        lr=config.lr,
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        steps = 0

        for step, batch in enumerate(train_loader, start=1):
            images, labels, _, _, _ = _unpack_batch(batch)
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits, _ = model(images, is_train=True)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                acc = (preds == labels).float().mean().item()

            running_loss += loss.item()
            running_acc += acc
            steps += 1

            if config.log_interval and step % config.log_interval == 0:
                avg_loss = running_loss / steps
                avg_acc = running_acc / steps
                print(
                    f"[APN][Epoch {epoch}/{config.epochs}][Step {step}] "
                    f"loss={avg_loss:.4f} acc={avg_acc:.2%}",
                    flush=True,
                )

        if config.save_every and epoch % config.save_every == 0:
            _save_checkpoint(
                model,
                optimizer,
                epoch,
                config.save_dir,
                f"apn_branch_epoch_{epoch}.pth",
            )
        if (
            config.eval_interval
            and query_loader is not None
            and gallery_loader is not None
            and epoch % config.eval_interval == 0
        ):
            evaluate_apn_reid(
                model,
                query_loader,
                gallery_loader,
                device,
                log_path=config.metrics_log_path,
                log_dir=config.metrics_log_dir,
            )

    _save_checkpoint(model, optimizer, config.epochs, config.save_dir, "apn_branch_final.pth")
    return model


def train_apan_branch(
    model: APANBranchModel,
    train_loader: DataLoader,
    config: BranchTrainConfig,
    val_loader: DataLoader | None = None,
):
    device = torch.device(config.device)
    model.to(device)

    if not config.train_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False

    optimizer = optim.AdamW(
        _build_param_groups(model, config.weight_decay),
        lr=config.lr,
    )

    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_ce = nn.CrossEntropyLoss()

    binary_keys = list(model.apan.binary_keys)
    multi_keys = dict(model.apan.multi_keys)

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_bin_acc = 0.0
        running_multi_acc = 0.0
        steps = 0
        skipped_no_attrs = 0

        for step, batch in enumerate(train_loader, start=1):
            images, _, _, _, attrs = _unpack_batch(batch)
            images = images.to(device)

            if attrs is None:
                skipped_no_attrs += 1
                continue

            optimizer.zero_grad()
            logits_dict, _ = model(images)

            losses = []
            bin_correct = 0
            bin_total = 0
            multi_correct = 0
            multi_total = 0

            for key in binary_keys:
                if key not in logits_dict or key not in attrs:
                    continue
                pred = logits_dict[key]
                target = _to_tensor(attrs[key], device, dtype=torch.float32)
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
                target = _to_tensor(attrs[key], device, dtype=torch.long)
                if pred.dim() != 2 or pred.size(1) != ncls:
                    continue
                if (target < 0).any() or (target >= ncls).any():
                    continue
                losses.append(criterion_ce(pred, target))
                with torch.no_grad():
                    multi_correct += (pred.argmax(dim=1) == target).sum().item()
                    multi_total += target.numel()

            if not losses:
                continue

            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            steps += 1
            if bin_total > 0:
                running_bin_acc += bin_correct / bin_total
            if multi_total > 0:
                running_multi_acc += multi_correct / multi_total

            if config.log_interval and step % config.log_interval == 0:
                avg_loss = running_loss / max(steps, 1)
                avg_bin = running_bin_acc / max(steps, 1)
                avg_multi = running_multi_acc / max(steps, 1)
                print(
                    f"[APAN][Epoch {epoch}/{config.epochs}][Step {step}] "
                    f"loss={avg_loss:.4f} bin_acc={avg_bin:.2%} multi_acc={avg_multi:.2%}",
                    flush=True,
                )

        if config.save_every and epoch % config.save_every == 0:
            _save_checkpoint(
                model,
                optimizer,
                epoch,
                config.save_dir,
                f"apan_branch_epoch_{epoch}.pth",
            )
        if config.eval_interval and val_loader is not None and epoch % config.eval_interval == 0:
            evaluate_apan_attrs(
                model,
                val_loader,
                device,
                log_path=config.metrics_log_path,
                log_dir=config.metrics_log_dir,
            )
        if steps == 0 and skipped_no_attrs > 0:
            print(
                f"[APAN][Epoch {epoch}] No attribute batches found; "
                "check attr_mat_path/attr_split in dataset setup.",
                flush=True,
            )

    _save_checkpoint(model, optimizer, config.epochs, config.save_dir, "apan_branch_final.pth")
    return model


def build_branch_dataloaders(
    dataset_name: str,
    data_dir: str,
    batch_size: int = 8,
    num_workers: int = 0,
    height: int = 384,
    width: int = 190,
    **dataset_kwargs,
):
    train_transform = get_transforms(training=True, height=height, width=width)
    test_transform = get_transforms(training=False, height=height, width=width)
    train_dataset, val_dataset, gallery_dataset, query_dataset = load_dataset(
        dataset_name=dataset_name,
        data_dir=data_dir,
        train_transform=train_transform,
        test_transform=test_transform,
        **dataset_kwargs,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    gallery_loader = DataLoader(gallery_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    query_loader = DataLoader(query_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, gallery_loader, query_loader


def train_apn_workflow(
    dataset_name: str,
    data_dir: str,
    config: BranchTrainConfig,
    **dataset_kwargs,
):
    train_loader, _, gallery_loader, query_loader = build_branch_dataloaders(
        dataset_name, data_dir, **dataset_kwargs
    )
    num_classes = _infer_num_classes(train_loader.dataset)
    model = APNBranchModel(num_classes=num_classes)
    return train_apn_branch(
        model,
        train_loader,
        config,
        query_loader=query_loader,
        gallery_loader=gallery_loader,
    )


def train_apan_workflow(
    dataset_name: str,
    data_dir: str,
    config: BranchTrainConfig,
    **dataset_kwargs,
):
    train_loader, val_loader, _, _ = build_branch_dataloaders(dataset_name, data_dir, **dataset_kwargs)
    model = APANBranchModel()
    return train_apan_branch(model, train_loader, config, val_loader=val_loader)
