"""
Branch training workflows for APN (appearance) and APAN (attributes).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import torch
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
    save_dir: str = "checkpoints"
    save_every: int = 5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    train_backbone: bool = True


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


def train_apn_branch(
    model: APNBranchModel,
    train_loader: DataLoader,
    config: BranchTrainConfig,
):
    device = torch.device(config.device)
    model.to(device)

    if not config.train_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False

    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.lr,
        momentum=0.9,
        weight_decay=config.weight_decay,
        nesterov=True,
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

    _save_checkpoint(model, optimizer, config.epochs, config.save_dir, "apn_branch_final.pth")
    return model


def train_apan_branch(
    model: APANBranchModel,
    train_loader: DataLoader,
    config: BranchTrainConfig,
):
    device = torch.device(config.device)
    model.to(device)

    if not config.train_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False

    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.lr,
        momentum=0.9,
        weight_decay=config.weight_decay,
        nesterov=True,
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
    train_dataset, val_dataset, _, _ = load_dataset(
        dataset_name=dataset_name,
        data_dir=data_dir,
        train_transform=train_transform,
        test_transform=test_transform,
        **dataset_kwargs,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def train_apn_workflow(
    dataset_name: str,
    data_dir: str,
    config: BranchTrainConfig,
    **dataset_kwargs,
):
    train_loader, _ = build_branch_dataloaders(dataset_name, data_dir, **dataset_kwargs)
    num_classes = _infer_num_classes(train_loader.dataset)
    model = APNBranchModel(num_classes=num_classes)
    return train_apn_branch(model, train_loader, config)


def train_apan_workflow(
    dataset_name: str,
    data_dir: str,
    config: BranchTrainConfig,
    **dataset_kwargs,
):
    train_loader, _ = build_branch_dataloaders(dataset_name, data_dir, **dataset_kwargs)
    model = APANBranchModel()
    return train_apan_branch(model, train_loader, config)
