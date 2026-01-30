"""
Full model training workflow with separate backward passes for:
- APN branch
- APAN branch
- Global FC (after fusion)
- Alpha perceptron / fusion module
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from src.Model.model import GlobalReIDNetwork
from src.data_treatment.dataset import get_transforms, load_dataset
from src.Training_evaluation.utils import (
    _compute_apan_loss,
    _infer_num_classes,
    _to_tensor,
    _unpack_batch,
)


@dataclass
class FullTrainConfig:
    epochs: int = 50
    lr_apn: float = 3e-4
    lr_apan: float = 3e-4
    lr_global: float = 3e-4
    lr_fusion: float = 3e-4
    weight_decay: float = 0.0
    log_interval: int = 100
    save_dir: str = "checkpoints"
    save_every: int = 5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    default_iqa_score: float = 0.7
    use_iqa_from_paths: bool = False
    train_apn_backbone: bool = True
    train_apan_backbone: bool = True


def _save_checkpoint(
    model: nn.Module,
    optimizers: dict[str, optim.Optimizer],
    epoch: int,
    save_dir: str,
    filename: str,
):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    state = {"epoch": epoch, "model_state_dict": model.state_dict()}
    for name, opt in optimizers.items():
        state[f"optimizer_state_dict_{name}"] = opt.state_dict()
    torch.save(state, path)


def _forward_full(
    model: GlobalReIDNetwork,
    images: torch.Tensor,
    iqa_score: torch.Tensor | list[float] | None,
    detach_branch_features_for_fusion: bool = True,
):
    feats_apn = model.backbone_apn(images)
    apn_x = [
        feats_apn.get("layer1"),
        feats_apn.get("layer2"),
        feats_apn.get("layer3")
    ]
    logits_apn, visual_feat = model.apn(apn_x, is_train=True)

    feats_apan = model.backbone_apan(images)
    logits_apan, attr_feat = model.apan(feats_apan.get("layer4"))

    iqa_score = model._prepare_iqa_score(
        iqa_score,
        batch_size=visual_feat.size(0),
        device=visual_feat.device,
        dtype=visual_feat.dtype,
    )
    alpha = model.alpha_head(iqa_score)

    if detach_branch_features_for_fusion:
        visual_for_fusion = visual_feat.detach()
        attr_for_fusion = attr_feat.detach()
    else:
        visual_for_fusion = visual_feat
        attr_for_fusion = attr_feat

    v = model.apn_proj(visual_for_fusion)
    a = model.apan_proj(attr_for_fusion)
    fused = (1.0 - alpha) * v + alpha * a
    fused = model.fusion(fused)

    fused_detached = fused.detach()
    char_vec = model.part_fc(fused_detached)
    logits_global = model.classifier_global(char_vec)

    return {
        "logits_apn": logits_apn,
        "logits_apan": logits_apan,
        "logits_global": logits_global,
        "char_vec": char_vec,
        "fused": fused,
        "alpha": alpha,
    }


def train_full_model(
    model: GlobalReIDNetwork,
    train_loader: DataLoader,
    config: FullTrainConfig,
):
    device = torch.device(config.device)
    model.to(device)

    if not config.train_apn_backbone:
        for p in model.backbone_apn.parameters():
            p.requires_grad = False
    if not config.train_apan_backbone:
        for p in model.backbone_apan.parameters():
            p.requires_grad = False

    apn_params = list(model.backbone_apn.parameters()) + list(model.apn.parameters())
    apan_params = list(model.backbone_apan.parameters()) + list(model.apan.parameters())
    if model.shared_backbone:
        # Avoid overlapping shared backbone parameters across optimizers.
        shared_ids = {id(p) for p in model.backbone_apn.parameters()}
        apan_params = [p for p in apan_params if id(p) not in shared_ids]

    optim_apn = optim.Adam(
        filter(lambda p: p.requires_grad, apn_params),
        lr=config.lr_apn,
        weight_decay=config.weight_decay,
    )
    optim_apan = optim.Adam(
        filter(lambda p: p.requires_grad, apan_params),
        lr=config.lr_apan,
        weight_decay=config.weight_decay,
    )
    optim_global = optim.Adam(
        list(model.part_fc.parameters()) + list(model.classifier_global.parameters()),
        lr=config.lr_global,
        weight_decay=config.weight_decay,
    )
    optim_fusion = optim.Adam(
        list(model.alpha_head.parameters())
        + list(model.apn_proj.parameters())
        + list(model.apan_proj.parameters())
        + list(model.fusion.parameters()),
        lr=config.lr_fusion,
        weight_decay=config.weight_decay,
    )

    criterion_id = nn.CrossEntropyLoss()
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_ce = nn.CrossEntropyLoss()

    binary_keys = list(model.apan.binary_keys)
    multi_keys = dict(model.apan.multi_keys)

    for epoch in range(1, config.epochs + 1):
        model.train()
        running = {
            "loss_apn": 0.0,
            "loss_apan": 0.0,
            "loss_fusion": 0.0,
            "loss_global": 0.0,
            "acc_apn": 0.0,
            "acc_global": 0.0,
            "acc_apan_bin": 0.0,
            "acc_apan_multi": 0.0,
        }
        steps = 0

        for step, batch in enumerate(train_loader, start=1):
            images, labels, _, img_paths, attrs = _unpack_batch(batch)
            images = images.to(device)
            labels = labels.to(device)

            if config.use_iqa_from_paths and img_paths is not None:
                from src.blocks.SCORE.iqa import get_iqa

                iqa_scores = [get_iqa(p) for p in img_paths]
            else:
                iqa_scores = torch.full(
                    (images.size(0),), config.default_iqa_score, device=device, dtype=images.dtype
                )

            outputs = _forward_full(
                model,
                images=images,
                iqa_score=iqa_scores,
                detach_branch_features_for_fusion=True,
            )

            logits_apn = outputs["logits_apn"]
            logits_apan = outputs["logits_apan"]
            logits_global = outputs["logits_global"]
            fused = outputs["fused"]

            if isinstance(logits_apn, (list, tuple)):
                apn_logits_list = list(logits_apn)
            else:
                apn_logits_list = [logits_apn]

            loss_apn = sum(criterion_id(l, labels) for l in apn_logits_list) / len(apn_logits_list)
            pred_apn = apn_logits_list[0].argmax(dim=1)
            acc_apn = (pred_apn == labels).float().mean().item()

            loss_apan, acc_apan_bin, acc_apan_multi = _compute_apan_loss(
                logits_dict=logits_apan,
                attrs=attrs,
                device=device,
                criterion_bce=criterion_bce,
                criterion_ce=criterion_ce,
                binary_keys=binary_keys,
                multi_keys=multi_keys,
            )

            logits_fusion = F.linear(
                fused,
                model.classifier_global.weight.detach(),
                model.classifier_global.bias.detach(),
            )
            loss_fusion = criterion_id(logits_fusion, labels)

            loss_global = criterion_id(logits_global, labels)
            loss_diff = loss_global - loss_fusion.detach()

            optim_apn.zero_grad(set_to_none=True)
            optim_apan.zero_grad(set_to_none=True)
            optim_global.zero_grad(set_to_none=True)
            optim_fusion.zero_grad(set_to_none=True)

            # 1) APN backward: only APN branch params.
            loss_apn.backward(retain_graph=True)

            # 2) APAN backward: only APAN branch params.
            if loss_apan is not None:
                loss_apan.backward(retain_graph=True)

            # 3) Global FC backward: loss difference (fusion vs final global).
            loss_diff.backward(retain_graph=True)

            # 4) Alpha perceptron / fusion module backward.
            loss_fusion.backward()

            optim_apn.step()
            if loss_apan is not None:
                optim_apan.step()
            optim_global.step()
            optim_fusion.step()

            steps += 1
            running["loss_apn"] += loss_apn.item()
            running["loss_fusion"] += loss_fusion.item()
            running["loss_global"] += loss_global.item()
            running["acc_apn"] += acc_apn
            running["acc_global"] += (logits_global.argmax(dim=1) == labels).float().mean().item()
            if loss_apan is not None:
                running["loss_apan"] += loss_apan.item()
                running["acc_apan_bin"] += acc_apan_bin
                running["acc_apan_multi"] += acc_apan_multi

            if config.log_interval and step % config.log_interval == 0:
                denom = max(1, steps)
                print(
                    f"[Full][Epoch {epoch}/{config.epochs}][Step {step}] "
                    f"loss_apn={running['loss_apn']/denom:.4f} "
                    f"loss_apan={running['loss_apan']/denom:.4f} "
                    f"loss_fusion={running['loss_fusion']/denom:.4f} "
                    f"loss_global={running['loss_global']/denom:.4f} "
                    f"acc_apn={running['acc_apn']/denom:.2%} "
                    f"acc_global={running['acc_global']/denom:.2%} "
                    f"acc_apan_bin={running['acc_apan_bin']/denom:.2%} "
                    f"acc_apan_multi={running['acc_apan_multi']/denom:.2%}",
                    flush=True,
                )

        if config.save_every and epoch % config.save_every == 0:
            _save_checkpoint(
                model,
                {
                    "apn": optim_apn,
                    "apan": optim_apan,
                    "global": optim_global,
                    "fusion": optim_fusion,
                },
                epoch,
                config.save_dir,
                f"full_model_epoch_{epoch}.pth",
            )

    _save_checkpoint(
        model,
        {
            "apn": optim_apn,
            "apan": optim_apan,
            "global": optim_global,
            "fusion": optim_fusion,
        },
        config.epochs,
        config.save_dir,
        "full_model_final.pth",
    )
    return model


def build_full_dataloaders(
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


def train_full_workflow(
    dataset_name: str,
    data_dir: str,
    config: FullTrainConfig,
    **dataset_kwargs,
):
    train_loader, _ = build_full_dataloaders(dataset_name, data_dir, **dataset_kwargs)
    num_classes = _infer_num_classes(train_loader.dataset)
    model = GlobalReIDNetwork(num_classes=num_classes)
    return train_full_model(model, train_loader, config)
