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
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from src.Model.model import GlobalReIDNetwork
from src.data_treatment.dataset import get_transforms, load_dataset
from src.Training_evaluation.evaluate import evaluate_reid
from src.Training_evaluation.utils import (
    _compute_apan_loss,
    _get_iqa_scores_from_cache,
    _infer_num_classes,
    _load_iqa_cache,
    _unpack_batch,
)


@dataclass
class FullTrainConfig:
    epochs: int = 50
    lr: float = 0.001
    weight_decay: float = 0.0
    log_interval: int = 100
    eval_interval: int = 10
    save_dir: str = "checkpoints"
    save_every: int = 5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    default_iqa_score: float = 0.7
    use_iqa_cache: bool = True
    iqa_cache_path: str = "iqa_cache.npy"
    train_apn_backbone: bool = True
    train_apan_backbone: bool = True
    shared_backbone: bool = False
    load_pretrained_branches: bool = False
    apn_checkpoint_path: str = "checkpoints/apn_branch_final.pth"
    apan_checkpoint_path: str = "checkpoints/apan_branch_final.pth"
    freeze_epochs: int = 5
    branch_lr_scale: float = 0.1
    metrics_log_path: str | None = None
    metrics_log_dir: str | None = None
    use_fixed_alpha: bool = False
    fixed_alpha: float = 0.5
    disable_alpha_scaling: bool = False
    freeze_alpha_head: bool = False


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


def _build_param_groups(params: list[torch.nn.Parameter], weight_decay: float):
    decay = []
    no_decay = []
    for p in params:
        if not p.requires_grad:
            continue
        if p.ndim == 1:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _forward_full(
    model: GlobalReIDNetwork,
    images: torch.Tensor,
    iqa_score: torch.Tensor | list[float] | None,
    detach_branch_features_for_fusion: bool = True,
    use_fixed_alpha: bool = False,
    fixed_alpha: float = 0.5,
    disable_alpha_scaling: bool = False,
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
    if use_fixed_alpha:
        alpha = torch.full((visual_feat.size(0), 1), fixed_alpha, device=visual_feat.device, dtype=visual_feat.dtype)
    else:
        alpha = model.alpha_head(iqa_score)

    if detach_branch_features_for_fusion:
        visual_for_fusion = visual_feat.detach()
        attr_for_fusion = attr_feat.detach()
    else:
        visual_for_fusion = visual_feat
        attr_for_fusion = attr_feat

    v = model.apn_proj(visual_for_fusion)
    a = model.apan_proj(attr_for_fusion)
    if disable_alpha_scaling:
        fused = torch.cat([v, a], dim=1)
    else:
        fused = torch.cat([(1.0 - alpha) * v, alpha * a], dim=1)

    char_vec = model.part_fc(fused)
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
    query_loader: DataLoader | None = None,
    gallery_loader: DataLoader | None = None,
):
    device = torch.device(config.device)
    model.to(device)
    iqa_cache = _load_iqa_cache(config.iqa_cache_path) if config.use_iqa_cache else {}
    if config.freeze_alpha_head:
        for p in model.alpha_head.parameters():
            p.requires_grad = False

    if config.load_pretrained_branches:
        print("[FullTrain] Loading pretrained branches...")

        def load_branch_weights(
            state_dict: dict,
            backbone_module: nn.Module,
            head_module: nn.Module,
            head_prefix: str,
            backbone_prefix_ckpt: str = "backbone",
            strict: bool = False,
        ):
            """
            Loads weights into backbone and head modules from a checkpoint that might use prefixes.
            """
            # 1. Load Head
            head_keys = {}
            head_prefix_dot = f"{head_prefix}."
            
            # Special handling for MFPM in_proj which is dynamically created
            mfpm_proj_weights = {}

            for k, v in state_dict.items():
                if k.startswith(head_prefix_dot):
                    new_key = k[len(head_prefix_dot):]
                    head_keys[new_key] = v
                    
                    # Detect MFPM projection weights: mfpm.in_proj.0.weight
                    if "mfpm.in_proj" in new_key and "weight" in new_key:
                        try:
                            # Parse index: mfpm.in_proj.0.weight -> 0
                            parts = new_key.split(".")
                            idx = int(parts[2]) # mfpm, in_proj, <idx>, weight
                            mfpm_proj_weights[idx] = v
                        except (IndexError, ValueError):
                            pass

            # Pre-allocate MFPM projection layers if found
            if mfpm_proj_weights and hasattr(head_module, "mfpm") and hasattr(head_module.mfpm, "in_proj"):
                print(f"  - Detected {len(mfpm_proj_weights)} MFPM projection layers in checkpoint. Reconstructing...")
                # Sort by index to append in order
                max_idx = max(mfpm_proj_weights.keys())
                current_len = len(head_module.mfpm.in_proj)
                
                # We need to ensure the list is long enough. 
                # Note: This assumes indices are contiguous starting from 0, or at least we fill up to max_idx.
                for i in range(max_idx + 1):
                    if i in mfpm_proj_weights:
                        w = mfpm_proj_weights[i]
                        # w shape: [out_channels, in_channels, k, k]
                        out_c, in_c, k, _ = w.shape
                        
                        if i < current_len:
                            # Check if existing layer matches
                            layer = head_module.mfpm.in_proj[i]
                            if layer.in_channels != in_c or layer.out_channels != out_c:
                                print(f"    WARNING: Mismatch at index {i}. Recreating layer.")
                                # Replace layer
                                new_layer = nn.Conv2d(in_c, out_c, kernel_size=k, bias=False)
                                new_layer.to(w.device)
                                head_module.mfpm.in_proj[i] = new_layer
                        else:
                            # Append new layer
                            print(f"    Restoring MFPM projection layer {i}: Conv2d({in_c}, {out_c}, k={k})")
                            new_layer = nn.Conv2d(in_c, out_c, kernel_size=k, bias=False)
                            # Move to correct device/dtype (inferred from weight)
                            new_layer.to(device=w.device, dtype=w.dtype)
                            head_module.mfpm.in_proj.append(new_layer)

            if head_keys:
                print(f"  - Loading {len(head_keys)} keys into {head_prefix} head module (strict={strict})...")
                missing, unexpected = head_module.load_state_dict(head_keys, strict=strict)
                if missing:
                    filtered_missing = [k for k in missing if "num_batches_tracked" not in k]
                    if filtered_missing:
                        print(f"    WARNING: Missing keys in {head_prefix}: {filtered_missing[:5]}...")
                if unexpected:
                    print(f"    WARNING: Unexpected keys in {head_prefix}: {unexpected[:5]}...")
            else:
                print(f"  - WARNING: No keys found starting with '{head_prefix_dot}' for head module.")

            # 2. Load Backbone
            bb_keys = {}
            bb_prefix_dot = f"{backbone_prefix_ckpt}."
            for k, v in state_dict.items():
                if k.startswith(bb_prefix_dot):
                    new_key = k[len(bb_prefix_dot):]
                    bb_keys[new_key] = v
            
            if bb_keys:
                print(f"  - Loading {len(bb_keys)} keys into {head_prefix} backbone (strict={strict})...")
                missing, unexpected = backbone_module.load_state_dict(bb_keys, strict=strict)
                if missing:
                    filtered_missing = [k for k in missing if "num_batches_tracked" not in k]
                    if filtered_missing:
                         print(f"    WARNING: Missing keys in backbone: {filtered_missing[:5]}...")
                if unexpected:
                    print(f"    WARNING: Unexpected keys in backbone: {unexpected[:5]}...")
            else:
                print(f"  - WARNING: No keys found starting with '{bb_prefix_dot}' for backbone.")


        # Load APN
        print(f"Loading APN checkpoint: {config.apn_checkpoint_path}")
        apn_ckpt = torch.load(config.apn_checkpoint_path, map_location=device)
        apn_state = apn_ckpt.get("model_state_dict", apn_ckpt)
        load_branch_weights(
            state_dict=apn_state,
            backbone_module=model.backbone_apn,
            head_module=model.apn,
            head_prefix="apn",
            backbone_prefix_ckpt="backbone",  # Checkpoint uses "backbone."
            strict=False, 
        )

        # Load APAN
        print(f"Loading APAN checkpoint: {config.apan_checkpoint_path}")
        apan_ckpt = torch.load(config.apan_checkpoint_path, map_location=device)
        apan_state = apan_ckpt.get("model_state_dict", apan_ckpt)
        load_branch_weights(
            state_dict=apan_state,
            backbone_module=model.backbone_apan,
            head_module=model.apan,
            head_prefix="apan",
            backbone_prefix_ckpt="backbone", 
            strict=False,
        )

        if config.freeze_epochs > 0:
            print(f"Freezing branch parameters for {config.freeze_epochs} epochs...")
            for p in model.backbone_apn.parameters(): p.requires_grad = False
            for p in model.apn.parameters(): p.requires_grad = False
            for p in model.backbone_apan.parameters(): p.requires_grad = False
            for p in model.apan.parameters(): p.requires_grad = False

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

    optim_apn = optim.AdamW(
        _build_param_groups(apn_params, config.weight_decay),
        lr=config.lr,
    )
    optim_apan = optim.AdamW(
        _build_param_groups(apan_params, config.weight_decay),
        lr=config.lr,
    )
    optim_global = optim.AdamW(
        _build_param_groups(
            list(model.part_fc.parameters()) + list(model.classifier_global.parameters()),
            config.weight_decay,
        ),
        lr=config.lr,
    )
    optim_fusion = optim.AdamW(
        _build_param_groups(
            list(model.alpha_head.parameters())
            + list(model.apn_proj.parameters())
            + list(model.apan_proj.parameters()),
            config.weight_decay,
        ),
        lr=config.lr,
    )

    criterion_id = nn.CrossEntropyLoss()
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_ce = nn.CrossEntropyLoss()

    binary_keys = list(model.apan.binary_keys)
    multi_keys = dict(model.apan.multi_keys)

    for epoch in range(1, config.epochs + 1):
        if config.load_pretrained_branches and config.freeze_epochs > 0 and epoch == config.freeze_epochs + 1:
            for p in model.backbone_apn.parameters():
                p.requires_grad = True
            for p in model.apn.parameters():
                p.requires_grad = True
            for p in model.backbone_apan.parameters():
                p.requires_grad = True
            for p in model.apan.parameters():
                p.requires_grad = True
            for group in optim_apn.param_groups:
                group["lr"] = config.lr * config.branch_lr_scale
            for group in optim_apan.param_groups:
                group["lr"] = config.lr * config.branch_lr_scale

        model.train()
        running = {
            "loss_apn": 0.0,
            "loss_apan": 0.0,
            "loss_mix": 0.0,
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

            iqa_scores = _get_iqa_scores_from_cache(
                img_paths=img_paths,
                cache=iqa_cache,
                default_score=config.default_iqa_score,
                device=device,
                dtype=images.dtype,
            )

            outputs = _forward_full(
                model,
                images=images,
                iqa_score=iqa_scores,
                detach_branch_features_for_fusion=True,
                use_fixed_alpha=config.use_fixed_alpha,
                fixed_alpha=config.fixed_alpha,
                disable_alpha_scaling=config.disable_alpha_scaling,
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

            # Retrieval-aligned alpha loss: use classifier on fused features,
            # but detach classifier weights so only fusion/alpha are updated here.
            # First pass through part_fc to reduce from 2048 to 1024 dims
            char_vec_for_mix = model.part_fc(fused)
            logits_mix = F.linear(
                char_vec_for_mix,
                model.classifier_global.weight.detach(),
                model.classifier_global.bias.detach(),
            )
            loss_mix = criterion_id(logits_mix, labels)

            loss_global = criterion_id(logits_global, labels)

            optim_apn.zero_grad(set_to_none=True)
            optim_apan.zero_grad(set_to_none=True)
            optim_global.zero_grad(set_to_none=True)
            optim_fusion.zero_grad(set_to_none=True)

            # 1) APN backward
            # No retain_graph needed: APN branch is disjoint from others (due to detach in fusion).
            if loss_apn.requires_grad:
                loss_apn.backward()

            # 2) APAN backward
            # No retain_graph needed: APAN branch is disjoint from others.
            if loss_apan is not None and loss_apan.requires_grad:
                loss_apan.backward()

            # 3) Global FC backward
            # retain_graph=True needed ONLY because loss_mix (step 4) also backprops through alpha_head/fusion
            # produced by the same forward pass. Global branch logic itself is disjoint from APN/APAN backbones.
            loss_global.backward(retain_graph=True)

            # 4) Alpha perceptron / fusion module backward
            loss_mix.backward()

            optim_apn.step()
            if loss_apan is not None:
                optim_apan.step()
            optim_global.step()
            optim_fusion.step()

            steps += 1
            running["loss_apn"] += loss_apn.item()
            running["loss_mix"] += loss_mix.item()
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
                    f"loss_mix={running['loss_mix']/denom:.4f} "
                    f"loss_global={running['loss_global']/denom:.4f} "
                    f"acc_apn={running['acc_apn']/denom:.2%} "
                    f"acc_global={running['acc_global']/denom:.2%} "
                    f"acc_apan_bin={running['acc_apan_bin']/denom:.2%} "
                    f"acc_apan_multi={running['acc_apan_multi']/denom:.2%}",
                    flush=True,
                )

        if (
            config.eval_interval
            and query_loader is not None
            and gallery_loader is not None
            and epoch % config.eval_interval == 0
        ):
            evaluate_reid(
                model=model,
                query_loader=query_loader,
                gallery_loader=gallery_loader,
                device=device,
                iqa_cache=iqa_cache,
                default_score=config.default_iqa_score,
                log_path=config.metrics_log_path,
                log_dir=config.metrics_log_dir,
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
                f"full_model_epoch_latest.pth",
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
    train_dataset, _, gallery_dataset, query_dataset = load_dataset(
        dataset_name=dataset_name,
        data_dir=data_dir,
        train_transform=train_transform,
        test_transform=test_transform,
        **dataset_kwargs,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    gallery_loader = DataLoader(gallery_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    query_loader = DataLoader(query_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, gallery_loader, query_loader


def train_full_workflow(
    dataset_name: str,
    data_dir: str,
    config: FullTrainConfig,
    **dataset_kwargs,
):
    train_loader, gallery_loader, query_loader = build_full_dataloaders(
        dataset_name,
        data_dir,
        **dataset_kwargs,
    )
    num_classes = _infer_num_classes(train_loader.dataset)
    model = GlobalReIDNetwork(num_classes=num_classes, shared_backbone=config.shared_backbone)
    return train_full_model(
        model,
        train_loader,
        config,
        query_loader=query_loader,
        gallery_loader=gallery_loader,
    )
