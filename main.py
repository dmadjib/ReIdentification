"""
Orchestrate the complete training/evaluation pipeline.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict

import torch

from src.Training_evaluation.train import (
    APNBranchModel,
    APANBranchModel,
    BranchTrainConfig,
    build_branch_dataloaders,
    train_apn_branch,
    train_apan_branch,
)
from src.Training_evaluation.train_2 import (
    FullTrainConfig,
    build_full_dataloaders,
    train_full_model,
)
from src.Model.model import GlobalReIDNetwork


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _save_summary(path: str, payload: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def _load_best_metrics(log_path: str) -> dict:
    if not log_path or not os.path.exists(log_path):
        return {}
    best = {}
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            scope = rec.get("scope")
            if scope == "apn":
                best.setdefault(scope, {})
                best[scope]["rank1"] = max(best[scope].get("rank1", 0.0), rec.get("rank1", 0.0))
                best[scope]["mAP"] = max(best[scope].get("mAP", 0.0), rec.get("mAP", 0.0))
            elif scope == "global":
                best.setdefault(scope, {})
                best[scope]["rank1"] = max(best[scope].get("rank1", 0.0), rec.get("rank1", 0.0))
                best[scope]["mAP"] = max(best[scope].get("mAP", 0.0), rec.get("mAP", 0.0))
            elif scope == "apan":
                best.setdefault(scope, {})
                best[scope]["acc_bin"] = max(best[scope].get("acc_bin", 0.0), rec.get("acc_bin", 0.0))
                best[scope]["acc_multi"] = max(best[scope].get("acc_multi", 0.0), rec.get("acc_multi", 0.0))
    return best


def main():
    start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataset config (edit as needed)
    dataset_name = "Market-1501"
    data_dir = "datasets/Market-1501-v15.09.15"
    attr_mat_path = "datasets/market_attribute.mat"
    attr_split = "train"

    # Logging
    metrics_dir = "runs/metrics"
    os.makedirs(metrics_dir, exist_ok=True)

    # Branch training config
    branch_cfg = BranchTrainConfig(
        epochs=50,
        lr=3e-4,
        save_dir="checkpoints",
        eval_interval=5,
        metrics_log_dir=metrics_dir,
    )

    # Global training config - optimized for best Rank-1/mAP
    full_cfg = FullTrainConfig(
        epochs=120,  # More epochs for convergence
        lr=3.5e-4,   # Bag of Tricks recommended LR
        weight_decay=5e-4,  # Regularization
        save_dir="checkpoints",
        eval_interval=5,  # Evaluate every 5 epochs
        use_iqa_cache=True,
        iqa_cache_path="iqa_cache.npy",
        load_pretrained_branches=False,  # Train from scratch for best results
        apn_checkpoint_path="checkpoints/apn_branch_final.pth",
        apan_checkpoint_path="checkpoints/apan_branch_final.pth",
        freeze_epochs=0,
        branch_lr_scale=0.1,
        metrics_log_dir=metrics_dir,
        # ReID-specific hyperparameters
        warmup_epochs=10,
        triplet_margin=0.3,
        triplet_weight=1.0,
        label_smoothing=0.1,
    )

    # --- APN/APAN branch training (COMMENTED OUT - using end-to-end training) ---
    # train_loader, val_loader, gallery_loader, query_loader = build_branch_dataloaders(
    #     dataset_name=dataset_name,
    #     data_dir=data_dir,
    #     attr_mat_path=attr_mat_path,
    #     attr_split=attr_split,
    # )
    # num_classes = len(train_loader.dataset.dataset.unique_pids)
    #
    # apn_model = APNBranchModel(num_classes=num_classes).to(device)
    # apan_model = APANBranchModel().to(device)
    #
    # train_apn_branch(
    #     apn_model,
    #     train_loader,
    #     branch_cfg,
    #     query_loader=query_loader,
    #     gallery_loader=gallery_loader,
    # )
    # train_apan_branch(
    #     apan_model,
    #     train_loader,
    #     branch_cfg,
    #     val_loader=val_loader,
    # )

    # --- Global training ---
    train_loader_full, gallery_loader_full, query_loader_full = build_full_dataloaders(
        dataset_name=dataset_name,
        data_dir=data_dir,
        attr_mat_path=attr_mat_path,
        attr_split=attr_split,
    )
    num_classes_full = len(train_loader_full.dataset.dataset.unique_pids)
    global_model = GlobalReIDNetwork(num_classes=num_classes_full, shared_backbone=full_cfg.shared_backbone)
    train_full_model(
        global_model,
        train_loader_full,
        full_cfg,
        query_loader=query_loader_full,
        gallery_loader=gallery_loader_full,
    )

    # --- Stats summary ---
    duration = time.time() - start
    stats = {
        "duration_sec": duration,
        "params": {
            "apn_branch": _count_params(apn_model),
            "apan_branch": _count_params(apan_model),
            "global_model": _count_params(global_model),
            "global_backbone_apn": _count_params(global_model.backbone_apn),
            "global_backbone_apan": _count_params(global_model.backbone_apan),
        },
        "configs": {
            "branch": asdict(branch_cfg),
            "global": asdict(full_cfg),
        },
        "best_metrics": {
            "apn": _load_best_metrics(os.path.join(metrics_dir, "apn.jsonl")).get("apn", {}),
            "apan": _load_best_metrics(os.path.join(metrics_dir, "apan.jsonl")).get("apan", {}),
            "global": _load_best_metrics(os.path.join(metrics_dir, "global.jsonl")).get("global", {}),
        },
    }

    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(stats, indent=2))
    _save_summary(os.path.join(metrics_dir, "summary.json"), stats)


if __name__ == "__main__":
    main()
