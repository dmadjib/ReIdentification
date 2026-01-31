"""
Quick smoke test: 1 epoch on tiny subsets for APN/APAN and global training.
"""

from __future__ import annotations

import os
import random

import torch
from torch.utils.data import DataLoader, Subset

from src.Training_evaluation.train import (
    APNBranchModel,
    APANBranchModel,
    BranchTrainConfig,
    train_apn_branch,
    train_apan_branch,
)
from src.Training_evaluation.train_2 import (
    FullTrainConfig,
    train_full_model,
)
from src.data_treatment.dataset import get_transforms, load_dataset
from src.Training_evaluation.utils import _infer_num_classes
from src.Model.model import GlobalReIDNetwork


def _make_subset(dataset, n: int, seed: int = 0):
    n = min(n, len(dataset))
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    return Subset(dataset, indices[:n])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset_name = "Market-1501"
    data_dir = "datasets/Market-1501-v15.09.15"
    attr_mat_path = "datasets/market_attribute.mat"
    attr_split = "train"

    train_transform = get_transforms(training=True)
    test_transform = get_transforms(training=False)
    train_ds, _, gallery_ds, query_ds = load_dataset(
        dataset_name=dataset_name,
        data_dir=data_dir,
        train_transform=train_transform,
        test_transform=test_transform,
        attr_mat_path=attr_mat_path,
        attr_split=attr_split,
    )

    train_ds = _make_subset(train_ds, 16, seed=1)
    gallery_ds = _make_subset(gallery_ds, 16, seed=2)
    query_ds = _make_subset(query_ds, 8, seed=3)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    gallery_loader = DataLoader(gallery_ds, batch_size=4, shuffle=False, num_workers=0)
    query_loader = DataLoader(query_ds, batch_size=4, shuffle=False, num_workers=0)

    num_classes = _infer_num_classes(train_ds)

    # Branch smoke test
    apn_model = APNBranchModel(num_classes=num_classes).to(device)
    apan_model = APANBranchModel().to(device)
    branch_cfg = BranchTrainConfig(epochs=1, eval_interval=1, save_every=0, log_interval=1)
    train_apn_branch(apn_model, train_loader, branch_cfg, query_loader=query_loader, gallery_loader=gallery_loader)
    train_apan_branch(apan_model, train_loader, branch_cfg, val_loader=train_loader)

    # Global smoke test
    global_model = GlobalReIDNetwork(num_classes=num_classes).to(device)
    full_cfg = FullTrainConfig(
        epochs=1,
        eval_interval=1,
        save_every=0,
        use_iqa_cache=False,
        default_iqa_score=0.7,
    )
    train_full_model(global_model, train_loader, full_cfg, query_loader=query_loader, gallery_loader=gallery_loader)

    print("Smoke test completed.")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    main()
