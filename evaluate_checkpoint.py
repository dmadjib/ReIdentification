#!/usr/bin/env python3
"""Evaluate a saved checkpoint on the test/query sets (standalone Step 7).

Usage:
  python scripts/evaluate_checkpoint.py --checkpoint checkpoints/global_reid_final.pth
"""
import os
import torch
from torch.utils.data import DataLoader

from src.dataset import load_dataset, get_transforms, download_datasets
from src.evaluate import evaluate_model


def main():
    # Launch variables
    CHECKPOINT = 'checkpoints/global_reid_final.pth'
    DATA_DIR = 'datasets/Market-1501-v15.09.15'
    BATCH_SIZE = 32
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    CACHE_DIR = 'cache'

    print(f"Device: {DEVICE}")

    # Check for cache existence BEFORE loading datasets
    ckpt_name = os.path.splitext(os.path.basename(CHECKPOINT))[0]
    gallery_cache = os.path.join(CACHE_DIR, f"{ckpt_name}_gallery.npz")
    query_cache = os.path.join(CACHE_DIR, f"{ckpt_name}_query.npz")
    
    use_cache = True
    cache_exists = os.path.exists(gallery_cache) and os.path.exists(query_cache)

    if use_cache and cache_exists:
        print("\n[INFO] Found existing cache files for gallery and query features.")
        print(f"       Gallery: {gallery_cache}")
        print(f"       Query:   {query_cache}")
        print("[INFO] Skipping dataset loading and extraction steps.")
        test_loader = None
        query_loader = None
    else:
        print("\n[INFO] Cache not found or incomplete. Loading datasets...")
        download_datasets()
        
        train_transform = get_transforms(training=True)
        test_transform = get_transforms(training=False)

        _, _, test_dataset, query_dataset = load_dataset(
            dataset_name="Market-1501",
            data_dir=DATA_DIR,
            train_transform=train_transform,
            test_transform=test_transform,
            attr_mat_path="datasets/market_attribute.mat",
            attr_split="train"
        )
        # Higher batch size for inference
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
        query_loader = DataLoader(query_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # Run evaluation
    evaluate_model(
        checkpoint_path=CHECKPOINT,
        test_loader=test_loader,
        query_loader=query_loader,
        device=DEVICE,
        verbose=True,
        use_cache=use_cache,
        cache_dir=CACHE_DIR
    )

    print("\nEvaluation finished.")


if __name__ == '__main__':
    main()
