#!/usr/bin/env python3
"""Evaluate a saved checkpoint on the test/query sets (standalone Step 7).

Usage:
  python scripts/evaluate_checkpoint.py --checkpoint checkpoints/global_reid_final.pth
"""
import torch
from torch.utils.data import DataLoader

from src.dataset import load_dataset, get_transforms, download_datasets
from src.evaluate import evaluate_model


def main():
    # Launch variables (replace these values as needed)
    CHECKPOINT = 'checkpoints/global_reid_final.pth'
    DATA_DIR = 'datasets/Market-1501-v15.09.15'
    BATCH_SIZE = 8
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    VERBOSE = False
    USE_CACHE = False
    CACHE_DIR = 'cache'
    CACHE_FORMAT = 'npy'  # options: 'npz', 'npy', 'pt'

    print(f"Device: {DEVICE}")

    # Ensure datasets are available (function is safe if already present)
    download_datasets()

    train_transform = get_transforms(training=True)
    test_transform = get_transforms(training=False)

    train_dataset, val_dataset, test_dataset, query_dataset = load_dataset(
        dataset_name="Market-1501",
        data_dir=DATA_DIR,
        train_transform=train_transform,
        test_transform=test_transform,
        attr_mat_path="datasets/market_attribute.mat",
        attr_split="train"
    )

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    query_loader = DataLoader(query_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    if VERBOSE:
        print(f"Checkpoint: {CHECKPOINT}")
        try:
            ckpt = torch.load(CHECKPOINT, map_location='cpu')
            keys = list(ckpt.get('model_state_dict', ckpt).keys())
            print(f"  Checkpoint contains {len(keys)} keys, sample keys: {keys[:10]}")
        except Exception as e:
            print(f"  Could not read checkpoint: {e}")

    results = evaluate_model(
        test_loader=test_loader,
        query_loader=query_loader,
        checkpoint_path=CHECKPOINT,
        device=DEVICE,
        verbose=VERBOSE,
        use_cache=USE_CACHE,
        cache_dir=CACHE_DIR,
        cache_format=CACHE_FORMAT,
    )

    if VERBOSE:
        qf = results.get('query_features')
        gf = results.get('gallery_features')
        if qf is not None:
            print(f"  Query features shape: {qf.shape}")
        if gf is not None:
            print(f"  Gallery features shape: {gf.shape}")

    print("\nEvaluation finished.")


if __name__ == '__main__':
    main()
