#!/usr/bin/env python3
"""Evaluate a saved checkpoint on the test/query sets (standalone Step 7).

Usage:
  python scripts/evaluate_checkpoint.py --checkpoint checkpoints/global_reid_final.pth
"""
import argparse
import torch
from torch.utils.data import DataLoader

from src.dataset import load_dataset, get_transforms, download_datasets
from src.evaluate import evaluate_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', '-c', default='checkpoints/global_reid_final.pth')
    parser.add_argument('--data-dir', default='datasets/Market-1501-v15.09.15')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--verbose', '-v', action='store_true', help='Print extra debug info')
        parser.add_argument('--use-cache', action='store_true', help='Use cached features if available / save caches')
        parser.add_argument('--cache-dir', default='cache', help='Directory to store/load feature caches')
        parser.add_argument('--cache-format', choices=['npz','pt'], default='npz', help='Cache file format')
    args = parser.parse_args()

    print(f"Device: {args.device}")

    # Ensure datasets are available (function is safe if already present)
    download_datasets()

    train_transform = get_transforms(training=True)
    test_transform = get_transforms(training=False)

    train_dataset, val_dataset, test_dataset, query_dataset = load_dataset(
        dataset_name="Market-1501",
        data_dir=args.data_dir,
        train_transform=train_transform,
        test_transform=test_transform,
        attr_mat_path="datasets/market_attribute.mat",
        attr_split="train"
    )

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    query_loader = DataLoader(query_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if args.verbose:
        print(f"Checkpoint: {args.checkpoint}")
        try:
            ckpt = torch.load(args.checkpoint, map_location='cpu')
            keys = list(ckpt.get('model_state_dict', ckpt).keys())
            print(f"  Checkpoint contains {len(keys)} keys, sample keys: {keys[:10]}")
        except Exception as e:
            print(f"  Could not read checkpoint: {e}")

    results = evaluate_model(
        test_loader=test_loader,
        query_loader=query_loader,
        checkpoint_path=args.checkpoint,
        device=args.device
            verbose=args.verbose,
            use_cache=args.use_cache,
            cache_dir=args.cache_dir,
            cache_format=args.cache_format
    )

    if args.verbose:
        qf = results.get('query_features')
        gf = results.get('gallery_features')
        if qf is not None:
            print(f"  Query features shape: {qf.shape}")
        if gf is not None:
            print(f"  Gallery features shape: {gf.shape}")

    print("\nEvaluation finished.")


if __name__ == '__main__':
    main()
