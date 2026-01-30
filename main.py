"""
Main script for Global ReID Network
Train and evaluate the complete architecture: ResNet-50 + APN + APAN + IQA Fusion
"""

import torch
from torch.utils.data import DataLoader

from data_treatment.dataset import load_dataset, get_transforms, download_datasets
from src.model import initialize_model
from src.train import train_model
from src.evaluate import evaluate_model, select_best_model
from src.iqa import compute_iqa_scores


def main():
    """Main training and evaluation pipeline"""
    
    print("\n" + "=" * 60)
    print("GLOBAL REID NETWORK - TRAINING & EVALUATION PIPELINE")
    print("=" * 60 + "\n")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")
    
    # ============================================================
    # Step 1: Load datasets
    # ============================================================
    print("Step 1: Loading datasets...")
    download_datasets()

    # ============================================================
    # Step 2: Apply data transformations
    # ============================================================
    print("Step 2: Preparing data transformations...")
    train_transform = get_transforms(training=True)
    test_transform = get_transforms(training=False)
    
    train_dataset, val_dataset, test_dataset, query_dataset = load_dataset(
        dataset_name="Market-1501",
        data_dir="datasets/Market-1501-v15.09.15",
        train_transform=train_transform,
        test_transform=test_transform,
        attr_mat_path="datasets/market_attribute.mat",
        attr_split="train"
    )
    print("  Transformations applied via dataset loading\n")
    
    # ============================================================
    # Step 3: Initialize model
    # ============================================================
    print("Step 3: Initializing model...")
    # Get num_classes from the training dataset
    # train_dataset is a Subset of a ReIDDataset
    num_classes = len(train_dataset.dataset.unique_pids)
    print(f"  Number of classes: {num_classes}")
    model = initialize_model(num_classes, device)
    
    # ============================================================
    # Step 4: Compute IQA scores for all images
    # ============================================================
    print("Step 4: Computing IQA scores for all images...")
    train_iqa_scores = compute_iqa_scores(train_dataset)
    print(f"  IQA scores computed for all datasets\n")
    # ============================================================
    # Step 5: Préparer les DataLoader et entraîner le modèle
    # ============================================================
    print("Step 5: Training model...")
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
    query_loader = DataLoader(query_dataset, batch_size=8, shuffle=False, num_workers=0)
    train_model(
        model=model,
        train_loader=train_loader,
        # val_loader=val_loader,
        num_epochs_branches=50,
        num_epochs_fusion=50,
        lr=0.0003,
        save_dir="checkpoints",
        device=device,
        skip_phase1=False
    )
    
    # ============================================================
    # Step 6: Select best model
    # ============================================================
    print("Step 6: Selecting best model...")
    best_checkpoint = select_best_model(save_dir="checkpoints")
    print(f"  Best model: {best_checkpoint}\n")
    
    # ============================================================
    # Step 7: Evaluate on test set
    # ============================================================
    print("Step 7: Evaluating on test set...")
    results = evaluate_model(
        test_loader=test_loader,
        query_loader=query_loader,
        checkpoint_path=best_checkpoint,
        device=device
    )
    
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"mAP: {results['mAP']:.2%}")
    print(f"Rank-1: {results['cmc'][0]:.2%}")
    print(f"Rank-5: {results['cmc'][4]:.2%}")
    print(f"Rank-10: {results['cmc'][9]:.2%}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

