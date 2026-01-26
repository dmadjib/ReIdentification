"""
Main script for Global ReID Network
Train and evaluate the complete architecture: ResNet-50 + APN + APAN + IQA Fusion
"""

import torch
from src.dataset import load_dataset, get_transforms, download_datasets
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

    train_dataset, val_dataset, test_dataset, query_dataset = load_dataset(
        dataset_name="Market-1501",
        data_dir="datasets/Market-1501-v15.09.15"
    )
    
    # ============================================================
    # Step 2: Apply data transformations
    # ============================================================
    print("Step 2: Applying data transformations...")
    train_transform = get_transforms(training=True)
    test_transform = get_transforms(training=False)
    
    train_dataset.transform = train_transform
    val_dataset.transform = test_transform
    test_dataset.transform = test_transform
    query_dataset.transform = test_transform
    print("  Transformations applied\n")
    
    # ============================================================
    # Step 3: Initialize model
    # ============================================================
    print("Step 3: Initializing model...")
    model = initialize_model(device)
    
    # ============================================================
    # Step 4: Compute IQA scores for all images
    # ============================================================
    print("Step 4: Computing IQA scores for all images...")
    train_iqa_scores = compute_iqa_scores(train_dataset)
    val_iqa_scores = compute_iqa_scores(val_dataset)
    test_iqa_scores = compute_iqa_scores(test_dataset)
    query_iqa_scores = compute_iqa_scores(query_dataset)
    print(f"  IQA scores computed for all datasets\n")
    
    # ============================================================
    # Step 5: Train model with live statistics
    # ============================================================
    print("Step 5: Training model...")
    
    train_model(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_iqa_scores=train_iqa_scores,
        val_iqa_scores=val_iqa_scores,
        num_epochs=60,
        batch_size=32,
        lr=0.0003,
        weight_decay=5e-4,
        save_dir="checkpoints",
        device=device,
        log_interval=10,
        val_interval=5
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
        checkpoint_path=best_checkpoint,
        test_dataset=test_dataset,
        query_dataset=query_dataset,
        test_iqa_scores=test_iqa_scores,
        query_iqa_scores=query_iqa_scores,
        batch_size=32,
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

