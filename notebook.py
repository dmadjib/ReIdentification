#!/usr/bin/env python
"""
Main entry point for APN Training and Evaluation.
Reorganized version of the training notebook.
"""

import os

import torch
import gdown
from torch.utils.data import DataLoader

from src.APN.models.config import APNConfig
from src.APN.utils.transforms import APNTransform
from src.APN.utils.datasets import Market1501Dataset, collate_fn_reid
from src.APN.train import APNTrainer

def download_datasets():
    """Download and extract required datasets"""
    os.makedirs("datasets", exist_ok=True)

    # Market-1501
    market_id = "0B8-rUzbwVRk0c054eEozWG9COHM"
    market_path = "datasets/market1501.zip"
    if not os.path.exists('datasets/Market-1501-v15.09.15'):
        gdown.cached_download(url=f"https://drive.google.com/uc?id={market_id}", 
                             path=market_path, postprocess=gdown.extractall)

    # DukeMTMC-reID
    duke_id = "1jjE85dRCMOgRtvJ5RQV9-Afs-2_5dY3O"
    duke_path = "datasets/dukemtmc-reid.zip"
    if not os.path.exists('datasets/DukeMTMC-reID'):
        gdown.cached_download(url=f"https://drive.google.com/uc?id={duke_id}", 
                             path=duke_path, postprocess=gdown.extractall)

    # PETA
    peta_img_id = "1tee-eNyo9jXY7OY1Aa6bFmHCLVb3ajS9"
    peta_lbl_id = "1zzdhzDa41DKcoAhyD7ZydrxjBwAPbIWG"
    if not os.path.exists('datasets/images'):  # PETA extraction folder
        gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_img_id}", 
                             path="datasets/peta.zip", postprocess=gdown.extractall)
        gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_lbl_id}", 
                             path="datasets/peta_labels.mat")

    # TODO : Importer labels attributs DukeMTMC-reID
    # TODO : Importer labels attributs Market-1501

def run_training_pipeline():
    """Main training and evaluation orchestration"""
    config = APNConfig()
    config.display()

    print(f"\nCUDA Available: {torch.cuda.is_available()}")

    # 1. Prepare Datasets
    dataset_root = 'datasets/Market-1501-v15.09.15'
    
    train_tf = APNTransform(is_train=True, config=config)
    test_tf = APNTransform(is_train=False, config=config)

    train_ds = Market1501Dataset(dataset_root, subset='train', transform=train_tf)
    query_ds = Market1501Dataset(dataset_root, subset='query', transform=test_tf)
    gallery_ds = Market1501Dataset(dataset_root, subset='gallery', transform=test_tf)

    # 2. Prepare Loaders
    loader_kwargs = {
        'batch_size': config.BATCH_SIZE,
        'num_workers': 0,
        'collate_fn': collate_fn_reid
    }
    
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    query_loader = DataLoader(query_ds, shuffle=False, **loader_kwargs)
    gallery_loader = DataLoader(gallery_ds, shuffle=False, **loader_kwargs)

    # 3. Initialize Trainer
    num_classes = len(train_ds.unique_pids)
    trainer = APNTrainer(num_classes=num_classes, config=config)
    print(f"\nTrainer initialized with {num_classes} classes")

    # 4. Train
    trainer.train(train_loader, query_loader, gallery_loader)

    # 5. Final Evaluation
    best_model_path = os.path.join(config.SAVE_DIR, 'best_model.pth')
    if os.path.exists(best_model_path):
        trainer.load_checkpoint(best_model_path)
        print("\nFinal evaluation with best model:")
        metrics = trainer.evaluate(query_loader, gallery_loader)
        
        print("\nFinal Results:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k:8s}: {v*100:.2f}%")
    
    # 6. Save Final
    trainer.save_checkpoint('apn_market1501_final.pth')
    print(f"Final model saved in {config.SAVE_DIR}")


if __name__ == "__main__":
    download_datasets()
    run_training_pipeline()
