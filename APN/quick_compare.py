"""
Quick comparison of 3 loss methods
"""
import torch
from torch.utils.data import DataLoader
from train import APNTrainer
from models.config import APNConfig
from utils.datasets import Market1501Dataset
from utils.transforms import get_train_transform, get_test_transform


def create_dataloaders(root, batch_size=32):
    """Create Market-1501 dataloaders"""
    train_transform = get_train_transform(APNConfig.INPUT_HEIGHT, APNConfig.INPUT_WIDTH)
    test_transform = get_test_transform(APNConfig.INPUT_HEIGHT, APNConfig.INPUT_WIDTH)
    
    train_dataset = Market1501Dataset(root, 'train', train_transform)
    query_dataset = Market1501Dataset(root, 'query', test_transform)
    gallery_dataset = Market1501Dataset(root, 'gallery', test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    query_loader = DataLoader(query_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    gallery_loader = DataLoader(gallery_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    num_classes = len(train_dataset.unique_pids)
    return train_loader, query_loader, gallery_loader, num_classes


def quick_train(loss_method, train_loader, query_loader, gallery_loader, num_classes):
    """Train quickly with one loss method"""
    print(f"\n{'='*60}")
    print(f"LOSS METHOD {loss_method}")
    print(f"{'='*60}")
    
    config = APNConfig()
    config.LOSS_METHOD = loss_method
    config.NUM_EPOCHS = 5  # Quick test
    config.SAVE_DIR = f'./checkpoints/quick_test_method_{loss_method}'
    
    trainer = APNTrainer(num_classes=num_classes, config=config)
    
    # Train just a few epochs
    best_mAP = 0
    best_rank1 = 0
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        metrics = trainer.train_epoch(train_loader)
        
        # Evaluate every 5 epochs
        if (epoch + 1) % 5 == 0:
            results = trainer.evaluate(query_loader, gallery_loader)
            if results['mAP'] > best_mAP:
                best_mAP = results['mAP']
                best_rank1 = results['Rank-1']
            print(f"  mAP: {results['mAP']:.2%}, Rank-1: {results['Rank-1']:.2%}")
    
    return {'mAP': best_mAP, 'rank1': best_rank1}


if __name__ == '__main__':
    print("Quick comparison of 3 loss methods\n")
    
    # Load data
    print("Loading Market-1501...")
    train_loader, query_loader, gallery_loader, num_classes = create_dataloaders(
        root='../datasets/Market-1501-v15.09.15',
        batch_size=32
    )
    print(f"Classes: {num_classes}\n")
    
    # Compare all 3 methods
    results = {}
    for method in [1, 2, 3]:
        results[method] = quick_train(method, train_loader, query_loader, gallery_loader, num_classes)
    
    # Show comparison
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    for method in [1, 2, 3]:
        print(f"Method {method}: mAP={results[method]['mAP']:.2%}, Rank-1={results[method]['rank1']:.2%}")
    
    # Best method
    best = max(results.items(), key=lambda x: x[1]['mAP'])
    print(f"\n🏆 Best: Method {best[0]} (mAP: {best[1]['mAP']:.2%})")
