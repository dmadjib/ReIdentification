"""
Training functions for Global ReID Network
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import time
import os

from .model import GlobalReIDNetwork
from .iqa import get_iqa


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=100,
    lr=0.0003,
    weight_decay=5e-4,
    save_dir="checkpoints",
    device="cuda"
):
    """Train the global ReID model"""
    print("\n" + "=" * 60)
    print("Training Global ReID Network")
    print("=" * 60)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Define loss functions
    # Triplet loss for ReID
    triplet_loss = nn.TripletMarginLoss(margin=0.3, p=2)
    # Cross entropy for ID classification
    id_loss = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.1)
    
    # Mixed precision training
    scaler = GradScaler()
    
    # Training loop
    best_accuracy = 0.0
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()
        
        print(f"\nEpoch [{epoch}/{num_epochs}]")
        
        for batch_idx, (images, pids, camids, img_paths) in enumerate(train_loader):
            images = images.to(device)
            pids = pids.to(device)
            
            # Compute IQA scores for batch
            iqa_scores = []
            for img_path in img_paths:
                try:
                    iqa = get_iqa(img_path)
                except:
                    iqa = 0.7  # Default
                iqa_scores.append(iqa)
            iqa_scores = torch.tensor(iqa_scores, dtype=torch.float32).to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with mixed precision
            with autocast():
                features = model(images, iqa_score=iqa_scores)
                
                # Compute triplet loss (simplified - need positive/negative mining)
                # Here we just compute center loss or use batch all triplets
                loss = torch.tensor(0.0, device=device, requires_grad=True)
                
                # Simple batch all triplet loss
                batch_size = features.size(0)
                for i in range(batch_size):
                    anchor = features[i]
                    anchor_pid = pids[i]
                    
                    # Find positive (same ID)
                    pos_mask = (pids == anchor_pid) & (torch.arange(batch_size, device=device) != i)
                    if pos_mask.any():
                        positive = features[pos_mask][0]
                        
                        # Find negative (different ID)
                        neg_mask = pids != anchor_pid
                        if neg_mask.any():
                            negative = features[neg_mask][0]
                            
                            loss = loss + triplet_loss(anchor.unsqueeze(0), 
                                                      positive.unsqueeze(0), 
                                                      negative.unsqueeze(0))
                
                loss = loss / batch_size
            
            # Backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        # Scheduler step
        scheduler.step()
        
        # Epoch summary
        avg_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - start_time
        print(f"\nEpoch [{epoch}/{num_epochs}] completed in {elapsed:.1f}s")
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(save_dir, f"global_reid_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")
    
    # Save final model
    final_path = os.path.join(save_dir, "global_reid_final.pth")
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, final_path)
    print(f"\nTraining completed! Final model saved: {final_path}")
    
    return model
