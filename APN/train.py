"""
Training script for APN model - Khan et al. (2023)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os

from models import build_apn_model
from models.losses import APNLossMethod1, APNLossMethod2, APNLossMethod3
from models.config import APNConfig
from utils import get_train_transform, evaluate_ranking, extract_features_batch


class APNTrainer:
    """
    Trainer class for APN model
    """
    
    def __init__(self, num_classes, config=None):
        """
        Initialize trainer
        
        Args:
            num_classes (int): Number of person identities
            config: Configuration object (default: APNConfig)
        """
        self.config = config or APNConfig()
        self.num_classes = num_classes
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Build model
        self.model = build_apn_model(
            num_classes=num_classes,
            num_parts=self.config.NUM_PARTS,
            feature_dim=self.config.FEATURE_DIM,
            pretrained=self.config.PRETRAINED
        )
        self.model = self.model.to(self.device)
        
        # Loss function - select based on config
        loss_methods = {
            1: APNLossMethod1,
            2: APNLossMethod2,
            3: APNLossMethod3
        }
        
        loss_method = self.config.LOSS_METHOD
        if loss_method not in loss_methods:
            raise ValueError(f"Invalid LOSS_METHOD: {loss_method}. Must be 1, 2, or 3.")
        
        print(f"Using Loss Method {loss_method}")
        
        if loss_method == 1:
            self.criterion = APNLossMethod1(
                num_parts=self.config.NUM_PARTS,
                use_triplet=self.config.USE_TRIPLET_LOSS,
                margin=self.config.TRIPLET_MARGIN,
                weight=self.config.TRIPLET_WEIGHT
            )
        elif loss_method == 2:
            self.criterion = APNLossMethod2(
                num_parts=self.config.NUM_PARTS
            )
        else:  # loss_method == 3
            self.criterion = APNLossMethod3(
                num_parts=self.config.NUM_PARTS
            )
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.config.STEP_SIZE,
            gamma=self.config.GAMMA
        )
        
        # Training state
        self.current_epoch = 0
        self.best_mAP = 0.0
        
        # Create checkpoint directory
        os.makedirs(self.config.SAVE_DIR, exist_ok=True)
    
    def train_epoch(self, train_loader):
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
        
        Returns:
            dict: Training metrics
        """
        self.model.train()
        
        total_loss = 0.0
        total_part_loss = 0.0
        total_triplet_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0
        
        for batch_idx, batch_data in enumerate(train_loader):
            # Handle both 2-tuple (images, labels) and 4-tuple (images, labels, camids, paths)
            if len(batch_data) == 2:
                images, labels = batch_data
            else:
                images, labels = batch_data[0], batch_data[1]
            
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            
            # Compute loss
            loss_dict = self.criterion(outputs, labels)
            loss = loss_dict['total']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Accumulate metrics
            total_loss += loss.item()
            
            # Track specific loss components based on loss_dict keys
            if 'part' in loss_dict:
                total_part_loss += loss_dict['part'].item()
            if 'triplet' in loss_dict:
                total_triplet_loss += loss_dict['triplet'].item()
            num_batches += 1
            
            # Compute accuracy (average predictions across parts)
            with torch.no_grad():
                if 'part_logits' in outputs:
                    # Average logits across all parts
                    avg_logits = torch.stack(outputs['part_logits'], dim=0).mean(dim=0)
                    _, predicted = avg_logits.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)
            
            # Print progress
            if (batch_idx + 1) % 50 == 0:
                current_acc = 100.0 * correct / total if total > 0 else 0.0
                log_str = (f"  Batch [{batch_idx + 1}/{len(train_loader)}] "
                          f"Loss: {loss.item():.4f}")
                
                # Show different loss components based on what's available
                if 'part' in loss_dict:
                    log_str += f" Part: {loss_dict['part'].item():.4f}"
                if 'ce' in loss_dict:
                    log_str += f" CE: {loss_dict['ce'].item():.4f}"
                if 'local' in loss_dict:
                    log_str += f" Local: {loss_dict['local'].item():.4f}"
                if 'global' in loss_dict:
                    log_str += f" Global: {loss_dict['global'].item():.4f}"
                if 'triplet' in loss_dict:
                    log_str += f" Triplet: {loss_dict['triplet'].item():.4f}"
                log_str += f" Acc: {current_acc:.2f}%"
                print(log_str)
        
        # Average metrics
        metrics = {
            'loss': total_loss / num_batches,
            'accuracy': 100.0 * correct / total if total > 0 else 0.0
        }
        
        # Add method-specific metrics
        if total_part_loss > 0:
            metrics['part_loss'] = total_part_loss / num_batches
        if total_triplet_loss > 0:
            metrics['triplet_loss'] = total_triplet_loss / num_batches
        
        return metrics
    
    def evaluate(self, query_loader, gallery_loader):
        """
        Evaluate on query and gallery sets
        
        Args:
            query_loader: Query data loader
            gallery_loader: Gallery data loader
        
        Returns:
            dict: Evaluation metrics
        """
        self.model.eval()
        
        print("  Extracting query features...")
        query_features, query_labels, query_cams = extract_features_batch(
            self.model, query_loader, self.device
        )
        
        print("  Extracting gallery features...")
        gallery_features, gallery_labels, gallery_cams = extract_features_batch(
            self.model, gallery_loader, self.device
        )
        
        print("  Computing distance matrix...")
        from utils.evaluation import compute_distance_matrix
        dist_matrix = compute_distance_matrix(
            query_features, gallery_features, metric='euclidean'
        )
        
        print("  Evaluating ranking...")
        metrics = evaluate_ranking(
            dist_matrix,
            query_labels.numpy(),
            gallery_labels.numpy(),
            query_cams.numpy() if query_cams is not None else None,
            gallery_cams.numpy() if gallery_cams is not None else None
        )
        
        return metrics
    
    def train(self, train_loader, query_loader=None, gallery_loader=None):
        """
        Full training loop
        
        Args:
            train_loader: Training data loader
            query_loader: Query data loader for evaluation (optional)
            gallery_loader: Gallery data loader for evaluation (optional)
        """
        print("\n" + "=" * 60)
        print("Starting APN Training")
        print("=" * 60)
        self.config.display()
        
        for epoch in range(self.current_epoch, self.config.NUM_EPOCHS):
            self.current_epoch = epoch
            
            print(f"\nEpoch [{epoch + 1}/{self.config.NUM_EPOCHS}]")
            print("-" * 60)
            
            # Train
            start_time = time.time()
            train_metrics = self.train_epoch(train_loader)
            epoch_time = time.time() - start_time
            
            print(f"\n  Training metrics:")
            print(f"    Loss: {train_metrics['loss']:.4f}")
            
            # Show loss components based on what's available
            if 'part_loss' in train_metrics:
                print(f"    Part Loss: {train_metrics['part_loss']:.4f}")
            if 'triplet_loss' in train_metrics:
                print(f"    Triplet Loss: {train_metrics['triplet_loss']:.4f}")
            
            print(f"    Accuracy: {train_metrics['accuracy']:.2f}%")
            print(f"    Time: {epoch_time:.2f}s")
            
            # Update learning rate
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            print(f"    Learning Rate: {current_lr:.6f}")
            
            # Evaluate
            if (query_loader is not None and gallery_loader is not None and
                (epoch + 1) % self.config.EVAL_STEP == 0):
                
                print(f"\n  Evaluating...")
                eval_metrics = self.evaluate(query_loader, gallery_loader)
                
                print(f"\n  Evaluation metrics:")
                print(f"    mAP: {eval_metrics['mAP']:.4f}")
                print(f"    Rank-1: {eval_metrics['Rank-1']:.4f}")
                print(f"    Rank-5: {eval_metrics['Rank-5']:.4f}")
                print(f"    Rank-10: {eval_metrics['Rank-10']:.4f}")
                
                # Save best model
                if eval_metrics['mAP'] > self.best_mAP:
                    self.best_mAP = eval_metrics['mAP']
                    self.save_checkpoint('best_model.pth', eval_metrics)
                    print(f"    Best model saved! mAP: {self.best_mAP:.4f}")
            
            # Save checkpoint periodically
            if (epoch + 1) % 20 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pth')
        
        print("\n" + "=" * 60)
        print(f"Training completed! Best mAP: {self.best_mAP:.4f}")
        print("=" * 60)
    
    def save_checkpoint(self, filename, metrics=None):
        """
        Save model checkpoint
        
        Args:
            filename (str): Checkpoint filename
            metrics (dict): Evaluation metrics (optional)
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_mAP': self.best_mAP,
            'config': self.config
        }
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        filepath = os.path.join(self.config.SAVE_DIR, filename)
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filepath):
        """
        Load model checkpoint
        
        Args:
            filepath (str): Path to checkpoint file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_mAP = checkpoint['best_mAP']
        
        print(f"Checkpoint loaded: epoch {self.current_epoch}, mAP {self.best_mAP:.4f}")
