"""
Loss functions for APN training
Based on Khan et al. (2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class APNLoss(nn.Module):
    """
    Combined loss for APN training
    
    The loss consists of:
    1. Cross-Entropy Loss for global feature classification
    2. Cross-Entropy Loss for each part feature classification
    3. Optional: Triplet Loss for metric learning
    """
    
    def __init__(self, num_parts=6, use_triplet=False, triplet_margin=0.3):
        """
        Initialize APN Loss
        
        Args:
            num_parts (int): Number of parts in the model
            use_triplet (bool): Whether to use triplet loss
            triplet_margin (float): Margin for triplet loss
        """
        super(APNLoss, self).__init__()
        
        self.num_parts = num_parts
        self.use_triplet = use_triplet
        
        self.cross_entropy = nn.CrossEntropyLoss()
        
        if use_triplet:
            self.triplet_loss = nn.TripletMarginLoss(margin=triplet_margin)
    
    def forward(self, outputs, labels):
        """
        Compute APN loss
        
        Args:
            outputs (dict): Model outputs containing logits and features
            labels (torch.Tensor): Ground truth labels
        
        Returns:
            dict: Dictionary with total loss and individual loss components
        """
        # Global classification loss
        global_loss = self.cross_entropy(outputs['global_logits'], labels)
        
        # Part-level classification losses
        part_losses = []
        for part_logits in outputs['part_logits']:
            part_loss = self.cross_entropy(part_logits, labels)
            part_losses.append(part_loss)
        
        # Average part losses
        avg_part_loss = sum(part_losses) / len(part_losses)
        
        # Total loss
        total_loss = global_loss + avg_part_loss
        
        loss_dict = {
            'total': total_loss,
            'global': global_loss,
            'part': avg_part_loss
        }
        
        # Optional triplet loss
        if self.use_triplet and 'global_feat' in outputs:
            # Triplet loss requires anchor, positive, negative
            # This is a simplified version - in practice, you'd need proper mining
            triplet_loss = torch.tensor(0.0, device=total_loss.device)
            loss_dict['triplet'] = triplet_loss
        
        return loss_dict


class TripletLoss(nn.Module):
    """
    Triplet Loss for metric learning
    """
    
    def __init__(self, margin=0.3):
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, anchor, positive, negative):
        """
        Compute triplet loss
        
        Args:
            anchor: Anchor features [B, D]
            positive: Positive features [B, D]
            negative: Negative features [B, D]
        """
        pos_dist = F.pairwise_distance(anchor, positive)
        neg_dist = F.pairwise_distance(anchor, negative)
        
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()
