"""
Loss functions for APN training - Khan et al. (2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class APNLoss(nn.Module):
    """
    Combined loss for APN training - Khan et al. (2023)
    
    The loss consists of:
    1. Cross-Entropy Loss for each part feature classification
    2. Triplet Loss for metric learning (with batch hard mining)
    """
    
    def __init__(self, num_parts=6, use_triplet=False, triplet_margin=0.3, triplet_weight=1.0):
        """
        Initialize APN Loss
        
        Args:
            num_parts (int): Number of parts in the model
            use_triplet (bool): Whether to use triplet loss
            triplet_margin (float): Margin for triplet loss
            triplet_weight (float): Weight for triplet loss component
        """
        super(APNLoss, self).__init__()
        
        self.num_parts = num_parts
        self.use_triplet = use_triplet
        self.triplet_margin = triplet_margin
        self.triplet_weight = triplet_weight
        
        self.cross_entropy = nn.CrossEntropyLoss()
    
    def forward(self, outputs, labels):
        """
        Compute APN loss
        
        Args:
            outputs (dict): Model outputs containing logits and features
            labels (torch.Tensor): Ground truth labels
        
        Returns:
            dict: Dictionary with total loss and individual loss components
        """
        # Part-level classification losses
        part_losses = []
        for part_logits in outputs['part_logits']:
            part_loss = self.cross_entropy(part_logits, labels)
            part_losses.append(part_loss)
        
        # Average part losses
        avg_part_loss = sum(part_losses) / len(part_losses)
        
        # Total loss starts with classification
        total_loss = avg_part_loss
        
        loss_dict = {
            'total': total_loss,
            'part': avg_part_loss
        }
        
        # Triplet loss with batch hard mining
        if self.use_triplet and 'part_feats' in outputs:
            # Use concatenated part features for triplet loss
            part_feats_concat = torch.cat(outputs['part_feats'], dim=1)
            part_feats_concat = F.normalize(part_feats_concat, p=2, dim=1)

            triplet_loss = self._batch_hard_triplet_loss(part_feats_concat, labels)
            
            # Add triplet loss to total with weight
            total_loss = total_loss + self.triplet_weight * triplet_loss
            loss_dict['total'] = total_loss
            loss_dict['triplet'] = triplet_loss
        
        return loss_dict
    
    def _batch_hard_triplet_loss(self, embeddings, labels):
        """
        Compute batch hard triplet loss
        
        For each anchor, select the hardest positive (furthest positive)
        and hardest negative (closest negative)
        
        Args:
            embeddings (torch.Tensor): Normalized embeddings [B, D]
            labels (torch.Tensor): Identity labels [B]
        
        Returns:
            torch.Tensor: Triplet loss value
        """
        # Compute pairwise distance matrix using Euclidean distance
        pairwise_dist = torch.cdist(embeddings, embeddings, p=2)
        
        # Create masks for positive and negative pairs
        mask_positive = labels.unsqueeze(1) == labels.unsqueeze(0)  # [B, B]
        mask_negative = ~mask_positive
        
        # Remove diagonal (self-comparison)
        mask_positive = mask_positive.float()
        mask_positive.fill_diagonal_(0)
        
        # Hardest positive: furthest positive sample for each anchor
        hardest_positive_dist, _ = (pairwise_dist * mask_positive + 
                                     (1 - mask_positive) * -1e9).max(dim=1)
        
        # Hardest negative: closest negative sample for each anchor
        pairwise_dist_neg = pairwise_dist.clone()
        pairwise_dist_neg[mask_positive.bool()] = float('inf')
        hardest_negative_dist, _ = pairwise_dist_neg.min(dim=1)
        
        # Triplet loss: max(0, d(a,p) - d(a,n) + margin)
        triplet_loss = F.relu(hardest_positive_dist - hardest_negative_dist + self.triplet_margin)
        
        valid_triplets = hardest_positive_dist > 0
        if valid_triplets.sum() == 0:
            return torch.zeros(1, device=embeddings.device, requires_grad=True)
        return triplet_loss.mean()
