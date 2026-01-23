"""
Loss functions for APN training - Khan et al. (2023)
Implements 3 different loss methods for comparison:
- Method 1: Part-based CE + Triplet loss (original implementation)
- Method 2: Simple softmax cross entropy
- Method 3: Sum of local and global identification losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class APNLossMethod1(nn.Module):
    """
    Method 1: Original APN Loss
    - Cross Entropy on each part
    - Optional batch hard triplet loss
    """
    def __init__(self, num_parts=6, use_triplet=True, margin=0.3, weight=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.use_triplet = use_triplet
        self.margin = margin
        self.weight = weight

    def forward(self, outputs, labels):
        ce_loss = sum(
            self.ce(logits, labels)
            for logits in outputs["part_logits"]
        ) / len(outputs["part_logits"])

        total = 0.5 * ce_loss
        losses = {"part": ce_loss}

        if self.use_triplet:
            feats = torch.cat(outputs["part_feats"], dim=1)
            feats = F.normalize(feats, dim=1)
            triplet = self.batch_hard_triplet(feats, labels)
            total += self.weight * triplet
            losses["triplet"] = triplet

        losses["total"] = total
        return losses

    def batch_hard_triplet(self, feats, labels):
        dist = torch.cdist(feats, feats)
        labels = labels.unsqueeze(1)

        mask_pos = labels.eq(labels.T)
        mask_pos.fill_diagonal_(False)

        hardest_pos = (dist * mask_pos.float()).max(dim=1)[0]
        dist_neg = dist.clone()
        dist_neg[mask_pos] = 1e9
        hardest_neg = dist_neg.min(dim=1)[0]

        return F.relu(hardest_pos - hardest_neg + self.margin).mean()


class APNLossMethod2(nn.Module):
    """
    Method 2: Simple Softmax Cross Entropy
    - Only uses cross entropy loss on global features
    """
    def __init__(self, num_parts=6):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, outputs, labels):
        # Use global logits if available, otherwise average part logits
        if "global_logits" in outputs:
            ce_loss = self.ce(outputs["global_logits"], labels)
        else:
            # Average all part logits
            ce_loss = sum(
                self.ce(logits, labels)
                for logits in outputs["part_logits"]
            ) / len(outputs["part_logits"])

        losses = {
            "ce": ce_loss,
            "total": ce_loss
        }
        return losses


class APNLossMethod3(nn.Module):
    """
    Method 3: Local + Global Identification Loss
    L_APN = Σ(i=1 to H) L_ID(a_L^i) + L_ID(a_G)
    - Sum of identification losses for each local part
    - Plus identification loss for global features
    """
    def __init__(self, num_parts=6):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.num_parts = num_parts

    def forward(self, outputs, labels):
        # L_ID for each local part: Σ L_ID(a_L^i)
        local_losses = []
        for logits in outputs["part_logits"]:
            local_losses.append(self.ce(logits, labels))
        
        sum_local_loss = sum(local_losses)
        
        # L_ID for global features: L_ID(a_G)
        if "global_logits" in outputs:
            global_loss = self.ce(outputs["global_logits"], labels)
        else:
            # If no explicit global logits, use concatenated features approach
            # Average the part logits as proxy for global
            global_loss = sum(local_losses) / len(local_losses)
        
        # Total: Σ L_ID(a_L^i) + L_ID(a_G)
        total_loss = sum_local_loss + global_loss
        
        losses = {
            "local": sum_local_loss,
            "global": global_loss,
            "total": total_loss
        }
        return losses


# Backward compatibility: keep original name as alias to Method1
APNLoss = APNLossMethod1
