"""
Loss functions for APN training - Khan et al. (2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class APNLoss(nn.Module):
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
