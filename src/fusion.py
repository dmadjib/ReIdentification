"""
Fusion Module for combining APN and APAN features
Based on: Visual Appearance and Soft Biometrics Fusion for Person Re-Identification
Uses IQA (Image Quality Assessment) score as weighting factor
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def iqa_weighted_fusion(apn_features, apan_features, iqa_score):
    """
    Fusion function combining APN and APAN features weighted by IQA score.
    
    The IQA score determines the weight alpha for combining the two branches:
    - High IQA score (better quality) → more weight on APAN (soft biometrics)
    - Low IQA score (worse quality) → more weight on APN (appearance features)
    
    Args:
        apn_features: Features from APN branch (B, feature_dim)
        apan_features: Features from APAN branch (B, feature_dim)
        iqa_score: Image quality score(s) - scalar float or tensor (B,) or (B, 1)
                   Values typically in range [0, 1] where 1 = best quality
        
    Returns:
        Fused features (B, feature_dim)
    """
    # Normalize features before fusion
    apn_norm = F.normalize(apn_features, p=2, dim=1)
    apan_norm = F.normalize(apan_features, p=2, dim=1)
    
    # Convert IQA score to tensor if needed
    if isinstance(iqa_score, (int, float)):
        # Single score for all images in batch
        alpha = torch.tensor(iqa_score, device=apn_features.device, dtype=apn_features.dtype)
    else:
        # Per-image scores
        alpha = iqa_score.to(apn_features.device)
        if alpha.dim() == 1:
            alpha = alpha.unsqueeze(1)  # (B,) -> (B, 1)
    
    # Ensure alpha is in [0, 1] range
    alpha = torch.clamp(alpha, 0.0, 1.0)
    
    # Weighted fusion: alpha controls the contribution of each branch
    # Higher IQA (better quality) → higher alpha → more APAN
    # Lower IQA (worse quality) → lower alpha → more APN
    fused = alpha * apan_norm + (1 - alpha) * apn_norm
    
    return fused


class IQAFusionModule(nn.Module):
    """
    Complete fusion module with IQA-based weighting.
    Can optionally include learned projection after fusion.
    """
    
    def __init__(self, feature_dim=256, dropout=0.2):
        super().__init__()
        
    
    def forward(self, apn_features, apan_features, iqa_score):
        return None
