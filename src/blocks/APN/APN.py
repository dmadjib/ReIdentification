import torch
import torch.nn as nn
import torch.nn.functional as F

from .MFPM import MFPM
from .LTN import LTN
from src.blocks.APAN.GAP import GAP


class APN(nn.Module):
    """
    Appearance Pyramid Network (APN).
    MFPM -> LTN -> GAP -> BNNeck -> FC -> ID logits.
    Uses BNNeck (Bag of Tricks for ReID) for better performance.
    """
    def __init__(
        self,
        in_channels: int = 1024,
        num_classes: int = 751,
        feature_dim: int = 2048,  # Increased for better representation
        dropout_rate: float = 0.0,  # Dropout before classifier
    ):
        super().__init__()
        self.mfpm = MFPM(in_channels)
        self.ltn = LTN(self.mfpm.out_channels, mid_channels=256, out_channels=1024)  # Increased capacity
        self.gap = GAP()
        
        # Reduce from 1024 (LTN output) to feature_dim
        self.bottleneck = nn.Sequential(
            nn.Linear(1024, feature_dim),
            nn.BatchNorm1d(feature_dim),
        )
        
        # BNNeck - critical for ReID (Bag of Tricks paper)
        # Feature for triplet loss (before BN) vs classifier (after BN)
        self.bn_neck = nn.BatchNorm1d(feature_dim)
        self.bn_neck.bias.requires_grad_(False)  # No bias in BNNeck
        
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)  # No bias with BNNeck
        
        # Initialize classifier with proper scaling
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x, is_train: bool = True):
        # x should be layer3 feature map (1024 channels) or list of feature maps
        if isinstance(x, (list, tuple)):
            # Take the last one (highest resolution with most channels) - typically layer3
            x = x[-1] if len(x) > 0 else x
        
        x = self.mfpm(x)
        x = self.ltn(x)
        pooled = self.gap(x)  # (B, 1024)
        
        # Bottleneck projection
        feat = self.bottleneck(pooled)  # (B, feature_dim) - for triplet loss
        
        # BNNeck for classification
        feat_bn = self.bn_neck(feat)  # (B, feature_dim) - for classifier
        feat_bn = self.dropout(feat_bn)
        
        if is_train:
            logits = self.classifier(feat_bn)
            return logits, feat  # Return pre-BN features for triplet loss
        else:
            return None, feat  # Inference: return features for matching
        
