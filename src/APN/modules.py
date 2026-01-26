"""
APN (Appearance Pyramid Network) Modules
- MFPM: Multi-scale Feature Pyramid Module
- LTN: Local Transformation Network
- APNModule: Complete APN branch
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from src.blocks.MFPM import MFPM
from src.blocks.LTN import LTN
from src.blocks.GAP import APNGAP


# ============================================================
# Multi-scale Feature Pyramid Module (MFPM)
# ============================================================

class MFPM(nn.Module):
    """
    Multi-scale Feature Pyramid Module using dilated convolutions
    and global context aggregation.
    """
    
    def __init__(self, in_channels):
        super().__init__()

        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.dconv2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.dconv3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=3, dilation=3),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.dconv4 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 5, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        f1 = self.conv1x1(x)
        f2 = self.dconv2(x)
        f3 = self.dconv3(x)
        f4 = self.dconv4(x)

        f5 = self.global_context(x)
        f5 = F.interpolate(f5, size=x.shape[2:], mode="bilinear", align_corners=False)

        x = torch.cat([f1, f2, f3, f4, f5], dim=1)
        return self.fusion(x)


# ============================================================
# Local Transformation Network (LTN)
# ============================================================

class LocalTransformationNetwork(nn.Module):
    """
    Spatial Transformer Network for body part localization.
    Learns affine transformation to focus on specific body parts.
    """
    
    def __init__(self, in_channels, loc_dim=256):
        super().__init__()
        
        # Localization network
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, loc_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(loc_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Regression to affine parameters
        self.fc = nn.Linear(loc_dim, 6)
        
        # Initialize to identity transformation (critical!)
        nn.init.zeros_(self.fc.weight)
        self.fc.bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )
    
    def forward(self, x):
        """
        Args:
            x: Input features (B, C, H, W)
        Returns:
            Transformed features (B, C, H, W)
        """
        B, C, H, W = x.size()
        
        # Compute affine transformation parameters
        theta = self.localization(x).view(B, -1)
        theta = self.fc(theta).view(-1, 2, 3)
        
        # Apply spatial transformation
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        
        return x


# ============================================================
# APN Module (MFPM + LTN + GAP)
# ============================================================

class APNModule(nn.Module):
    """
    Appearance Pyramid Network module.
    Takes layer3 features and applies MFPM -> LTN -> GAP.
    """
    
    def __init__(self, in_channels=1024, num_parts=6, feature_dim=256):
        super().__init__()
        
        self.num_parts = num_parts
        self.feature_dim = feature_dim
        
        # MFPM for multi-scale features
        self.mfpm = MFPM(in_channels)
        
        # LTN for each body part
        self.ltns = nn.ModuleList([
            LocalTransformationNetwork(in_channels, loc_dim=256)
            for _ in range(num_parts)
        ])
        
        # Feature projection after GAP
        self.part_fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_channels, feature_dim),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True)
            )
            for _ in range(num_parts)
        ])
    
    def forward(self, x):
        """
        Args:
            x: Features from ResNet layer3 (B, 1024, H, W)
        Returns:
            Global feature vector (B, feature_dim) for fusion
        """
        # Apply MFPM
        x = self.mfpm(x)
        
        B = x.size(0)
        part_feats = []
        
        # Apply LTN to each part and pool
        for i in range(self.num_parts):
            x_part = self.ltns[i](x)
            # GAP: Global Average Pooling
            feat = F.adaptive_avg_pool2d(x_part, 1).view(B, -1)
            feat = self.part_fc[i](feat)
            part_feats.append(feat)
        
        # Concatenate all part features
        global_feat = torch.cat(part_feats, dim=1)  # (B, num_parts * feature_dim)
        
        # Global pooling across parts
        global_feat = global_feat.view(B, self.num_parts, self.feature_dim)
        global_feat = global_feat.mean(dim=1)  # (B, feature_dim)
        
        return global_feat
