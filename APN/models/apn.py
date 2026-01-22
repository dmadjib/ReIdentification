"""
Appearance Pyramid Network (APN) Implementation
Based on: Khan et al. (2023)

Includes MFPM (Multi-scale Feature Pyramid Module) with dilated convolutions
and hierarchical decoder for person re-identification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MFPM(nn.Module):
    """
    Multi-scale Feature Pyramid Module
    
    Comprises:
    - 1 Conv (1×1)
    - 3 Dilated Convolutions with rates (2, 3, 4)
    - Global context pooling
    - Multi-scale feature fusion
    """
    
    def __init__(self, in_channels):
        super(MFPM, self).__init__()
        
        # Traditional 1×1 convolution
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # Dilated convolutions with different rates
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
        
        # Global context module
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # Fusion layer (1×1 conv for channel-wise integration)
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 5, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Forward pass through MFPM
        
        Args:
            x: Input feature map [B, C, H, W]
            
        Returns:
            Fused multi-scale features [B, C, H, W]
        """
        # Extract multi-scale features
        f1 = self.conv1x1(x)
        f2 = self.dconv2(x)
        f3 = self.dconv3(x)
        f4 = self.dconv4(x)
        
        # Global context with upsampling
        f5 = self.global_context(x)
        f5 = F.interpolate(f5, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # Concatenate and fuse
        multi_scale = torch.cat([f1, f2, f3, f4, f5], dim=1)
        fused = self.fusion(multi_scale)
        
        return fused


class HierarchicalDecoder(nn.Module):
    """
    Hierarchical Decoder for feature aggregation
    
    Conv: 512 → 512 → 256 → 128 → 64 → output_channels
    With bilinear upsampling between layers
    """
    
    def __init__(self, in_channels, output_channels=2048):
        super(HierarchicalDecoder, self).__init__()
        
        # Decoder layers with upsampling
        self.decoder1 = nn.Sequential(
            nn.Conv2d(in_channels, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        self.decoder2 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        self.decoder3 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.decoder4 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.decoder5 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=1)
    
    def forward(self, x):
        """
        Forward pass through hierarchical decoder
        
        Args:
            x: Input feature map [B, C, H, W]
            
        Returns:
            Decoded feature map [B, output_channels, H', W']
        """
        # Progressive upsampling and decoding
        x = self.decoder1(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        x = self.decoder2(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        x = self.decoder3(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        x = self.decoder4(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        x = self.decoder5(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        x = self.final_conv(x)
        
        return x


class APNBranch(nn.Module):
    """
    Appearance Pyramid Network (APN) - Khan et al. (2023)
    
    Architecture:
    - ResNet-50 backbone (encoder)
    - MFPM for multi-scale feature extraction
    - Hierarchical decoder for feature aggregation
    - Horizontal part division (6 parts)
    - Feature dimension: 256 per part (total: 1536)
    """
    
    def __init__(self, num_parts=6, feature_dim=256, pretrained=True, num_classes=None):
        """
        Initialize APN Branch
        
        Args:
            num_parts (int): Number of horizontal parts (default: 6)
            feature_dim (int): Dimension of the feature vector per part (default: 256)
            pretrained (bool): Whether to use ImageNet pretrained weights
            num_classes (int): Number of person identities for classification (optional)
        """
        super(APNBranch, self).__init__()
        
        self.num_parts = num_parts
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.scale = nn.Parameter(torch.FloatTensor([30.0]))
        
        # ResNet-50 backbone (encoder)
        resnet50 = models.resnet50(pretrained=pretrained)
        self.conv1 = resnet50.conv1
        self.bn1 = resnet50.bn1
        self.relu = resnet50.relu
        self.maxpool = resnet50.maxpool
        self.layer1 = resnet50.layer1  # [B, 256, H/4, W/4]
        self.layer2 = resnet50.layer2  # [B, 512, H/8, W/8]
        self.layer3 = resnet50.layer3  # [B, 1024, H/16, W/16]
        self.layer4 = resnet50.layer4  # [B, 2048, H/32, W/32]
        
        # MFPM after ResNet-50
        self.mfpm = MFPM(2048)
        
        # Hierarchical decoder
        self.decoder = HierarchicalDecoder(in_channels=2048, output_channels=2048)
        
        # Part-level feature reduction: 2048 -> feature_dim (256)
        self.part_fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2048, feature_dim),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True)
            ) for _ in range(num_parts)
        ])
        
        # Classification layers (if num_classes is provided)
        if num_classes is not None:
            self.part_classifiers = nn.ModuleList([
                nn.Linear(feature_dim, num_classes) for _ in range(num_parts)
            ])
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for newly added layers"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through APN
        
        Args:
            x: Input images [B, 3, H, W]
        
        Returns:
            If training: dict with 'part_feats' and 'part_logits'
            If inference: Concatenated normalized features [B, feature_dim * num_parts]
        """
        # ResNet-50 encoder
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [B, 2048, H/32, W/32]
        
        # MFPM for multi-scale features
        x = self.mfpm(x)
        
        # Hierarchical decoder
        x = self.decoder(x)  # [B, 2048, H', W']
        
        # Adaptive pooling to standard size for part division
        x = F.adaptive_avg_pool2d(x, (24, 8))
        
        # Divide into horizontal parts and extract features
        batch_size = x.size(0)
        h, w = x.size(2), x.size(3)
        part_height = h // self.num_parts
        
        part_feats = []
        for i in range(self.num_parts):
            start_h = i * part_height
            end_h = h if i == self.num_parts - 1 else (i + 1) * part_height
            part = x[:, :, start_h:end_h, :]
            
            # GAP and dimensionality reduction
            part_feat = F.adaptive_avg_pool2d(part, (1, 1)).view(batch_size, -1)
            part_feat = self.part_fc[i](part_feat)
            part_feats.append(part_feat)
        
        # Training mode
        if self.training and self.num_classes is not None:
            part_feats_norm = [F.normalize(feat, p=2, dim=1) for feat in part_feats]
            part_logits = [classifier(feat) * self.scale for classifier, feat in 
                          zip(self.part_classifiers, part_feats_norm)]
            return {
                'part_feats': part_feats_norm,
                'part_logits': part_logits
            }
        
        # Inference mode
        part_feats_norm = [F.normalize(feat, p=2, dim=1) for feat in part_feats]
        return torch.cat(part_feats_norm, dim=1)
    
    def extract_features(self, x):
        """
        Extract appearance features for Re-ID (convenience method)
        
        Args:
            x (torch.Tensor): Input images [B, 3, H, W]
        
        Returns:
            torch.Tensor: Feature vectors (concatenated and normalized) [B, feature_dim * num_parts]
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)


def build_apn_model(num_classes=None, num_parts=6, feature_dim=256, pretrained=True):
    """
    Build APN model
    
    Args:
        num_classes: Number of person identities
        num_parts: Number of horizontal parts (default: 6)
        feature_dim: Feature dimension per part (default: 256)
        pretrained: Use ImageNet pretrained weights
    
    Returns:
        APNBranch model
    """
    return APNBranch(
        num_parts=num_parts,
        feature_dim=feature_dim,
        pretrained=pretrained,
        num_classes=num_classes
    )

