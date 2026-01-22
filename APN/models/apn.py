"""
Appearance Pyramid Network (APN) Implementation
Based on: Khan et al. (2023)

Extracts appearance features using ResNet-50 backbone with horizontal part division.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class APNBranch(nn.Module):
    """
    Appearance Pyramid Network (APN)
    
    ResNet-50 backbone with horizontal part-based feature extraction:
    - Divides feature maps into horizontal stripes (default: 6 parts)
    - Global Average Pooling per part
    - Feature dimension: 2048 -> 512 per part
    """
    
    def __init__(self, num_parts=6, feature_dim=512, pretrained=True, num_classes=None):
        """
        Initialize APN Branch
        
        Args:
            num_parts (int): Number of horizontal parts to divide the person image
            feature_dim (int): Dimension of the feature vector per part
            pretrained (bool): Whether to use ImageNet pretrained weights
            num_classes (int): Number of person identities for classification (optional)
        """
        super(APNBranch, self).__init__()
        
        self.num_parts = num_parts
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        # Scale factor for normalized features
        self.scale = nn.Parameter(torch.FloatTensor([30.0]))
        
        # ResNet-50 backbone
        resnet50 = models.resnet50(pretrained=pretrained)
        
        # Remove the final fully connected and average pooling layers
        # Keep conv1 through layer4
        self.conv1 = resnet50.conv1
        self.bn1 = resnet50.bn1
        self.relu = resnet50.relu
        self.maxpool = resnet50.maxpool
        
        self.layer1 = resnet50.layer1  # Output: [B, 256, H/4, W/4]
        self.layer2 = resnet50.layer2  # Output: [B, 512, H/8, W/8]
        self.layer3 = resnet50.layer3  # Output: [B, 1024, H/16, W/16]
        self.layer4 = resnet50.layer4  # Output: [B, 2048, H/32, W/32]
        
        # Part-level feature reduction
        # Each part's feature is 2048-dim, reduce to feature_dim
        self.part_fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2048, feature_dim),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5)
            ) for _ in range(num_parts)
        ])
        
        # Global feature reduction (using all parts)
        self.global_fc = nn.Sequential(
            nn.Linear(2048, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        # Classification layers (if num_classes is provided)
        if num_classes is not None:
            # Part-level classifiers
            self.part_classifiers = nn.ModuleList([
                nn.Linear(feature_dim, num_classes) for _ in range(num_parts)
            ])
            
            # Global classifier
            self.global_classifier = nn.Linear(feature_dim, num_classes)
        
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
    
    def forward(self, x, return_parts=False):
        """
        Forward pass through APN Branch
        
        Args:
            x (torch.Tensor): Input images of shape [B, 3, H, W]
            return_parts (bool): If True, return individual part features
        
        Returns:
            If training and num_classes is set:
                dict with 'global_feat', 'part_feats', 'global_logits', 'part_logits'
            If not training:
                torch.Tensor: Concatenated features of shape [B, feature_dim * (num_parts + 1)]
        """
        # ResNet backbone forward pass
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [B, 2048, H, W]
        
        batch_size = x.size(0)
        channels = x.size(1)  # 2048
        h = x.size(2)
        w = x.size(3)
        
        # Global Average Pooling for global feature
        global_feat = F.adaptive_avg_pool2d(x, (1, 1))  # [B, 2048, 1, 1]
        global_feat = global_feat.view(batch_size, -1)  # [B, 2048]
        global_feat = self.global_fc(global_feat)  # [B, feature_dim]
        
        # Divide feature map into horizontal parts
        part_feats = []
        part_height = h // self.num_parts
        
        for i in range(self.num_parts):
            # Extract part
            start_h = i * part_height
            if i == self.num_parts - 1:
                # Last part takes remaining height
                end_h = h
            else:
                end_h = (i + 1) * part_height
            
            part = x[:, :, start_h:end_h, :]  # [B, 2048, part_h, W]
            
            # Global Average Pooling for this part
            part_feat = F.adaptive_avg_pool2d(part, (1, 1))  # [B, 2048, 1, 1]
            part_feat = part_feat.view(batch_size, -1)  # [B, 2048]
            
            # Reduce dimensionality
            part_feat = self.part_fc[i](part_feat)  # [B, feature_dim]
            part_feats.append(part_feat)
        
        # Training mode with classification
        if self.training and self.num_classes is not None:
            # Normalize features before classification (crucial for ReID)
            global_feat_norm = F.normalize(global_feat, p=2, dim=1)
            part_feats_norm = [F.normalize(feat, p=2, dim=1) for feat in part_feats]
            
            # Compute logits for classification with scale factor
            global_logits = self.global_classifier(global_feat_norm) * self.scale
            part_logits = [classifier(feat) * self.scale for classifier, feat in 
                          zip(self.part_classifiers, part_feats_norm)]
            
            return {
                'global_feat': global_feat_norm,
                'part_feats': part_feats_norm,
                'global_logits': global_logits,
                'part_logits': part_logits
            }
        
        # Inference mode: concatenate RAW features, then normalize
        concat_feat = torch.cat([global_feat] + part_feats, dim=1)
        concat_feat_norm = F.normalize(concat_feat, p=2, dim=1)
        
        return concat_feat_norm
    
    def extract_features(self, x):
        """
        Extract appearance features for Re-ID (convenience method)
        
        Args:
            x (torch.Tensor): Input images [B, 3, H, W]
        
        Returns:
            torch.Tensor: Feature vectors (concatenated and normalized)
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x, return_parts=False)



def build_apn_model(num_classes=None, num_parts=6, feature_dim=512, pretrained=True):
    """
    Build APN model (factory function)
    
    Args:
        num_classes (int): Number of person identities for training
        num_parts (int): Number of horizontal parts (default: 6)
        feature_dim (int): Feature dimension per part (default: 512)
        pretrained (bool): Use ImageNet pretrained weights (default: True)
    
    Returns:
        APNBranch: The APN model
    """
    model = APNBranch(
        num_parts=num_parts,
        feature_dim=feature_dim,
        pretrained=pretrained,
        num_classes=num_classes
    )
    
    return model
