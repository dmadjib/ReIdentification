"""
ResNet-50 Backbone Module
Shared backbone for APN and APAN branches
"""

import torch.nn as nn
from torchvision import models


class ResNet50Backbone(nn.Module):
    """
    ResNet-50 backbone that outputs features from layer3 and layer4.
    - layer3: used for APN (1024 channels)
    - layer4: used for APAN (2048 channels)
    """
    
    def __init__(self, pretrained=True):
        super().__init__()
        
        # Load pretrained ResNet-50
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        
        # Initial layers (stem)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        # Residual blocks
        self.layer1 = resnet.layer1  # 256 channels
        self.layer2 = resnet.layer2  # 512 channels
        self.layer3 = resnet.layer3  # 1024 channels -> for APN
        self.layer4 = resnet.layer4  # 2048 channels -> for APAN
        
    def forward(self, x):
        """
        Forward pass through ResNet-50.
        
        Args:
            x: Input images (B, 3, H, W)
            
        Returns:
            dict with:
                - 'layer3': Features from layer3 (B, 1024, H/16, W/16) for APN
                - 'layer4': Features from layer4 (B, 2048, H/32, W/32) for APAN
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        layer3_out = self.layer3(x)
        layer4_out = self.layer4(layer3_out)
        
        return {
            'layer3': layer3_out,  # For APN branch
            'layer4': layer4_out   # For APAN branch
        }
