import torch.nn as nn
from torchvision import models


class ResNet50Backbone(nn.Module):
    """
    ResNet-50 Backbone with configurable depth.
    
    Args:
        pretrained: Whether to load ImageNet pretrained weights
        max_blocks: Maximum number of residual blocks to include (4 or 5)
                   - 4 blocks: outputs layer3 (for APN)
                   - 5 blocks: outputs layer3 and layer4 (for APAN)
    """

    def __init__(self, pretrained=True, max_blocks=5):
        super().__init__()
        
        if max_blocks not in [4, 5]:
            raise ValueError(f"max_blocks must be 4 or 5, got {max_blocks}")
        
        self.max_blocks = max_blocks
        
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
        
        # Layer4 only if max_blocks == 5
        if max_blocks == 5:
            self.layer4 = resnet.layer4  # 2048 channels -> for APAN
        else:
            self.layer4 = None
        
    def forward(self, x):
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        layer3_out = self.layer3(x)
        
        if self.max_blocks == 5 and self.layer4 is not None:
            layer4_out = self.layer4(layer3_out)
            return {
                'layer3': layer3_out,  # For APN branch
                'layer4': layer4_out   # For APAN branch
            }
        else:
            # For 4-block backbone (APN only)
            return {
                'layer3': layer3_out
            }
