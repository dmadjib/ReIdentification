import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class PAFM(nn.Module):
    """
    Pyramid Attribute Fusion/Feature Module (PAFM).
    Corresponds to the Blue Block.
    Uses multi-scale pyramid pooling to generate attention/refined features.
    """
    def __init__(self, in_channels, reduction=16):
        super(PAFM, self).__init__()
        
        # Define scales for pyramid (Global, 2x2, 4x4)
        self.scales = [1, 2, 4]
        
        self.attentions = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
                nn.BatchNorm2d(in_channels // reduction),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Sigmoid()
            ) for _ in self.scales
        ])
        
        # Fusion of pyramid features
        self.fusion = nn.Sequential(
             nn.Conv2d(in_channels, in_channels, 1, bias=False),
             nn.BatchNorm2d(in_channels),
             nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b, c, h, w = x.size()
        out = x
        
        for i, scale in enumerate(self.scales):
            # 1. Pool to scale
            if scale == 1:
                pooled = F.adaptive_avg_pool2d(x, 1)
            else:
                pooled = F.adaptive_avg_pool2d(x, scale)
                
            # 2. Generate attention weight
            att = self.attentions[i](pooled)
            
            # 3. Interpolate back to original size
            if scale != 1:
                att = F.interpolate(att, size=(h, w), mode='bilinear', align_corners=False)
                
            # 4. Apple attention
            out = out + (x * att)
            
        return self.fusion(out)

class LTN(nn.Module):
    """
    Local Attention Network (LTN).
    Corresponds to the Pink Block.
    Focuses on refining features using local context.
    """
    def __init__(self, in_channels):
        super(LTN, self).__init__()
        
        # Local Spatial Attention
        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(in_channels // 4)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv_loc = nn.Conv2d(in_channels // 4, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
        self.out_conv = nn.Sequential(
             nn.Conv2d(in_channels, in_channels, 1, bias=False),
             nn.BatchNorm2d(in_channels),
             nn.ReLU(inplace=True)
        )

    def forward(self, x):
        residual = x
        
        # Generate spatial mask
        mask = self.conv1(x)
        mask = self.relu(self.bn1(mask))
        mask = self.conv_loc(mask)
        mask = self.sigmoid(mask)
        
        # Apply mask
        out = x * mask
        out = self.out_conv(out + residual)
        return out

class APAN(nn.Module):
    """
    Attribute Pyramid Attention Network (APAN).
    Structure: Backbone -> Feature Map -> PAFM -> LTN -> Heads.
    """
    def __init__(self, num_classes, num_attributes, weights=None):
        super(APAN, self).__init__()
        if weights is None:
             weights = models.ResNet50_Weights.IMAGENET1K_V1
        resnet = models.resnet50(weights=weights)
        
        # 1. Backbone (ResNet50 up to Stage 4)
        # We discard the original FC and AvgPool
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )
        
        in_dim = 2048
        
        # 2. PAFM Block (Blue)
        self.pafm = PAFM(in_dim)
        
        # 3. LTN Block (Pink)
        self.ltn = LTN(in_dim)
        
        # 4. GAP & Heads
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # ID Head
        self.bottleneck = nn.BatchNorm1d(in_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(in_dim, num_classes, bias=False)
        
        # Attribute Head
        self.attr_classifier = nn.Linear(in_dim, num_attributes)

    def forward(self, x):
        # 1. Backbone
        x = self.backbone(x) # (B, 2048, H/16, W/16)
        
        # 2. PAFM
        x = self.pafm(x)
        
        # 3. LTN
        x = self.ltn(x)
        
        # 4. Global Pooling
        global_feat = self.global_pool(x).view(x.size(0), -1)
        
        # 5. Heads
        feat = self.bottleneck(global_feat)
        
        # Training vs Eval
        if self.training:
            cls_score = self.classifier(feat)
            attr_score = self.attr_classifier(global_feat) # Attributes often predicted from raw feat
            return cls_score, global_feat, attr_score
        else:
            return feat, self.attr_classifier(global_feat)

