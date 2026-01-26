"""
Global Network combining APN and APAN with Fusion
Based on: Visual Appearance and Soft Biometrics Fusion for Person Re-Identification
"""

import torch
import torch.nn as nn

# Import modules from their respective folders
from .APN.modules import APNModule
from .APAN.modules import APANModule
from .resnet import ResNet50Backbone
from .fusion import IQAFusionModule


# ============================================================
# Global Network (ResNet-50 + APN + APAN + Fusion)
# ============================================================

class GlobalReIDNetwork(nn.Module):
    """
    Global Person Re-Identification Network combining:
    - Shared ResNet-50 backbone
    - APN branch (layer3 -> MFPM -> LTN -> GAP)
    - APAN branch (layer4 -> PAFM -> LTN -> GAP)
    - IQA-weighted fusion combining both branches
    """
    
    def __init__(
        self,
        num_parts=6,
        apn_feature_dim=256,
        apan_feature_dim=256,
        pretrained_backbone=True
    ):
        super().__init__()
        
        # Shared ResNet-50 backbone
        self.backbone = ResNet50Backbone(pretrained=pretrained_backbone)
        
        # APN branch (processes layer3 features)
        self.apn = APNModule(
            in_channels=1024,  # layer3 output
            num_parts=num_parts,
            feature_dim=apn_feature_dim
        )
        
        # APAN branch (processes layer4 features)
        self.apan = APANModule(
            in_channels=2048,  # layer4 output
            pafm_proj_channels=None,
            convlstm_hidden_channels=256,
            convlstm_kernel_size=3,
            feature_dim=apan_feature_dim
        )
        
        # IQA-weighted fusion module
        self.fusion = IQAFusionModule()

        # ReID head
        # TODO: Add ReID head
    
    def forward(self, x, iqa_score):
        """
        Args:
            x: Input images (B, 3, H, W)
            iqa_score: Image quality score(s) - scalar or tensor (B,) or (B, 1)
        Returns:
            Fused feature vector (B, feature_dim)
        """
        # Extract features from ResNet-50
        features = self.backbone(x)
        layer3_features = features['layer3']
        layer4_features = features['layer4']
        
        # Process through APN branch
        apn_features = self.apn(layer3_features)
        
        # Process through APAN branch
        apan_features = self.apan(layer4_features)
        
        # Fuse features using IQA score as weight
        fused_features = self.fusion(apn_features, apan_features, iqa_score)
        
        return fused_features


class FusionLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, alpha, apn_loss, apan_loss):
        return alpha * apan_loss + (1.0 - alpha) * apn_loss


def initialize_model(device="cuda"):
    """Initialize the GlobalReIDNetwork model"""
    model = GlobalReIDNetwork(
        num_parts=6,
        apn_feature_dim=256,
        apan_feature_dim=256,
        pretrained_backbone=True
    )
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    return model

