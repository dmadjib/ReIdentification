"""
Global Network combining APN and APAN with Fusion
Based on: Visual Appearance and Soft Biometrics Fusion for Person Re-Identification
"""

import torch
import torch.nn as nn

# Import modules from their respective folders

from .resnet import ResNet50Backbone
from .blocks.MFPM import MFPM
from .blocks.LTN import LTN
from .blocks.PAFM import PAFM
from .blocks.LSTM import LSTM
from .blocks.GAP import APNGAP, APANGAP
from .blocks.fusion import IQAFusionModule


# ============================================================
# Global Network (ResNet-50 + APN + APAN + Fusion)
# ============================================================


class GlobalReIDNetwork(nn.Module):
    """
    Global Person Re-Identification Network utilisant uniquement les blocs factorisés.
    - APN: layer3 -> MFPM -> LTN -> GAP
    - APAN: layer4 -> PAFM -> LSTM -> GAP
    """
    def __init__(self, num_parts=6, apn_feature_dim=256, apan_feature_dim=256, pretrained_backbone=True):
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=pretrained_backbone)
        # APN branch
        self.apn_mfpm = MFPM(1024)
        self.apn_ltns = nn.ModuleList([LTN(1024) for _ in range(num_parts)])
        self.apn_gap = APNGAP(1024, apn_feature_dim, num_parts)
        # APAN branch
        self.apan_pafm = PAFM(2048)
        self.apan_lstm = LSTM(2048, 256)
        self.apan_gap = APANGAP()
        # Fusion
        self.fusion = IQAFusionModule()

    def forward(self, x, iqa_score):
        features = self.backbone(x)
        layer3 = features['layer3']
        layer4 = features['layer4']
        # APN branch
        x_apn = self.apn_mfpm(layer3)
        part_feats = []
        for i, ltn in enumerate(self.apn_ltns):
            part = ltn(x_apn)
            feat = self.apn_gap(part, i)
            part_feats.append(feat)
        apn_features = torch.stack(part_feats, dim=1).mean(dim=1)  # (B, apn_feature_dim)
        # APAN branch
        x_apan = self.apan_pafm(layer4)
        B, C, H, W = x_apan.shape
        h, c = self.apan_lstm.init_state(B, (H, W), device=x_apan.device, dtype=x_apan.dtype)
        h, c = self.apan_lstm(x_apan, (h, c))
        apan_features = self.apan_gap(h)
        # Fusion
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

