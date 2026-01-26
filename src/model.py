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
    def __init__(
        self,
        num_classes,
        num_parts=6,
        apn_feature_dim=256,
        apan_feature_dim=256,
        pretrained_backbone=True
    ):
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

        fc_input = 2*1024
        fc_output = 1000

        # FC layer
        self.part_fc = nn.Sequential(
            nn.Linear(fc_input, fc_output),
            nn.BatchNorm1d(fc_output),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)
        )

        self.classifier_global = nn.Linear(fc_output, num_classes)

    
    def forward(self, x, iqa_score):
        features = self.backbone(x)
        
        # Phase 1 : On demande les logits aux branches
        # On utilise self.training pour savoir quoi retourner
        if self.training:
            # On récupère (logits, features) de chaque branche
            logits_apn, feat_apn = self.apn(features['layer3'], return_logits=True)
            logits_apan, feat_apan = self.apan(features['layer4'], return_logits=True)
            
            # Phase 2 : Calcul de la fusion
            fused = self.fusion(feat_apn, feat_apan, iqa_score)
            char_vec = self.part_fc(fused)
            logits_global = self.classifier_global(char_vec)
            
            return logits_apn, logits_apan, logits_global, char_vec
        
        # Mode Inférence : On ne veut que le vecteur 1000D
        feat_apn = self.apn(features['layer3'])
        feat_apan = self.apan(features['layer4'])
        fused = self.fusion(feat_apn, feat_apan, iqa_score)
        return self.part_fc(fused)


def initialize_model(num_classes, device="cuda"):
    """Initialize the GlobalReIDNetwork model"""
    model = GlobalReIDNetwork(
        num_classes=num_classes,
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

