"""
Global Network combining APN and APAN with Fusion
Based on: Visual Appearance and Soft Biometrics Fusion for Person Re-Identification
"""

import torch
import torch.nn as nn

# Import modules from their respective folders

import torch.nn.functional as F
from .blocks.MFPM import MFPM
from .blocks.LTN import LTN
from .blocks.PAFM import PAFM
from .blocks.LSTM import LSTM
from .blocks.GAP import APNGAP, APANGAP
from .blocks.fusion import IQAFusionModule
from .resnet import ResNet50Backbone


# ============================================================
# Branch Modules
# ============================================================

class APNBranch(nn.Module):
    def __init__(self, in_channels, feature_dim, num_classes, num_parts=6):
        super().__init__()
        self.mfpm = MFPM(in_channels)
        self.ltns = nn.ModuleList([LTN(in_channels) for _ in range(num_parts)])
        self.gap = APNGAP(in_channels, feature_dim, num_parts)
        self.classifier = nn.ModuleList([
            nn.Linear(feature_dim, num_classes) for _ in range(num_parts)
        ])

    def forward(self, x):
        x = self.mfpm(x)
        features = []
        logits = []
        for i in range(len(self.ltns)):
            p = self.ltns[i](x)
            f = self.gap(p, i)
            features.append(f)
            logits.append(self.classifier[i](f))

        # Toujours retourner (logits, features) pour compatibilité
        return logits, features

class APANBranch(nn.Module):
    def __init__(self, in_channels, num_attributes=30): # sum of attribute dims (9 binary + 4 + 8 + 9 = 30)
        super().__init__()
        self.pafm = PAFM(in_channels, reduced_channels=512)  # Channel reduction to fix parameter imbalance
        self.lstm = LSTM(in_channels, 256)
        self.gap = APANGAP()
        self.classifier = nn.Linear(256, num_attributes)

    def forward(self, x):
        x = self.pafm(x)
        # Initialisation de l'état pour le LSTM (Passe spatiale unique)
        B, C, H, W = x.size()
        state = self.lstm.init_state(B, (H, W), x.device, x.dtype)
        x, _ = self.lstm(x, state) # x devient h_next (dim 256)
        feat = self.gap(x)
        logits = self.classifier(feat)  # [B, 27]

        # Mapping logits -> dict attributs (pour Mode12Loss)
        # Importer BINARY_KEYS et MULTI_KEYS si possible
        try:
            from .APAN.APAN_Final import BINARY_KEYS, MULTI_KEYS
        except Exception:
            BINARY_KEYS = [
                "gender", "hair", "sleeve", "down_length", "lower_type",
                "hat", "backpack", "bag", "handbag"
            ]
            MULTI_KEYS = {"age": 4, "upper_color": 8, "lower_color": 9}

        outputs_attr = {}
        idx = 0
        for k in BINARY_KEYS:
            outputs_attr[k] = logits[:, idx]
            idx += 1
        for k, ncls in MULTI_KEYS.items():
            outputs_attr[k] = logits[:, idx:idx+ncls]
            idx += ncls

        # Pour compatibilité, retourner aussi le tensor original
        return outputs_attr, feat


# ============================================================
# Global Network (ResNet-50 + APN + APAN + Fusion)
# ============================================================


class GlobalReIDNetwork(nn.Module):
    """
    Global Person Re-Identification Network with dual-stream architecture (MSPA paper).
    Uses TWO separate ResNet-50 backbones:
    - APN: backbone_apn (4 blocks) -> layer3 -> MFPM -> LTN -> GAP
    - APAN: backbone_apan (5 blocks) -> layer4 -> PAFM -> LSTM -> GAP
    """
    def __init__(
        self,
        num_classes,
        num_parts=6,
        apn_feature_dim=256,
        apan_feature_dim=256,
        pretrained_backbone=True,
        num_attributes=30
    ):
        super().__init__()
        
        # TWO separate backbones as per MSPA paper
        # APN backbone: 4 blocks (outputs layer3 only)
        self.backbone_apn = ResNet50Backbone(pretrained=pretrained_backbone, max_blocks=4)
        
        # APAN backbone: 5 blocks (outputs layer3 and layer4)
        self.backbone_apan = ResNet50Backbone(pretrained=pretrained_backbone, max_blocks=5)
        
        # Branches
        self.apn = APNBranch(1024, apn_feature_dim, num_classes, num_parts)
        self.apan = APANBranch(2048, num_attributes)
        
        # Fusion
        self.fusion = IQAFusionModule()

        # Final layers
        fc_input = (apn_feature_dim * num_parts) + 256 # Just an example
        fc_output = 1000

        self.part_fc = nn.Sequential(
            nn.Linear(fc_input, fc_output),
            nn.BatchNorm1d(fc_output),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)
        )

        self.classifier_global = nn.Linear(fc_output, num_classes)

    
    def forward(self, x, iqa_score=None):
        # TWO separate forward passes (as per MSPA paper)
        features_apn = self.backbone_apn(x)    # 4 blocks -> layer3
        features_apan = self.backbone_apan(x)  # 5 blocks -> layer4

        # Phase 1: On demande les logits aux branches
        logits_apn, feat_apn = self.apn(features_apn['layer3'])
        logits_apan, feat_apan = self.apan(features_apan['layer4'])

        # Phase 2: Calcul de la fusion
        if isinstance(feat_apn, list):
            feat_apn_cat = torch.cat(feat_apn, dim=1)
        else:
            feat_apn_cat = feat_apn

        fused = self.fusion(feat_apn_cat, feat_apan, iqa_score)
        char_vec = self.part_fc(fused)
        logits_global = self.classifier_global(char_vec)

        # Toujours retourner 4 valeurs pour compatibilité quick_eval
        return logits_apn, logits_apan, logits_global, char_vec


def initialize_model(num_classes, device="cuda"):
    """Initialize the GlobalReIDNetwork model"""
    model = GlobalReIDNetwork(
        num_classes=num_classes,
        num_parts=6,
        apn_feature_dim=256,
        apan_feature_dim=256,
        pretrained_backbone=True,
        num_attributes=30
    )
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    return model

