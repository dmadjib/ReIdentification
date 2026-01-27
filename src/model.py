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
        
        # In training, we might want the sum of logits or a list
        # For evaluation, we return concatenated features
        if self.training:
            return logits, features
        
        # Inference: concat normalized features
        feats_norm = [F.normalize(f, dim=1) for f in features]
        return torch.cat(feats_norm, dim=1)

class APANBranch(nn.Module):
    def __init__(self, in_channels, num_attributes=27): # Market-1501 has 27 attrs
        super().__init__()
        self.pafm = PAFM(in_channels)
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
        pretrained_backbone=True,
        num_attributes=27
    ):
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=pretrained_backbone)
        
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
        features = self.backbone(x)
        
        # Phase 1: On demande les logits aux branches
        logits_apn, feat_apn = self.apn(features['layer3'])
        logits_apan, feat_apan = self.apan(features['layer4'])
        
        # If we are in Phase 1 training, we might want to return these
        if self.training and iqa_score is None:
            return logits_apn, logits_apan, feat_apn, feat_apan
        
        # Phase 2: Calcul de la fusion
        # Note: feat_apn is a list in training, but a tensor in eval? 
        # Let's ensure consistency. In eval, APN returns a single tensor.
        if isinstance(feat_apn, list):
            feat_apn_cat = torch.cat(feat_apn, dim=1)
        else:
            feat_apn_cat = feat_apn
            
        # Fusion logic
        fused = self.fusion(feat_apn_cat, feat_apan, iqa_score)
        char_vec = self.part_fc(fused)
        logits_global = self.classifier_global(char_vec)
        
        if self.training:
            return logits_apn, logits_apan, logits_global, char_vec
        
        return char_vec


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

