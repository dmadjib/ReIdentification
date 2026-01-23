"""
Appearance Pyramid Network (APN) with Local Transformation Network (LTN)
Faithful implementation of:
Khan et al., 2023 – Visual Appearance and Soft Biometrics Fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torch.utils.checkpoint import checkpoint


# ============================================================
# Multi-scale Feature Pyramid Module (MFPM)
# ============================================================

class MFPM(nn.Module):
    def __init__(self, in_channels, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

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

        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 5, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def _forward_impl(self, x):
        f1 = self.conv1x1(x)
        f2 = self.dconv2(x)
        f3 = self.dconv3(x)
        f4 = self.dconv4(x)

        f5 = self.global_context(x)
        f5 = F.interpolate(f5, size=x.shape[2:], mode="bilinear", align_corners=False)

        x = torch.cat([f1, f2, f3, f4, f5], dim=1)
        return self.fusion(x)

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


# ============================================================
# Local Transformation Network (LTN)
# ============================================================

class LocalTransformationNetwork(nn.Module):
    """
    Spatial Transformer Network for one body part
    """

    def __init__(self, in_channels):
        super().__init__()

        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )

        self.fc = nn.Linear(256, 6)

        # Identity initialization (paper-critical)
        nn.init.zeros_(self.fc.weight)
        self.fc.bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )

    def forward(self, x):
        B, C, H, W = x.size()

        theta = self.localization(x).view(B, -1)
        theta = self.fc(theta).view(-1, 2, 3)

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)

        return x


# ============================================================
# Appearance Pyramid Network (APN)
# ============================================================

class APNBranch(nn.Module):
    def __init__(
        self,
        num_parts=6,
        feature_dim=256,
        num_classes=None,
        pretrained=True,
        use_checkpoint=False
    ):
        super().__init__()

        self.num_parts = num_parts
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint

        # ---------------- Backbone ----------------
        resnet = models.resnet50(pretrained=pretrained)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # ---------------- MFPM ----------------
        self.mfpm = MFPM(2048, use_checkpoint=use_checkpoint)

        # ---------------- LTN ----------------
        self.ltns = nn.ModuleList([
            LocalTransformationNetwork(2048)
            for _ in range(num_parts)
        ])

        # ---------------- Feature projection ----------------
        self.part_fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2048, feature_dim),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True)
            )
            for _ in range(num_parts)
        ])

        # ---------------- Classifiers ----------------
        if num_classes is not None:
            self.classifiers = nn.ModuleList([
                nn.Linear(feature_dim, num_classes)
                for _ in range(num_parts)
            ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.out_features == 6:  # do not touch LTN
                    continue
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    # ========================================================
    # Forward
    # ========================================================

    def forward(self, x):
        # Backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # MFPM
        x = self.mfpm(x)

        B = x.size(0)
        part_feats = []

        # LTN + pooling
        for i in range(self.num_parts):
            x_part = self.ltns[i](x)
            feat = F.adaptive_avg_pool2d(x_part, 1).view(B, -1)
            feat = self.part_fc[i](feat)
            part_feats.append(feat)

        # ----------- Training -----------
        if self.training and self.num_classes is not None:
            logits = [
                self.classifiers[i](part_feats[i])
                for i in range(self.num_parts)
            ]
            return {
                "part_feats": part_feats,
                "part_logits": logits
            }

        # ----------- Inference -----------
        feats_norm = [F.normalize(f, dim=1) for f in part_feats]
        return torch.cat(feats_norm, dim=1)

    def extract_features(self, x):
        """
        Paper-compliant APN descriptor
        """
        self.eval()
        with torch.no_grad():
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            x = self.mfpm(x)

            B = x.size(0)
            part_feats = []

            for i in range(self.num_parts):
                x_part = self.ltns[i](x)
                feat = F.adaptive_avg_pool2d(x_part, 1).view(B, -1)
                feat = self.part_fc[i](feat)
                feat = F.normalize(feat, p=2, dim=1)
                part_feats.append(feat)

            feat = torch.cat(part_feats, dim=1)
            feat = F.normalize(feat, p=2, dim=1)
            return feat


# ============================================================
# Builder
# ============================================================

def build_apn_model(
    num_classes=None,
    num_parts=6,
    feature_dim=256,
    pretrained=True,
    use_checkpoint=False
):
    return APNBranch(
        num_parts=num_parts,
        feature_dim=feature_dim,
        num_classes=num_classes,
        pretrained=pretrained,
        use_checkpoint=use_checkpoint
    )
