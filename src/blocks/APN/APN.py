import torch
import torch.nn as nn

from .MFPM import MFPM
from .LTN import LTN
from src.blocks.APAN.GAP import GAP


class APN(nn.Module):
    """
    Appearance Pyramid Network (APN).
    MFPM -> LTN -> GAP -> FC -> FC -> ID logits.
    """
    def __init__(
        self,
        in_channels: int = 1024,
        num_classes: int = 751,
        feature_dim: int = 1024,
    ):
        super().__init__()
        self.mfpm = MFPM(in_channels)
        self.ltn = LTN(self.mfpm.out_channels, mid_channels=128, out_channels=512)
        self.gap = GAP()

        self.fc1 = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x, is_train: bool = True):
        # x can be a single feature map or a list/tuple of feature maps
        x = self.mfpm(x)
        x = self.ltn(x)
        visual_feat = self.gap(x)
        visual_feat = self.fc2(self.fc1(visual_feat))
        logits = self.classifier(visual_feat)
       
        return logits, visual_feat
        
