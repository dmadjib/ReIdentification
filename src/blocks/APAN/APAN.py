import torch
import torch.nn as nn

from .PAFM import PAFM
from .LSTM import LSTM
from .GAP import GAP


class APAN(nn.Module):
    """
    Attribute Pyramid Attention Network (APAN).
    PAFM -> ConvLSTM -> GAP -> BNNeck -> FC -> attribute logits.
    Uses BNNeck for better feature learning.
    """
    def __init__(
        self,
        in_channels: int = 2048,
        num_attributes: int = 30,
        feature_dim: int = 2048,  # Increased to match APN
        lstm_hidden: int = 512,   # Increased capacity
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.pafm = PAFM(in_channels, proj_channels=512)  # Increased projection
        self.lstm = LSTM(in_channels, lstm_hidden)
        self.gap = GAP()

        # Project LSTM output to feature dimension
        self.bottleneck = nn.Sequential(
            nn.Linear(lstm_hidden, feature_dim),
            nn.BatchNorm1d(feature_dim),
        )
        
        # BNNeck for attribute classification
        self.bn_neck = nn.BatchNorm1d(feature_dim)
        self.bn_neck.bias.requires_grad_(False)
        
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        # Separate heads for binary and multi-class attributes
        self.binary_keys = [
            "gender", "hair", "sleeve", "down_length", "lower_type",
            "hat", "backpack", "bag", "handbag"
        ]
        self.multi_keys = {"age": 4, "upper_color": 8, "lower_color": 9}
        
        # Calculate total outputs
        total_binary = len(self.binary_keys)
        total_multi = sum(self.multi_keys.values())
        self.classifier = nn.Linear(feature_dim, total_binary + total_multi, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x):
        x = self.pafm(x)
        b, _, h, w = x.size()
        state = self.lstm.init_state(b, (h, w), x.device, x.dtype)
        x, _ = self.lstm(x, state)
        pooled = self.gap(x)
        
        # Bottleneck and BNNeck
        feat = self.bottleneck(pooled)  # Features for fusion
        feat_bn = self.bn_neck(feat)
        feat_bn = self.dropout(feat_bn)
        
        logits = self.classifier(feat_bn)

        outputs_attr = {}
        idx = 0
        for k in self.binary_keys:
            outputs_attr[k] = logits[:, idx]
            idx += 1
        for k, ncls in self.multi_keys.items():
            outputs_attr[k] = logits[:, idx:idx + ncls]
            idx += ncls

        return outputs_attr, feat  # Return pre-BN features for fusion
