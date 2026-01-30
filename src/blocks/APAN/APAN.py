import torch
import torch.nn as nn

from .PAFM import PAFM
from .LSTM import LSTM
from .GAP import GAP


class APAN(nn.Module):
    """
    Attribute Pyramid Attention Network (APAN).
    PAFM -> ConvLSTM -> GAP -> FC -> FC -> attribute logits.
    """
    def __init__(
        self,
        in_channels: int = 2048,
        num_attributes: int = 30,
        feature_dim: int = 1024,
        lstm_hidden: int = 256,
    ):
        super().__init__()
        self.pafm = PAFM(in_channels)
        self.lstm = LSTM(in_channels, lstm_hidden)
        self.gap = GAP()

        self.fc1 = nn.Sequential(
            nn.Linear(lstm_hidden, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(feature_dim, num_attributes)

        self.binary_keys = [
            "gender", "hair", "sleeve", "down_length", "lower_type",
            "hat", "backpack", "bag", "handbag"
        ]
        self.multi_keys = {"age": 4, "upper_color": 8, "lower_color": 9}

    def forward(self, x):
        x = self.pafm(x)
        b, _, h, w = x.size()
        state = self.lstm.init_state(b, (h, w), x.device, x.dtype)
        x, _ = self.lstm(x, state)
        attr_feat = self.gap(x)
        attr_feat = self.fc2(self.fc1(attr_feat))
        logits = self.classifier(attr_feat)

        outputs_attr = {}
        idx = 0
        for k in self.binary_keys:
            outputs_attr[k] = logits[:, idx]
            idx += 1
        for k, ncls in self.multi_keys.items():
            outputs_attr[k] = logits[:, idx:idx + ncls]
            idx += ncls

        return outputs_attr, attr_feat
