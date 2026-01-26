import torch
import torch.nn as nn
import torch.nn.functional as F


# GAP pour APN : pooling sur chaque partie, reshape (B, C, H, W) -> (B, C)
class APNGAP(nn.Module):
    """
    Global Average Pooling pour APN (par partie) + FC par partie.
    """
    def __init__(self, in_channels, feature_dim, num_parts):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_parts = num_parts
        self.fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_channels, feature_dim),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True)
            ) for _ in range(num_parts)
        ])

    def forward(self, x, part_idx):
        """
        x: (B, C, H, W) pour une partie
        part_idx: index de la partie (int)
        """
        B = x.size(0)
        pooled = self.pool(x).view(B, -1)
        return self.fc[part_idx](pooled)

# GAP pour APAN : pooling sur le hidden state global, flatten (B, C, H, W) -> (B, C)
class APANGAP(nn.Module):
    """
    Global Average Pooling pour APAN (hidden state global).
    """
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        # x: (B, C, H, W) -> (B, C)
        return self.pool(x).flatten(1)
