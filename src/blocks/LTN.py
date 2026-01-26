import torch
import torch.nn as nn
import torch.nn.functional as F

class LTN(nn.Module):
    """
    Spatial Transformer Network for one body part
    """

    def __init__(self, in_channels, loc_dim=256):
        super().__init__()

        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, loc_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(loc_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )

        self.fc = nn.Linear(loc_dim, 6)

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