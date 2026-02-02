import torch
import torch.nn as nn
import torch.nn.functional as F

class PAFM(nn.Module):
    """
    Pyramid conv branches (3/5/7) + global context (GAP -> 1x1 -> upsample),
    fuse into attention map, then pixel-wise multiply with features.
    """
    def __init__(self, in_channels: int, proj_channels: int = 256):
        super().__init__()
        # Force projection to reduced dimension (e.g. 256) to save parameters
        self.proj_channels = proj_channels

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.ReLU(inplace=True),
        )

        self.conv3 = nn.Conv2d(proj_channels, proj_channels, kernel_size=3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(proj_channels, proj_channels, kernel_size=5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(proj_channels, proj_channels, kernel_size=7, padding=3, bias=False)
        # Additional 7x7 conv after each pyramid branch (as described in MSPA PAFM)
        self.post7_3 = nn.Conv2d(proj_channels, proj_channels, kernel_size=7, padding=3, bias=False)
        self.post7_5 = nn.Conv2d(proj_channels, proj_channels, kernel_size=7, padding=3, bias=False)
        self.post7_7 = nn.Conv2d(proj_channels, proj_channels, kernel_size=7, padding=3, bias=False)
        self.bn_pyr = nn.BatchNorm2d(proj_channels)

        self.gc = nn.Sequential(
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.ReLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(proj_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # pyramid path
        p = self.proj(x)
        p3 = self.post7_3(self.conv3(p))
        p5 = self.post7_5(self.conv5(p))
        p7 = self.post7_7(self.conv7(p))
        p_sum = p3 + p5 + p7
        p_sum = F.relu(self.bn_pyr(p_sum), inplace=True)

        # global context path
        gc = F.adaptive_avg_pool2d(x, 1)   # (B,C,1,1)
        gc = self.gc(gc)                   # (B,proj,1,1)
        gc = F.interpolate(gc, size=(H, W), mode="bilinear", align_corners=False)

        # fuse -> attention
        att = self.fuse(p_sum + gc)
        att = torch.sigmoid(att)           # attention gate in [0,1]

        return x * att
