import torch
import torch.nn as nn
import torch.nn.functional as F

class MFPM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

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

    def forward(self, x):
        f1 = self.conv1x1(x)
        f2 = self.dconv2(x)
        f3 = self.dconv3(x)
        f4 = self.dconv4(x)

        f5 = self.global_context(x)
        f5 = F.interpolate(f5, size=x.shape[2:], mode="bilinear", align_corners=False)

        x = torch.cat([f1, f2, f3, f4, f5], dim=1)
        return self.fusion(x)
