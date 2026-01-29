import torch
import torch.nn as nn
import torch.nn.functional as F

class PAFM(nn.Module):
    """
    Pyramid Attention Feature Module (PAFM) from MSPA paper.
    
    Architecture:
    1. Channel reduction (2048 -> reduced_channels, default 512)
    2. Pyramid branches with different kernel sizes (3x3, 5x5, 7x7)
    3. Global context path (GAP -> Conv1x1 -> Upsample)
    4. Fusion and attention map generation
    5. Pixel-wise multiplication with input features
    
    This design reduces parameters from ~360M to ~15-20M by applying
    large kernel convolutions on reduced channels instead of full 2048 channels.
    """
    def __init__(self, in_channels: int, reduced_channels: int = 512):
        super().__init__()
        
        # Step 1: Channel reduction (2048 -> 512)
        # This is the KEY to reducing parameters!
        self.channel_reduction = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),
        )
        
        # Step 2: Pyramid branches on REDUCED channels
        # Each branch has its own projection followed by large kernel conv
        self.pyramid_3x3 = nn.Sequential(
            nn.Conv2d(reduced_channels, reduced_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),
        )
        
        self.pyramid_5x5 = nn.Sequential(
            nn.Conv2d(reduced_channels, reduced_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),
        )
        
        self.pyramid_7x7 = nn.Sequential(
            nn.Conv2d(reduced_channels, reduced_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),
        )
        
        # Additional Conv7x7 after each pyramid branch (as per Figure 4)
        self.post_conv_3 = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=7, padding=3, bias=False)
        self.post_conv_5 = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=7, padding=3, bias=False)
        self.post_conv_7 = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=7, padding=3, bias=False)
        
        # Step 3: Global context path
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),
        )
        
        # Step 4: Fusion layer (combine pyramid features)
        self.fusion = nn.Sequential(
            nn.Conv2d(reduced_channels, reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),
        )
        
        # Step 5: Final projection back to original channels for attention map
        self.attention_conv = nn.Sequential(
            nn.Conv2d(reduced_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )

    def forward(self, x):
        """
        Args:
            x: Input features [B, 2048, H, W] from ResNet layer4
            
        Returns:
            Attention-weighted features [B, 2048, H, W]
        """
        B, C, H, W = x.shape
        
        # Step 1: Reduce channels (2048 -> 512)
        x_reduced = self.channel_reduction(x)  # [B, 512, H, W]
        
        # Step 2: Apply pyramid branches
        p3 = self.pyramid_3x3(x_reduced)
        p3 = self.post_conv_3(p3)
        
        p5 = self.pyramid_5x5(x_reduced)
        p5 = self.post_conv_5(p5)
        
        p7 = self.pyramid_7x7(x_reduced)
        p7 = self.post_conv_7(p7)
        
        # Element-wise sum of pyramid features
        pyramid_sum = p3 + p5 + p7  # [B, 512, H, W]
        
        # Step 3: Global context path
        gc = self.global_context(x)  # [B, 512, 1, 1]
        gc = F.interpolate(gc, size=(H, W), mode="bilinear", align_corners=False)  # [B, 512, H, W]
        
        # Step 4: Fuse pyramid and global context
        fused = self.fusion(pyramid_sum + gc)  # [B, 512, H, W]
        
        # Step 5: Generate attention map and apply to input
        attention_map = self.attention_conv(fused)  # [B, 2048, H, W]
        attention_map = torch.sigmoid(attention_map)  # Normalize to [0, 1]
        
        # Pixel-wise multiplication
        output = x * attention_map  # [B, 2048, H, W]
        
        return output