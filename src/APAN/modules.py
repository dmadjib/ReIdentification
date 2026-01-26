"""
APAN (Attention Pyramid Attribute Network) Modules
- PAFM: Pyramid Attention Feature Module
- ConvLSTMCell: Convolutional LSTM for sequential modeling
- APANModule: Complete APAN branch
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from src.blocks.PAFM import PAFM
from src.blocks.LSTM import LSTM
from src.blocks.GAP import APANGAP


# ============================================================
# Pyramid Attention Feature Module (PAFM)
# ============================================================

class PAFM(nn.Module):
    """
    Pyramid conv branches (3/5/7) + global context (GAP -> 1x1 -> upsample),
    fuse into attention map, then pixel-wise multiply with features.
    """
    def __init__(self, in_channels: int, proj_channels: int | None = None):
        super().__init__()
        proj_channels = proj_channels if proj_channels is not None else in_channels

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.ReLU(inplace=True),
        )

        self.conv3 = nn.Conv2d(proj_channels, proj_channels, kernel_size=3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(proj_channels, proj_channels, kernel_size=5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(proj_channels, proj_channels, kernel_size=7, padding=3, bias=False)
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
        p_sum = self.conv3(p) + self.conv5(p) + self.conv7(p)
        p_sum = F.relu(self.bn_pyr(p_sum), inplace=True)

        # global context path
        gc = F.adaptive_avg_pool2d(x, 1)   # (B,C,1,1)
        gc = self.gc(gc)                   # (B,proj,1,1)
        gc = F.interpolate(gc, size=(H, W), mode="bilinear", align_corners=False)

        # fuse -> attention
        att = self.fuse(p_sum + gc)
        att = torch.sigmoid(att)           # attention gate in [0,1]

        return x * att


# ============================================================
# ConvLSTM Cell
# ============================================================

class ConvLSTMCell(nn.Module):
    """
    Convolutional LSTM cell for sequential dependency modeling.
    """
    
    def __init__(self, input_channels, hidden_channels, kernel_size=3, bias=True):
        super().__init__()
        assert kernel_size % 2 == 1, "Use odd kernel size for same padding."
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        
        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )
    
    def init_state(self, batch_size, spatial_size, device, dtype):
        """Initialize hidden and cell states."""
        H, W = spatial_size
        h = torch.zeros(batch_size, self.hidden_channels, H, W, device=device, dtype=dtype)
        c = torch.zeros(batch_size, self.hidden_channels, H, W, device=device, dtype=dtype)
        return h, c
    
    def forward(self, x, state):
        """
        Args:
            x: Input features (B, C, H, W)
            state: Tuple of (h, c) hidden states
        Returns:
            Updated (h, c) states
        """
        h, c = state
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        
        # Split into 4 gates: input, forget, output, candidate
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next


# ============================================================
# APAN Module (PAFM + ConvLSTM + GAP)
# ============================================================

class APANModule(nn.Module):
    """
    Attention Pyramid Attribute Network module.
    Takes layer4 features and applies PAFM -> ConvLSTM -> GAP.
    """
    
    def __init__(
        self,
        in_channels=2048,
        pafm_proj_channels=None,
        convlstm_hidden_channels=256,
        convlstm_kernel_size=3,
        num_attributes=12,
        feature_dim=256
    ):
        super().__init__()
        
        self.num_attributes = num_attributes
        self.feature_dim = feature_dim
        
        # PAFM for attention-weighted features
        self.pafm = PAFM(in_channels, proj_channels=pafm_proj_channels)
        
        # ConvLSTM for sequential modeling
        self.convlstm = ConvLSTMCell(
            input_channels=in_channels,
            hidden_channels=convlstm_hidden_channels,
            kernel_size=convlstm_kernel_size,
        )
        
        # Feature projection
        self.fc = nn.Sequential(
            nn.Linear(convlstm_hidden_channels, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Args:
            x: Features from ResNet layer4 (B, 2048, H, W)
        Returns:
            Global feature vector (B, feature_dim) for fusion
        """
        # Apply PAFM
        x = self.pafm(x)
        
        B, C, H, W = x.shape
        
        # Initialize ConvLSTM state
        h, c = self.convlstm.init_state(B, (H, W), device=x.device, dtype=x.dtype)
        
        # Process through ConvLSTM (can be repeated for multiple steps)
        h, c = self.convlstm(x, (h, c))
        
        # GAP: Global Average Pooling on hidden state
        global_feat = F.adaptive_avg_pool2d(h, 1).flatten(1)  # (B, hidden_channels)
        
        # Project to feature_dim
        global_feat = self.fc(global_feat)  # (B, feature_dim)
        
        return global_feat
