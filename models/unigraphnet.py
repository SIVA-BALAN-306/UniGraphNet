# models/unigraphnet.py
"""
UniGraphNet: A three-stage thermal prediction model.

Why combine GCN, U-Net, and Deep U-Net?
  Heat flow in chips isn't just local—it spreads across the entire grid.
  A single convolutional network struggles to capture these long-range effects.
  So we use three complementary models:

  1. GCN (Graph Convolutional Network)
     Treats the grid as a graph of connected cells and learns how heat
     propagates from one cell to its neighbors. Captures long-range effects.

  2. Lightweight U-Net
     A standard encoder-decoder that extracts local spatial features at
     multiple scales. We fuse the GCN output into its bottleneck so that
     global context influences the local feature extraction.

  3. Deep U-Net Head
     A powerful regression model with 4 levels of encoding/decoding.
     Takes the enriched features from both GCN and U-Net and produces
     the final temperature map.

Data flow:
  Input power, floorplan, etc.
    ↓
  GCN extracts global patterns
    ↓
  U-Net extracts local multi-scale patterns (fused with GCN)
    ↓
  Deep U-Net Head combines everything → final temperature prediction

This design works because:
  - GCN handles what convolutions miss (non-local interactions)
  - U-Net handles multi-scale spatial features and their hierarchies
  - Deep U-Net Head has enough capacity to learn complex thermal dynamics
  - The fusion allows each stage to inform the others
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


# Standard double conv block: Conv → BatchNorm → ReLU twice
# This is a building block used throughout the U-Net layers.
# We use it enough times that it makes sense to have it as a helper.
def _double_conv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


# Stage 1: Graph-based convolutions for long-range heat propagation
class GCNStage(nn.Module):
    """
    Uses graph convolutions to let each cell "communicate" with its neighbors.
    The edge_index defines a regular grid graph where each cell connects to
    its 4 neighbors. Two GCN layers allow information to propagate 2 steps away.
    
    Takes: input feature map [B, C, H, W] and the grid graph edges
    Returns: refined features [B, gcn_hidden, H, W]
    """

    def __init__(self, in_channels: int, gcn_hidden: int = 32):
        super().__init__()
        self.conv1 = GCNConv(in_channels, gcn_hidden)
        self.conv2 = GCNConv(gcn_hidden,  gcn_hidden)
        self.norm1 = nn.LayerNorm(gcn_hidden)
        self.norm2 = nn.LayerNorm(gcn_hidden)
        self.drop  = nn.Dropout(p=0.1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        x_flat = x.permute(0, 2, 3, 1).reshape(B, N, C)

        out_list = []
        for b in range(B):
            node_feat = x_flat[b]
            h = self.conv1(node_feat, edge_index).relu()
            h = self.norm1(h)
            h = self.drop(h)
            h = self.conv2(h, edge_index)
            h = self.norm2(h)
            out_list.append(h)

        gcn_out = torch.stack(out_list, dim=0)
        gcn_map = gcn_out.permute(0, 2, 1).reshape(B, -1, H, W)
        return gcn_map


# Stage 2: Multi-scale spatial feature extraction with GCN fusion
class UNetStage(nn.Module):
    """
    A lightweight U-Net that learns multi-scale spatial patterns.
    It encodes down (2 levels), fuses with the GCN map, then decodes back up.
    The fusion point is where we combine global (GCN) and local (U-Net) context.
    
    Returns: feature map [B, unet_hidden, H, W]
    """

    def __init__(self, in_channels: int, gcn_hidden: int = 32,
                 unet_hidden: int = 32):
        super().__init__()
        f = unet_hidden

        self.enc1 = _double_conv(in_channels, f)
        self.enc2 = _double_conv(f, f * 2)
        self.pool = nn.MaxPool2d(2, 2)

        bottleneck_in = f * 2 + gcn_hidden
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(bottleneck_in, f * 2, 1, bias=False),
            nn.BatchNorm2d(f * 2),
            nn.ReLU(inplace=True),
        )
        self.bottleneck = _double_conv(f * 2, f * 4)

        self.up2   = nn.ConvTranspose2d(f * 4, f * 2, 2, stride=2)
        self.dec2  = _double_conv(f * 4, f * 2)

        self.up1   = nn.ConvTranspose2d(f * 2, f, 2, stride=2)
        self.dec1  = _double_conv(f * 2, f)

    @staticmethod
    def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        dh = ref.shape[2] - x.shape[2]
        dw = ref.shape[3] - x.shape[3]
        if dh > 0 or dw > 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        elif dh < 0 or dw < 0:
            x = x[:, :, :ref.shape[2], :ref.shape[3]]
        return x

    def forward(self, x: torch.Tensor, gcn_map: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))

        gcn_ds = F.adaptive_avg_pool2d(gcn_map, s2.shape[2:])
        fused = self.fuse_conv(torch.cat([s2, gcn_ds], dim=1))
        b     = self.bottleneck(self.pool(fused))

        d2 = self.dec2(torch.cat([self._match(self.up2(b), s2), s2], dim=1))
        d1 = self.dec1(torch.cat([self._match(self.up1(d2), s1), s1], dim=1))

        return d1


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3: Deep U-Net Regression Head
# ─────────────────────────────────────────────────────────────────────────────

class DeepUNetHead(nn.Module):
    """
    Full-depth U-Net that receives the original input concatenated with
    the fused U-Net output as additional feature channels.

    in_channels_combined = in_channels + unet_hidden
    """

    def __init__(self, in_channels_combined: int, hidden: int = 32):
        super().__init__()
        f = hidden

        self.enc1 = _double_conv(in_channels_combined, f)
        self.enc2 = _double_conv(f,     f * 2)
        self.enc3 = _double_conv(f * 2, f * 4)
        self.enc4 = _double_conv(f * 4, f * 8)
        self.pool = nn.MaxPool2d(2, 2)

        self.bottleneck = _double_conv(f * 8, f * 16)

        self.up4  = nn.ConvTranspose2d(f * 16, f * 8,  2, stride=2)
        self.dec4 = _double_conv(f * 16, f * 8)

        self.up3  = nn.ConvTranspose2d(f * 8,  f * 4,  2, stride=2)
        self.dec3 = _double_conv(f * 8,  f * 4)

        self.up2  = nn.ConvTranspose2d(f * 4,  f * 2,  2, stride=2)
        self.dec2 = _double_conv(f * 4,  f * 2)

        self.up1  = nn.ConvTranspose2d(f * 2,  f,      2, stride=2)
        self.dec1 = _double_conv(f * 2,  f)

        self.head = nn.Conv2d(f, 1, 1)

    @staticmethod
    def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        dh = ref.shape[2] - x.shape[2]
        dw = ref.shape[3] - x.shape[3]
        if dh > 0 or dw > 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        elif dh < 0 or dw < 0:
            x = x[:, :, :ref.shape[2], :ref.shape[3]]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        b  = self.bottleneck(self.pool(s4))

        d4 = self.dec4(torch.cat([self._match(self.up4(b),  s4), s4], dim=1))
        d3 = self.dec3(torch.cat([self._match(self.up3(d4), s3), s3], dim=1))
        d2 = self.dec2(torch.cat([self._match(self.up2(d3), s2), s2], dim=1))
        d1 = self.dec1(torch.cat([self._match(self.up1(d2), s1), s1], dim=1))

        return self.head(d1)


# ─────────────────────────────────────────────────────────────────────────────
# UniGraphNet – Combined Pipeline Model
# ─────────────────────────────────────────────────────────────────────────────

class UniGraphNet(nn.Module):
    """
    UniGraphNet: End-to-end GCN → U-Net → DeepUNetHead pipeline.

    Parameters
    ----------
    edge_index       : torch.LongTensor [2, E]  ─ precomputed grid graph edges
    in_channels      : int  ─ number of input feature channels (e.g. 9)
    gcn_hidden       : int  ─ hidden size for GCN layers         (default 32)
    unet_hidden      : int  ─ base feature width for U-Net stage  (default 32)
    head_hidden      : int  ─ base feature width for DeepUNetHead (default 32)
    H, W             : int  ─ spatial grid dimensions             (default 60)

    Forward
    -------
    x : torch.Tensor [B, in_channels, H, W]
    → pred : torch.Tensor [B, 1, H, W]  (normalised temperature, 0–1)
    """

    def __init__(
        self,
        edge_index,
        in_channels  : int = 9,
        gcn_hidden   : int = 32,
        unet_hidden  : int = 32,
        head_hidden  : int = 32,
        H: int = 60,
        W: int = 60,
    ):
        super().__init__()
        self.register_buffer("edge_index", edge_index)
        self.H = H
        self.W = W

        # Stage 1: GCN
        self.gcn = GCNStage(
            in_channels=in_channels,
            gcn_hidden=gcn_hidden,
        )

        # Stage 2: U-Net with GCN fusion
        self.unet = UNetStage(
            in_channels=in_channels,
            gcn_hidden=gcn_hidden,
            unet_hidden=unet_hidden,
        )

        # Stage 3: Deep U-Net Head – receives original input + U-Net features
        combined_channels = in_channels + unet_hidden
        self.head = DeepUNetHead(
            in_channels_combined=combined_channels,
            hidden=head_hidden,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stage 1: GCN – long-range cell interactions via graph convolution
        gcn_map = self.gcn(x, self.edge_index)          # [B, gcn_hidden, H, W]

        # Stage 2: U-Net with GCN fusion
        unet_feat = self.unet(x, gcn_map)               # [B, unet_hidden, H, W]

        # Stage 3: Deep U-Net Head
        combined = torch.cat([x, unet_feat], dim=1)     # [B, C + unet_h, H, W]
        pred = self.head(combined)                       # [B, 1, H, W]

        if pred.shape[2:] != x.shape[2:]:
            pred = F.interpolate(pred, size=x.shape[2:], mode="bilinear",
                                 align_corners=False)

        return pred

    def parameter_summary(self) -> dict:
        """Return per-stage and total parameter counts."""
        gcn_p  = sum(p.numel() for p in self.gcn.parameters()  if p.requires_grad)
        unet_p = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        head_p = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        total  = gcn_p + unet_p + head_p
        return {
            "gcn_params":   gcn_p,
            "unet_params":  unet_p,
            "head_params":  head_p,
            "total_params": total,
        }
