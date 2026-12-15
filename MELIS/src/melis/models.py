"""Neural network architectures for MELIS pixel-level methane plume segmentation (v2).

Includes three compact, parameter-matched architectures (~180K-240K params) designed to
generalize cleanly on ~500 hyperspectral patches without memorizing scene terrain:
  1. MultispectralUNet        : Baseline A simulating conventional 6-band multispectral sensors
                                (4 VIS/NIR + 2 broad averaged SWIR bands — cannot resolve narrow CH4 lines).
  2. Hyperspectral2DUNet      : Baseline B standard 2D U-Net over all 56 Beer-Lambert channels
                                (no explicit spectral-axis convolutions or spectral deep supervision).
  3. SpectralSpatialHybridUNet: Proposed MELIS architecture combining a deeply-supervised 1D/3D
                                Spectral Depth Stem along the 52 contiguous SWIR wavelengths
                                (explicitly learning narrowband CH4 absorption fingerprints per pixel)
                                with a compact 2D spatial morphology U-Net.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock2D(nn.Module):
    """Two 3x3 spatial convolutions with GroupNorm, SiLU, and spatial dropout."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        groups = min(8, out_ch)
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SqueezeExcite2D(nn.Module):
    """Channel attention block emphasizing discriminative spectral-spatial features."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class CompactUNet2D(nn.Module):
    """Compact 3-stage 2D U-Net (64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64) with strong regularization."""

    def __init__(self, in_ch: int, base_ch: int = 16, dropout: float = 0.25):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4

        self.enc1 = ConvBlock2D(in_ch, c1, dropout=dropout * 0.3)
        self.enc2 = ConvBlock2D(c1, c2, dropout=dropout * 0.6)
        self.enc3 = ConvBlock2D(c2, c3, dropout=dropout)
        self.bottleneck = nn.Sequential(ConvBlock2D(c3, c4, dropout=dropout), SqueezeExcite2D(c4))

        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock2D(c3 * 2, c3, dropout=dropout * 0.6)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock2D(c2 * 2, c2, dropout=dropout * 0.3)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(ConvBlock2D(c1 * 2, c1), SqueezeExcite2D(c1))

        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class MultispectralUNet(nn.Module):
    """Baseline A: Simulates a conventional 6-band multispectral satellite (4 VIS/NIR + 2 broad SWIR)."""

    def __init__(self, n_ctx: int = 4, n_swir: int = 52, base_ch: int = 16, dropout: float = 0.25):
        super().__init__()
        self.n_ctx = n_ctx
        self.n_swir = n_swir
        self.unet = CompactUNet2D(in_ch=n_ctx + 2, base_ch=base_ch, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = x[:, : self.n_ctx]
        swir = x[:, self.n_ctx : self.n_ctx + self.n_swir]
        mid = self.n_swir // 2
        swir_b1 = swir[:, :mid].mean(dim=1, keepdim=True)
        swir_b2 = swir[:, mid:].mean(dim=1, keepdim=True)
        return self.unet(torch.cat([ctx, swir_b1, swir_b2], dim=1))


class Hyperspectral2DUNet(nn.Module):
    """Baseline B: Standard 2D U-Net operating directly on all 56 channels (no explicit spectral convolutions)."""

    def __init__(self, n_ctx: int = 4, n_swir: int = 52, base_ch: int = 16, dropout: float = 0.25):
        super().__init__()
        self.unet = CompactUNet2D(in_ch=n_ctx + n_swir, base_ch=base_ch, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.unet(x)


class SpectralDepthStem1D(nn.Module):
    """Pure pixel-wise spectral depth analyzer using 1D convolutions along wavelength (lambda).

    Because every filter has 1x1 spatial receptive field, this branch CANNOT memorize spatial
    terrain textures—it is forced to learn pure narrowband CH4 absorption fingerprints directly
    from the 52-band Beer-Lambert SWIR residual spectrum, supervised via an auxiliary pixel logit.
    """

    def __init__(self, n_swir: int = 52, out_ch: int = 24, dropout: float = 0.2):
        super().__init__()
        # Multi-scale spectral depth convolutions along lambda (implemented as Conv3d with 1x1 spatial)
        # Input: (B, 2, D=52, H, W) = [Beer-Lambert residual Z(lambda), 1st spectral derivative dZ/dlambda]
        self.spec_conv = nn.Sequential(
            nn.Conv3d(2, 12, kernel_size=(7, 1, 1), stride=(2, 1, 1), padding=(3, 0, 0), bias=False),
            nn.GroupNorm(4, 12),
            nn.SiLU(inplace=True),
            nn.Conv3d(12, 16, kernel_size=(5, 1, 1), stride=(2, 1, 1), padding=(2, 0, 0), bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv3d(16, 16, kernel_size=(5, 1, 1), stride=(2, 1, 1), padding=(2, 0, 0), bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 2, n_swir, 2, 2)
            d_out = self.spec_conv(dummy)
            flat_ch = d_out.shape[1] * d_out.shape[2]

        # Also include a direct learned linear matched-filter projection on the 52 SWIR bands!
        self.linear_mf = nn.Conv2d(n_swir, 8, kernel_size=1, bias=True)

        self.proj = nn.Sequential(
            nn.Conv2d(flat_ch + 8, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout),
            SqueezeExcite2D(out_ch),
        )
        # Auxiliary pixel-wise spectral-only logit (deep supervision)
        self.aux_head = nn.Conv2d(out_ch, 1, kernel_size=1)

    def forward(self, swir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # swir: (B, D=52, H, W) Beer-Lambert detrended log-radiance residual
        # Compute 1st finite difference along wavelength (sharp absorption edges)
        d_swir = torch.zeros_like(swir)
        d_swir[:, 1:-1] = 0.5 * (swir[:, 2:] - swir[:, :-2])
        d_swir[:, 0] = swir[:, 1] - swir[:, 0]
        d_swir[:, -1] = swir[:, -1] - swir[:, -2]

        x3d = torch.stack([swir, d_swir], dim=1)  # (B, 2, D, H, W)
        h = self.spec_conv(x3d)
        b, c3, d_prime, h_sp, w_sp = h.shape
        h_flat = h.reshape(b, c3 * d_prime, h_sp, w_sp)

        mf_feat = self.linear_mf(swir)
        spec_feat = self.proj(torch.cat([h_flat, mf_feat], dim=1))
        aux_logit = self.aux_head(spec_feat)
        return spec_feat, aux_logit


class SpectralSpatialHybridUNet(nn.Module):
    """Proposed MELIS v2 Architecture: Deeply-Supervised Spectral Depth Stem + 2D Spatial U-Net."""

    def __init__(self, n_ctx: int = 4, n_swir: int = 52, base_ch: int = 16, dropout: float = 0.25):
        super().__init__()
        self.n_ctx = n_ctx
        self.n_swir = n_swir

        self.spectral_stem = SpectralDepthStem1D(n_swir=n_swir, out_ch=24, dropout=dropout * 0.8)
        self.context_stem = nn.Sequential(
            nn.Conv2d(n_ctx, 8, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.SiLU(inplace=True),
        )
        # Fuse spectral depth features (24) + spectral-only probability map (1) + VIS/NIR context (8)
        self.unet = CompactUNet2D(in_ch=24 + 1 + 8, base_ch=base_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        ctx = x[:, : self.n_ctx]
        swir = x[:, self.n_ctx : self.n_ctx + self.n_swir]
        f_spec, aux_logit = self.spectral_stem(swir)
        f_ctx = self.context_stem(ctx)
        aux_prob = torch.sigmoid(aux_logit)
        fused = torch.cat([f_spec, aux_prob, f_ctx], dim=1)
        out_logit = self.unet(fused)
        if return_aux:
            return out_logit, aux_logit
        return out_logit


def build_model(name: str, n_ctx: int = 4, n_swir: int = 52, base_ch: int = 16, dropout: float = 0.25) -> nn.Module:
    registry = {
        "multispectral_unet": MultispectralUNet,
        "hyperspectral_2d_unet": Hyperspectral2DUNet,
        "spectral_spatial_hybrid": SpectralSpatialHybridUNet,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(registry)}")
    return registry[name](n_ctx=n_ctx, n_swir=n_swir, base_ch=base_ch, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
