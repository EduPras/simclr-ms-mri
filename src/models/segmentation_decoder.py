"""Siamese Longitudinal 3D U-Net Decoder with multi-scale feature differencing and FiLM(Δt)."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import BaseLongitudinalBackbone


class TemporalDifferenceFusionBlock3D(nn.Module):
    """Fuses [F_t2, F_t2 - F_t1, |F_t2 - F_t1|] at pyramid scale l into C_out channels."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_channels * 3, out_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, f_t1: torch.Tensor, f_t2: torch.Tensor) -> torch.Tensor:
        diff = f_t2 - f_t1
        concat = torch.cat([f_t2, diff, torch.abs(diff)], dim=1)
        return self.proj(concat)


class TimeFiLM3D(nn.Module):
    """Feature-wise Linear Modulation (FiLM) conditioning bottleneck features on scalar Δt."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, channels * 2),
        )

    def forward(self, feat: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        if delta_t.ndim == 1:
            delta_t = delta_t.unsqueeze(-1)
        params = self.mlp(delta_t)  # [B, 2*C]
        gamma, beta = params.chunk(2, dim=-1)
        gamma = gamma.view(feat.shape[0], feat.shape[1], 1, 1, 1)
        beta = beta.view(feat.shape[0], feat.shape[1], 1, 1, 1)
        return (1.0 + gamma) * feat + beta


class DecoderUpBlock3D(nn.Module):
    """3D upsampling block that dynamically aligns to skip resolution and applies residual 3D convs."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv3d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout3d(p=dropout_p))
        layers.extend(
            [
                nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
                nn.LeakyReLU(0.1, inplace=True),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SiameseLongitudinalUNet3D(nn.Module):
    """Siamese 3D Backbone + Multi-Scale Temporal Difference & FiLM(Δt) Decoder for t2 Mask Prediction."""

    def __init__(
        self,
        backbone: BaseLongitudinalBackbone,
        decoder_channels: Sequence[int] = (256, 128, 64, 32),
        freeze_backbone: bool = True,
        dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        if freeze_backbone:
            self.backbone.freeze_all()

        stage_items = list(backbone.feature_channels.items())
        n_stages = len(stage_items)
        if n_stages < 2:
            raise ValueError(f"Backbone must expose at least 2 feature stages, got {n_stages}.")

        if len(decoder_channels) < n_stages - 1:
            raise ValueError(
                f"Expected at least {n_stages - 1} decoder_channels for {n_stages} backbone stages, "
                f"got {len(decoder_channels)}."
            )
        resolved_dec_channels = list(decoder_channels)[-(n_stages - 1) :]
        d_channels_rev = list(reversed(resolved_dec_channels))  # finest -> coarsest
        stage_out_channels = d_channels_rev + [d_channels_rev[-1]]  # len == n_stages

        self.stage_keys = [k for k, _ in stage_items]
        self.fuse_blocks = nn.ModuleList(
            [
                TemporalDifferenceFusionBlock3D(in_ch, stage_out_channels[idx])
                for idx, (_, in_ch) in enumerate(stage_items)
            ]
        )

        bottleneck_ch = stage_out_channels[-1]
        self.film_bottleneck = TimeFiLM3D(bottleneck_ch)

        up_blocks = []
        curr_ch = bottleneck_ch
        for i in reversed(range(n_stages - 1)):
            skip_ch = stage_out_channels[i]
            out_ch = stage_out_channels[max(i - 1, 0)]
            up_blocks.append(DecoderUpBlock3D(curr_ch, skip_ch, out_ch, dropout_p=dropout_p))
            curr_ch = out_ch
        self.up_blocks = nn.ModuleList(up_blocks)

        finest_out_ch = curr_ch
        # Raw input skip refinement (from 4-channel x_t2 and x_t2 - x_t1 at full resolution)
        self.full_res_head = nn.Sequential(
            nn.Conv3d(finest_out_ch + self.backbone.in_channels * 2, finest_out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(finest_out_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(finest_out_ch, 1, kernel_size=1),
        )

    def forward_with_intermediates(
        self,
        x_t1: torch.Tensor,
        x_t2: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run forward pass returning predicted t2 logits and multi-scale feature difference maps."""
        feats_t1 = self.backbone.forward_features(x_t1)
        feats_t2 = self.backbone.forward_features(x_t2)

        fused = [
            fuse(feats_t1[key], feats_t2[key])
            for fuse, key in zip(self.fuse_blocks, self.stage_keys)
        ]

        b = self.film_bottleneck(fused[-1], delta_t)

        u = b
        n_stages = len(self.stage_keys)
        for step_idx, up_block in enumerate(self.up_blocks):
            skip_idx = (n_stages - 2) - step_idx
            u = up_block(u, fused[skip_idx])

        if u.shape[2:] != x_t2.shape[2:]:
            u = F.interpolate(u, size=x_t2.shape[2:], mode="trilinear", align_corners=False)

        raw_skip = torch.cat([x_t2, x_t2 - x_t1], dim=1)
        logits_t2 = self.full_res_head(torch.cat([u, raw_skip], dim=1))

        ref_key = self.stage_keys[min(1, n_stages - 1)]
        f_diff_norm = torch.norm(feats_t2[ref_key] - feats_t1[ref_key], p=2, dim=1, keepdim=True)

        return {
            "logits_t2": logits_t2,
            "feature_diff_norm": f_diff_norm,
            "bottleneck_diff": b,
        }

    def forward(
        self,
        x_t1: torch.Tensor,
        x_t2: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict t2 lesion segmentation logits [B, 1, H, W, D]."""
        return self.forward_with_intermediates(x_t1, x_t2, delta_t)["logits_t2"]

    def forward_stacked_pair(
        self,
        x_stacked: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Helper for MONAI sliding_window_inference where x_t1 and x_t2 are stacked along channel axis."""
        c = self.backbone.in_channels
        x_t1 = x_stacked[:, :c]
        x_t2 = x_stacked[:, c : 2 * c]
        if delta_t.shape[0] != x_stacked.shape[0]:
            delta_t = delta_t.expand(x_stacked.shape[0], -1)
        return self.forward(x_t1, x_t2, delta_t)
