"""Abstract base class for multi-scale 3D longitudinal MRI encoder backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Sequence

import torch
import torch.nn as nn


class BaseLongitudinalBackbone(nn.Module, ABC):
    """Unified interface for 3D multi-scale backbones used in SimCLR and Siamese Segmentation."""

    in_channels: int
    embed_dim: int
    feature_channels: Dict[str, int]
    pretrained_loaded: bool

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return ordered multi-scale feature maps (`f0`..`f_{N-1}`) plus `pooled` [B, embed_dim]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return globally pooled representation [B, embed_dim]."""
        return self.forward_features(x)["pooled"]

    def freeze_all(self) -> None:
        """Freeze 100% of backbone parameters."""
        for param in self.parameters():
            param.requires_grad = False

    def _resolve_submodule(self, root: nn.Module, dotted_path: str) -> nn.Module:
        """Resolve dotted module names including ModuleList indices (e.g., 'down_layers.2')."""
        curr: nn.Module = root
        for part in dotted_path.split("."):
            if part.isdigit() and isinstance(curr, (nn.ModuleList, nn.Sequential)):
                curr = curr[int(part)]
            else:
                nxt = getattr(curr, part, None)
                if nxt is None:
                    raise ValueError(f"Module '{type(root).__name__}' has no submodule '{dotted_path}'.")
                curr = nxt
        return curr

    @abstractmethod
    def configure_phase_b_unfreezing(self, unfreeze_layers: Sequence[str] | None = None) -> None:
        """Freeze early layers and unfreeze specified deeper stages for Phase B SimCLR."""

    def set_frozen_bn_eval(self) -> None:
        """Keep normalization running stats frozen for any norm layer with requires_grad=False."""
        for module in self.modules():
            if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.GroupNorm, nn.InstanceNorm3d)):
                params = list(module.parameters())
                if params and not any(p.requires_grad for p in params):
                    module.eval()

    def count_trainable_parameters(self) -> Dict[str, int]:
        """Return counts of trainable and total parameters in the backbone."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"trainable": trainable, "total": total}
