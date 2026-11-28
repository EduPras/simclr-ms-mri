"""Modular 3D longitudinal MRI backbones and factory builder."""

from __future__ import annotations

from typing import Any, Dict

from src.models.backbones.base import BaseLongitudinalBackbone
from src.models.backbones.brats_segresnet import BraTSSegResNetBackbone
from src.models.backbones.medicalnet_resnet import MedicalNet3DResNet18, inflate_conv3d_from_1ch


def build_backbone(backbone_cfg: Dict[str, Any]) -> BaseLongitudinalBackbone:
    """Instantiate a longitudinal 3D backbone from `cfg['backbone']`."""
    name = str(backbone_cfg.get("model_name", "resnet18")).lower()
    in_channels = int(backbone_cfg.get("in_channels", 4))
    pretrained = bool(backbone_cfg.get("pretrained", True))
    allow_offline_fallback = bool(backbone_cfg.get("allow_offline_fallback", False))

    if name in ("resnet18", "medicalnet_resnet18"):
        return MedicalNet3DResNet18(
            in_channels=in_channels,
            pretrained=pretrained,
            allow_offline_fallback=allow_offline_fallback,
        )

    if name in ("brats_segresnet", "brats_mri_segmentation", "segresnet"):
        return BraTSSegResNetBackbone(
            in_channels=in_channels,
            pretrained=pretrained,
            bundle_dir=str(backbone_cfg.get("bundle_dir", "/content/monai_bundles")),
            channel_permutation=backbone_cfg.get("channel_permutation", (3, 1, 2, 0)),
            allow_offline_fallback=allow_offline_fallback,
        )

    raise ValueError(
        f"Unsupported backbone model_name='{name}'. "
        "Choose 'resnet18' (MedicalNet) or 'brats_segresnet' (MONAI BraTS SegResNet)."
    )


__all__ = [
    "BaseLongitudinalBackbone",
    "MedicalNet3DResNet18",
    "BraTSSegResNetBackbone",
    "inflate_conv3d_from_1ch",
    "build_backbone",
]
