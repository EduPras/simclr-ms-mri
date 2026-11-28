"""MONAI Model Zoo `brats_mri_segmentation` (SegResNet) 3D multi-modal brain MRI backbone."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from monai.bundle import download as monai_bundle_download
from monai.networks.nets import SegResNet

from src.models.backbones.base import BaseLongitudinalBackbone

logger = logging.getLogger(__name__)

DEFAULT_BRATS_NET_DEF: Dict[str, Any] = {
    "spatial_dims": 3,
    "in_channels": 4,
    "out_channels": 3,
    "init_filters": 16,
    "blocks_down": [1, 2, 2, 4],
    "blocks_up": [1, 1, 1],
    "dropout_prob": 0.2,
}


class BraTSSegResNetBackbone(BaseLongitudinalBackbone):
    """3D SegResNet encoder backbone loaded from MONAI Model Zoo `brats_mri_segmentation`.

    BraTS `SegResNet` is natively pretrained on 4-channel 3D brain MRI `[T1c, T1, T2, FLAIR]`
    with GroupNorm and full-resolution `convInit` (no destructive stride-2 stem/maxpool).
    By default, `channel_permutation=(3, 1, 2, 0)` reorders ISBI 2015 `[FLAIR, MPRAGE, T2, PD]`
    into `[PD, MPRAGE(T1), T2, FLAIR]` so T1, T2, and FLAIR align directly with BraTS channels 1..3.
    """

    def __init__(
        self,
        in_channels: int = 4,
        pretrained: bool = True,
        bundle_dir: str = "/content/monai_bundles",
        channel_permutation: Optional[Sequence[int]] = (3, 1, 2, 0),
        allow_offline_fallback: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.bundle_dir = bundle_dir
        self.channel_permutation = tuple(channel_permutation) if channel_permutation is not None else None
        self.pretrained_loaded = False

        net_kwargs = dict(DEFAULT_BRATS_NET_DEF)
        net_kwargs["in_channels"] = in_channels
        ckpt_path: Optional[Path] = None

        if pretrained:
            try:
                bundle_root = Path(bundle_dir)
                bundle_root.mkdir(parents=True, exist_ok=True)
                bundle_path = bundle_root / "brats_mri_segmentation"
                if not (bundle_path / "models" / "model.pt").exists():
                    monai_bundle_download(name="brats_mri_segmentation", bundle_dir=str(bundle_root))

                inf_cfg_path = bundle_path / "configs" / "inference.json"
                if inf_cfg_path.exists():
                    inf_cfg = json.loads(inf_cfg_path.read_text(encoding="utf-8"))
                    net_def = inf_cfg.get("network_def", {})
                    for k in ("init_filters", "blocks_down", "blocks_up", "out_channels", "dropout_prob"):
                        if k in net_def:
                            net_kwargs[k] = net_def[k]

                ckpt_candidate = bundle_path / "models" / "model.pt"
                if not ckpt_candidate.exists():
                    raise FileNotFoundError(f"Expected BraTS model weights at {ckpt_candidate}")
                ckpt_path = ckpt_candidate
            except Exception as exc:
                if not allow_offline_fallback:
                    raise
                logger.warning(
                    "Could not download/load BraTS SegResNet bundle (%s); falling back to random init.",
                    exc,
                )

        self.backbone = SegResNet(**net_kwargs)

        if ckpt_path is not None:
            state = torch.load(str(ckpt_path), map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.backbone.load_state_dict(state, strict=True)
            self.pretrained_loaded = True

        init_filters = int(net_kwargs["init_filters"])
        blocks_down = list(net_kwargs["blocks_down"])
        self.feature_channels = {f"f{i}": init_filters * (2 ** i) for i in range(len(blocks_down))}
        self.embed_dim = init_filters * (2 ** (len(blocks_down) - 1))

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract multi-scale 3D encoder maps `[f0..f3]` (starting at 1x full res) and `pooled`."""
        if self.channel_permutation is not None:
            x = x[:, self.channel_permutation]

        _, down_x = self.backbone.encode(x)
        features: Dict[str, torch.Tensor] = {f"f{i}": feat for i, feat in enumerate(down_x)}
        features["pooled"] = F.adaptive_avg_pool3d(down_x[-1], 1).flatten(1)
        return features

    def configure_phase_b_unfreezing(
        self,
        unfreeze_layers: Sequence[str] | None = None,
    ) -> None:
        """Freeze early BraTS encoder stages and unfreeze deep stages for MS adaptation."""
        targets = unfreeze_layers if unfreeze_layers is not None else ("down_layers.2", "down_layers.3")
        self.freeze_all()
        for layer_name in targets:
            module = self._resolve_submodule(self.backbone, layer_name)
            for param in module.parameters():
                param.requires_grad = True
