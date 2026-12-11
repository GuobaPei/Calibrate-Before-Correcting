"""Backbone registry.

The method in this paper is a *wrapper*: it takes whatever a frozen fusion
network produced and keeps solving the inverse problem at test time. It
therefore needs only one thing from a backbone -- a callable

    forward(msi, lr_hsi) -> (1, C, H, W) prediction in [0, 1]

Two backends ship here:

``bicubic``     a weight-free reference backbone. It needs no checkpoint and
                no downloads, so the entire pipeline (calibration,
                correction, metrics, diagnostics) runs end to end out of the
                box. Use it to verify the implementation and to see the
                correction mechanism at work; its absolute numbers are of
                course far below the trained rows in the paper.

``checkpoint``  loads a TorchScript module or a pickled ``nn.Module`` from
                ``backbone.path`` and calls it as ``model(msi, lr_hsi)``.
                This is how the trained rows are reproduced.

Trained weights are not redistributed here: the competitor architectures and
their checkpoints belong to their original authors and are obtained from the
repositories cited in the paper; our own trained checkpoints are far larger
than a supplementary upload permits. README.md lists exactly which
checkpoint produces which row.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class BicubicBackbone:
    """Weight-free reference: bicubic upsampling of the LR capture."""

    name = "bicubic"
    requires_weights = False

    def __init__(self, scale: int, **_):
        self.scale = int(scale)

    @torch.no_grad()
    def forward(self, msi: torch.Tensor, lr_hsi: torch.Tensor) -> torch.Tensor:
        target = msi.shape[-2:]
        out = F.interpolate(lr_hsi, size=target, mode="bicubic",
                            align_corners=False)
        return out.clamp(0.0, 1.0)

    __call__ = forward


class CheckpointBackbone:
    """Wraps a serialized fusion network."""

    name = "checkpoint"
    requires_weights = True

    def __init__(self, scale: int, path: str | None = None, device="cpu",
                 msi_first: bool = True, **_):
        if not path:
            raise ValueError(
                "backbone.path is required for backbone.kind='checkpoint'. "
                "Point it at a TorchScript archive or a pickled nn.Module "
                "whose forward signature is (msi, lr_hsi)."
            )
        import os
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"backbone checkpoint not found: {path}\n"
                "See README.md section 'Checkpoints' for which checkpoint "
                "corresponds to which table row."
            )
        self.scale = int(scale)
        self.msi_first = bool(msi_first)
        try:
            self.model = torch.jit.load(path, map_location=device)
        except Exception:
            obj = torch.load(path, map_location=device, weights_only=False)
            self.model = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
        if hasattr(self.model, "eval"):
            self.model.eval()

    @torch.no_grad()
    def forward(self, msi: torch.Tensor, lr_hsi: torch.Tensor) -> torch.Tensor:
        args = (msi, lr_hsi) if self.msi_first else (lr_hsi, msi)
        return self.model(*args).clamp(0.0, 1.0)

    __call__ = forward


REGISTRY = {"bicubic": BicubicBackbone, "checkpoint": CheckpointBackbone}


def build_backbone(cfg, device="cpu"):
    b = dict(cfg.get("backbone", {"kind": "bicubic"}))
    kind = b.pop("kind", "bicubic")
    if kind not in REGISTRY:
        raise ValueError(f"unknown backbone kind {kind!r}; "
                         f"available: {sorted(REGISTRY)}")
    return REGISTRY[kind](scale=int(cfg["scale"]), device=device, **b)
