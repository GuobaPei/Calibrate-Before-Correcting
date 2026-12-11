"""Backbone registry.

The method in this paper is a *wrapper*: it takes whatever a frozen fusion
network produced and keeps solving the inverse problem at test time. It
therefore needs only one thing from a backbone -- a callable

    forward(msi, lr_hsi) -> (1, C, H, W) prediction in [0, 1]

Three backends ship here:

``bicubic``     a weight-free reference backbone. It needs no checkpoint and
                no downloads, so the entire pipeline (calibration,
                correction, metrics, diagnostics) runs end to end out of the
                box. Use it to verify the implementation and to see the
                correction mechanism at work; its absolute numbers are of
                course far below the trained rows in the paper.

``baseline``    one of the released checkpoints of the paper's nine
                backbones (``backbone.weights``), rebuilt from its own code
                (``backbone.repo``) by ``baselines/adapters.py``. This is how
                the trained rows are reproduced; baselines/README.md lists
                every checkpoint and how to obtain the upstream code.

``checkpoint``  loads a TorchScript module or a pickled ``nn.Module`` from
                ``backbone.path`` and calls it as ``model(msi, lr_hsi)``.
                Use it for a network of your own.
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
                "For the paper's backbones use backbone.kind='baseline' "
                "with a released checkpoint; see baselines/README.md."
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


class BaselineBackbone:
    """A released checkpoint, rebuilt by baselines/adapters.py."""

    name = "baseline"
    requires_weights = True

    def __init__(self, scale: int, weights: str | None = None, repo: str | None = None,
                 device="cpu", **_):
        import os
        if not weights or not os.path.exists(weights):
            raise FileNotFoundError(
                f"backbone.weights not found: {weights!r}; download it from the "
                "Releases page (baselines/README.md lists every file)")
        from baselines.adapters import build
        self._fwd, e = build(weights, repo=repo, device=device)
        if int(e["bench"][-1]) != int(scale):
            raise ValueError(f"{e['file']} was trained for {e['bench']}, "
                             f"but the config is x{scale}")
        self.name = e["file"]

    @torch.no_grad()
    def forward(self, msi: torch.Tensor, lr_hsi: torch.Tensor) -> torch.Tensor:
        return self._fwd(msi, lr_hsi).clamp(0.0, 1.0)

    __call__ = forward


REGISTRY = {"bicubic": BicubicBackbone, "baseline": BaselineBackbone,
            "checkpoint": CheckpointBackbone}


def build_backbone(cfg, device="cpu"):
    b = dict(cfg.get("backbone", {"kind": "bicubic"}))
    kind = b.pop("kind", "bicubic")
    if kind not in REGISTRY:
        raise ValueError(f"unknown backbone kind {kind!r}; "
                         f"available: {sorted(REGISTRY)}")
    return REGISTRY[kind](scale=int(cfg["scale"]), device=device, **b)
