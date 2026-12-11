"""Test-set loading for the CAVE and Harvard fusion benchmarks.

Expected format
---------------
One HDF5 file per benchmark split, with datasets

    GT     (N, 31, H, W)   ground-truth hyperspectral cube, float in [0, 1]
    RGB    (N,  3, H, W)   co-registered high-resolution multispectral capture
    LRHSI  (N, 31, H/r, W/r)   optional; regenerated when absent or when the
                               config asks for it

Test splits used in the paper: CAVE = 11 scenes at 512x512x31,
Harvard = 10 scenes at 1000x1000x31.

Regenerating the low-resolution capture
---------------------------------------
``regenerate: true`` in the config rebuilds LR-HSI from GT with the config's
own operator instead of trusting whatever is stored in the file. This is
NOT optional bookkeeping: a stored capture produced by a different
degradation (e.g. plain bicubic) silently changes the benchmark and moves
the numbers by several dB. Keep it true unless you know the stored capture
was produced by the same operator.

See README.md for where to obtain CAVE and Harvard.
"""

from __future__ import annotations

import os

import numpy as np
import torch


class FusionTestSet:
    """Lazy accessor over one benchmark split."""

    def __init__(self, path: str, scale: int, regenerate: bool = True,
                 operator=None, gamma: float = 1.0, limit: int | None = None):
        self.path = str(path)
        self.scale = int(scale)
        self.regenerate = bool(regenerate)
        self.operator = operator
        self.gamma = float(gamma)

        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"benchmark file not found: {self.path}\n"
                "Set `data.path` in the config to your local copy; see "
                "README.md section 'Data' for how to obtain and lay out "
                "the CAVE and Harvard benchmarks."
            )

        import h5py
        with h5py.File(self.path, "r") as f:
            keys = set(f.keys())
            for required in ("GT", "RGB"):
                if required not in keys:
                    raise KeyError(
                        f"{self.path} is missing dataset {required!r}; "
                        f"found {sorted(keys)}"
                    )
            self.n = int(f["GT"].shape[0])
            self.shape = tuple(f["GT"].shape)
            self.has_stored_lr = "LRHSI" in keys
        self.n = self.n if limit is None else min(self.n, int(limit))

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        for i in range(self.n):
            yield self[i]

    def __getitem__(self, index: int):
        """Return ``(msi, lr_hsi, gt)`` as (1, C, H, W) float32 tensors."""
        import h5py
        with h5py.File(self.path, "r") as f:
            gt = torch.from_numpy(np.asarray(f["GT"][index], dtype=np.float32))[None]
            msi = torch.from_numpy(np.asarray(f["RGB"][index], dtype=np.float32))[None]
            lr = None
            if self.has_stored_lr and not self.regenerate:
                lr = torch.from_numpy(
                    np.asarray(f["LRHSI"][index], dtype=np.float32))[None]

        if lr is None:
            if self.operator is None:
                raise RuntimeError(
                    "no stored LRHSI and no operator supplied to regenerate it"
                )
            with torch.no_grad():
                lr = self.operator.forward(gt)
        return msi, lr, gt


def build_testset(cfg, operator=None) -> FusionTestSet:
    d = cfg["data"]
    return FusionTestSet(
        path=d["path"],
        scale=int(cfg["scale"]),
        regenerate=bool(d.get("regenerate", True)),
        operator=operator,
        gamma=float(cfg["degradation"].get("gamma", 1.0)),
        limit=d.get("limit"),
    )
