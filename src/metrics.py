"""Reference-based reconstruction metrics.

All three take ``(H, W, C)`` float arrays in [0, 1], **reference first**.

MPSNR is the per-band PSNR averaged over bands; SAM is the mean spectral
angle in degrees; ERGAS is the standard relative global error.

ERGAS convention (important when comparing against published tables): the
prefactor is held at ``100 / 4`` for **both** scale factors, so that x4 and
x8 columns are on one axis. The textbook x8 value is this number divided by
two. Every table in the paper uses the fixed 100/4 convention.
"""

from __future__ import annotations

import numpy as np

ERGAS_FIXED_SCALE = 4.0


def mpsnr(ref: np.ndarray, test: np.ndarray, data_range: float = 1.0,
          eps: float = 1e-15):
    """Mean per-band PSNR in dB. Returns ``(mean, per_band_list)``."""
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if ref.shape != test.shape:
        raise ValueError(f"shape mismatch: {ref.shape} vs {test.shape}")
    mse_c = np.mean((ref - test) ** 2, axis=(0, 1))
    mse_c = np.clip(mse_c, eps, None)
    per_band = 10.0 * np.log10((data_range ** 2) / mse_c)
    return float(per_band.mean()), per_band.tolist()


def sam(ref: np.ndarray, test: np.ndarray, eps: float = 1e-8,
        in_degrees: bool = True) -> float:
    """Mean spectral angle mapper over pixels with non-degenerate spectra."""
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if ref.shape != test.shape or ref.ndim != 3:
        raise ValueError("ref/test must have equal shape and be (H, W, C)")
    R = ref.reshape(-1, ref.shape[-1])
    T = test.reshape(-1, test.shape[-1])
    dot = np.einsum("ij,ij->i", R, T)
    denom = np.linalg.norm(R, axis=1) * np.linalg.norm(T, axis=1)
    valid = denom > eps
    if not np.any(valid):
        return 0.0
    cos_theta = np.clip(dot[valid] / denom[valid], -1.0, 1.0)
    angles = np.arccos(cos_theta)
    if in_degrees:
        angles = angles * (180.0 / np.pi)
    return float(np.mean(angles))


def ergas(ref: np.ndarray, test: np.ndarray, eps: float = 1e-15) -> float:
    """Relative global error, fixed 100/4 prefactor (see module docstring)."""
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if ref.shape != test.shape or ref.ndim != 3:
        raise ValueError("ref/test must have equal shape and be (H, W, C)")
    mse_c = np.mean((ref - test) ** 2, axis=(0, 1))
    mu_c = np.maximum(np.mean(ref, axis=(0, 1)), eps)
    s = np.mean(mse_c / (mu_c ** 2))
    return float(100.0 / ERGAS_FIXED_SCALE * np.sqrt(s))


def evaluate_all(ref: np.ndarray, test: np.ndarray) -> dict:
    """All three metrics as a dict, for one scene."""
    m, _ = mpsnr(ref, test)
    return {"mpsnr": m, "sam": sam(ref, test), "ergas": ergas(ref, test)}


def to_hwc(x) -> np.ndarray:
    """Convert a torch (1, C, H, W) or (C, H, W) tensor to numpy (H, W, C)."""
    import torch
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.dim() == 4:
            x = x[0]
        return x.permute(1, 2, 0).numpy()
    x = np.asarray(x)
    return x if x.ndim == 3 and x.shape[-1] < x.shape[0] else x
