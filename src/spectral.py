"""Spectral response R mapping hyperspectral bands to multispectral bands.

R is a column-normalized (n_hsi, n_msi) response matrix.  Released benchmark
configs load the public Nikon D700 response; the Gaussian response below is a
synthetic fallback for self-tests and user-created data.

R is treated as *known* throughout: benchmark configs load the response that
was used to synthesize their co-registered multispectral capture.  The
Gaussian constructor remains available for self-tests and user-created data.
The paper's finite-grid nonlinearity selector projects each candidate's
post-MCC HR-HSI estimate through this response and compares it with the
observed HR-MSI, including the benchmark's fixed storage-conversion gain.
"""

from __future__ import annotations

import numpy as np
import torch


def default_spectral_response(hsi_bands: int, msi_bands: int, device=None,
                              dtype=torch.float32) -> torch.Tensor:
    """Construct a synthetic Gaussian response for self-tests or new data."""
    bands = torch.arange(hsi_bands, device=device, dtype=dtype)
    if msi_bands == 3:
        centers = torch.tensor([hsi_bands - 1, (hsi_bands - 1) / 2, 0],
                               device=device, dtype=dtype)
    else:
        centers = torch.linspace(hsi_bands - 1, 0, msi_bands,
                                 device=device, dtype=dtype)
    sigma = max(float(hsi_bands) / (2.5 * max(msi_bands, 1)), 1.0)
    response = torch.exp(-0.5 * ((bands[:, None] - centers[None, :]) / sigma) ** 2)
    return response / response.sum(dim=0, keepdim=True).clamp_min(1e-12)


def load_spectral_response(path, hsi_bands: int, msi_bands: int, device=None,
                           dtype=torch.float32) -> torch.Tensor:
    """Load an ``.npy`` response, accepting either orientation."""
    if path is None:
        return default_spectral_response(hsi_bands, msi_bands, device, dtype)
    arr = np.load(path)
    response = torch.as_tensor(arr, device=device, dtype=dtype)
    if response.shape == (msi_bands, hsi_bands):
        response = response.t().contiguous()
    if response.shape != (hsi_bands, msi_bands):
        raise ValueError(f"spectral response must be {(hsi_bands, msi_bands)} "
                         f"or its transpose, got {tuple(response.shape)}")
    return response / response.sum(dim=0, keepdim=True).clamp_min(1e-12)


def project(x: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
    """R^T x : (B, C, H, W) -> (B, M, H, W)."""
    return torch.einsum("bchw,cm->bmhw", x, response)


def project_adjoint(y: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
    """Adjoint of :func:`project` : (B, M, H, W) -> (B, C, H, W)."""
    return torch.einsum("bmhw,cm->bchw", y, response)
