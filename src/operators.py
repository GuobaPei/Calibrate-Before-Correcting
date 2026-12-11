"""Forward degradation operators and their adjoints.

The observation model that the whole method is built around is

    y_lr = g_gamma( D_w( x ) )          (spatial / hyperspectral capture)
    y_ms = R^T x                        (spectral / multispectral capture)

where

    D_w   blurs with a point-spread function w and then decimates by `scale`,
    g_gamma is an optional entrywise monotone nonlinearity g(t) = t ** gamma,
    R     is the spectral response that maps HSI bands to MSI bands.

Everything here is plain dense/FFT arithmetic: there are no custom CUDA
kernels, so results are bit-comparable across PyTorch builds.

Convention: tensors are (B, C, H, W) float32 in [0, 1].
"""

from __future__ import annotations

import numpy as np
import torch


# --------------------------------------------------------------------------
# Point-spread functions
# --------------------------------------------------------------------------

def gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    """Normalized 1-D Gaussian, matching OpenCV's ``getGaussianKernel``."""
    half = (ksize - 1) * 0.5
    idx = np.arange(ksize, dtype=np.float64) - half
    k = np.exp(-(idx ** 2) / (2.0 * sigma * sigma))
    return (k / k.sum())[:, None]


def isotropic_gaussian_psf(sigma: float, ksize: int | None = None) -> np.ndarray:
    """Separable isotropic Gaussian PSF.

    The benchmark protocol ties the kernel width to the scale factor,
    ``sigma = 0.5 * scale``, and sizes the support at three standard
    deviations: ``ksize = 2 * ceil(3 * sigma) + 1``.
    """
    if ksize is None:
        ksize = 2 * int(np.ceil(3 * sigma)) + 1
    k = gaussian_kernel_1d(ksize, sigma)
    return k @ k.T


def anisotropic_gaussian_psf(ksize: int, sigma_x: float, sigma_y: float,
                             theta_deg: float) -> np.ndarray:
    """Rotated anisotropic Gaussian PSF (``theta`` in degrees)."""
    cen = ksize // 2
    ax = np.arange(ksize) - cen
    xx, yy = np.meshgrid(ax, ax)
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    xr = c * xx + s * yy
    yr = -s * xx + c * yy
    psf = np.exp(-0.5 * ((xr / sigma_x) ** 2 + (yr / sigma_y) ** 2))
    return psf / psf.sum()


def motion_psf(length: int, theta_deg: float, ksize: int = 21) -> np.ndarray:
    """Straight-line motion blur PSF.

    The line is oversampled four times per pixel and accumulated onto the
    nearest grid cell, then renormalized. The oversampling factor is part of
    the published protocol: sampling the line at a different rate produces a
    measurably different kernel.
    """
    cen = ksize // 2
    psf = np.zeros((ksize, ksize), dtype=np.float64)
    cm = np.cos(np.deg2rad(theta_deg))
    sm = np.sin(np.deg2rad(theta_deg))
    for t in np.linspace(-(length - 1) / 2.0, (length - 1) / 2.0, length * 4):
        xi = int(round(cen + t * cm))
        yi = int(round(cen + t * sm))
        if 0 <= xi < ksize and 0 <= yi < ksize:
            psf[yi, xi] += 1.0
    if psf.sum() == 0:                      # degenerate length-1 case
        psf[cen, cen] = 1.0
    return psf / psf.sum()


def compose_psf(psf_a: np.ndarray, psf_b: np.ndarray) -> np.ndarray:
    """Convolve two PSFs on the support of the first, renormalized.

    The composed operator is an anisotropic Gaussian followed by a motion
    blur; because both are linear and shift invariant, the pair collapses to
    the single filter returned here ('same' support, matching the protocol).
    """
    from scipy.signal import convolve2d
    psf = convolve2d(psf_a, psf_b, mode="same")
    return psf / psf.sum()


# --------------------------------------------------------------------------
# PSF -> optical transfer function
# --------------------------------------------------------------------------

def psf2otf(psf: np.ndarray, shape) -> np.ndarray:
    """Optical transfer function of ``psf`` on a grid of size ``shape``.

    Zero-pads the PSF into the corner of the output grid and circularly
    shifts it so that the PSF centre sits at index (0, 0); this is the
    standard MATLAB ``psf2otf`` convention and it keeps the operator
    zero-phase (no half-pixel drift between D and its adjoint).
    """
    psf = np.asarray(psf, dtype=np.float64)
    if not np.any(psf):
        return np.zeros(shape, dtype=np.complex128)
    padded = np.zeros(shape, dtype=np.float64)
    padded[:psf.shape[0], :psf.shape[1]] = psf
    for axis, n in enumerate(psf.shape):
        padded = np.roll(padded, -(n // 2), axis=axis)
    return np.fft.fft2(padded)


_OTF_CACHE: dict = {}


def otf_tensor(psf: np.ndarray, shape, device, cache_key=None) -> torch.Tensor:
    """OTF as a broadcastable complex tensor of shape (1, 1, H, W)."""
    if cache_key is not None:
        hit = _OTF_CACHE.get((cache_key, tuple(shape), str(device)))
        if hit is not None:
            return hit
    otf = psf2otf(psf, shape)
    out = torch.from_numpy(otf.copy()).to(device=device, dtype=torch.complex64)[None, None]
    if cache_key is not None:
        _OTF_CACHE[(cache_key, tuple(shape), str(device))] = out
    return out


# --------------------------------------------------------------------------
# The linear operator D and its adjoint
# --------------------------------------------------------------------------

def blur(x: torch.Tensor, otf: torch.Tensor) -> torch.Tensor:
    """Circular convolution in the Fourier domain."""
    return torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * otf, dim=(-2, -1)).real


def decimate(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Stride sampling starting at index 0 (the protocol's phase)."""
    return x[:, :, 0::scale, 0::scale]


def upsample_zero(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Adjoint of ``decimate``: zero insertion on the same phase."""
    b, c, h, w = x.shape
    out = torch.zeros(b, c, h * scale, w * scale, device=x.device, dtype=x.dtype)
    out[:, :, ::scale, ::scale] = x
    return out


class SpatialOperator:
    """``D`` = blur by ``psf`` then decimate by ``scale``, plus its adjoint.

    The adjoint uses the conjugate OTF, so ``<D x, y> == <x, D^T y>`` holds to
    float precision. ``verify_adjoint`` in this module checks it.
    """

    def __init__(self, psf: np.ndarray, scale: int, cache_key=None):
        self.psf = np.asarray(psf, dtype=np.float64)
        self.scale = int(scale)
        self.cache_key = cache_key

    def _otf(self, x: torch.Tensor) -> torch.Tensor:
        return otf_tensor(self.psf, x.shape[-2:], x.device, self.cache_key)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return decimate(blur(x, self._otf(x)), self.scale)

    def adjoint(self, r: torch.Tensor) -> torch.Tensor:
        x = upsample_zero(r, self.scale)
        return blur(x, torch.conj(self._otf(x)))

    __call__ = forward


class ComposedOperator(SpatialOperator):
    """Composed protocol operator: anisotropic Gaussian * motion, then gamma.

    The linear part is a single PSF (the convolution of the two kernels). The
    entrywise nonlinearity ``g(t) = t ** gamma`` is applied *after*
    decimation, so it corrupts the hyperspectral capture but not the
    co-registered multispectral capture.  The latter supplies the post-MCC
    HR-MSI consistency score used by ``calibrate.select_gamma``.
    """

    def __init__(self, psf: np.ndarray, scale: int, gamma: float = 1.0, cache_key=None):
        super().__init__(psf, scale, cache_key)
        self.gamma = float(gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        if self.gamma != 1.0:
            y = y.clamp_min(0.0) ** self.gamma
        return y

    def linear_forward(self, x: torch.Tensor) -> torch.Tensor:
        """``D`` without the nonlinearity (the part the correction inverts)."""
        return super().forward(x)


def build_operator(cfg) -> SpatialOperator:
    """Construct the operator named by a config's ``degradation`` block."""
    scale = int(cfg["scale"])
    deg = cfg["degradation"]
    family = deg["family"]

    if family == "gaussian":
        sigma = float(deg.get("sigma", 0.5 * scale))
        psf = isotropic_gaussian_psf(sigma)
        return SpatialOperator(psf, scale, cache_key=("gauss", sigma))

    if family == "composed":
        g = deg["gaussian"]
        m = deg["motion"]
        psf = compose_psf(
            anisotropic_gaussian_psf(int(g["ksize"]), float(g["sigma_x"]),
                                     float(g["sigma_y"]), float(g["theta_deg"])),
            motion_psf(int(m["length"]), float(m["theta_deg"])),
        )
        return ComposedOperator(psf, scale, gamma=float(deg.get("gamma", 1.0)),
                                cache_key=("composed", str(deg)))

    raise ValueError(f"unknown degradation family: {family!r}")


# --------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------

def verify_adjoint(op: SpatialOperator, shape=(1, 4, 64, 64), seed=0,
                   tol=1e-4) -> float:
    """Return the relative dot-product mismatch ``|<Dx,y> - <x,D^T y>|``.

    A correct adjoint is what makes the correction step a descent direction;
    if this is not ~0 the back-projection will not converge.
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(shape, generator=gen)
    y = torch.rand((shape[0], shape[1], shape[2] // op.scale, shape[3] // op.scale),
                   generator=gen)
    # Adjointness is a property of the LINEAR part only; an operator carrying
    # an entrywise nonlinearity is tested on the map its adjoint pairs with.
    lin = getattr(op, "linear_forward", op.forward)
    lhs = (lin(x) * y).sum().item()
    rhs = (x * op.adjoint(y)).sum().item()
    rel = abs(lhs - rhs) / max(abs(lhs), 1e-12)
    if rel > tol:
        raise AssertionError(f"adjoint mismatch: <Dx,y>={lhs:.6f} <x,D^Ty>={rhs:.6f} rel={rel:.2e}")
    return rel
