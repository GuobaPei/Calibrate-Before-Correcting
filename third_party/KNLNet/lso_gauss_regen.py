"""LSO gaussian LR regeneration shim (env-gated by LSO_REGENERATE_LRHSI=1).

Drop-in helper so OTIAS / KNLNet can train on the *authoritative LSO gaussian*
LR (sigma=0.5*sf, ksize=2*ceil(3*sigma)+1, circular-conv OTF, stride-sf decimate)
instead of the stored bicubic LRHSI in the (with_up) h5 -- making numbers
comparable to the LSO paper table. Byte-identical degradation to
SpecSolver/data/LSO_H5_Dataset.py and lso/tools/dataset.py:H_z.

x8 stored h5 LR is already gaussian, so this is only needed for x4. Gate it on
the env LSO_REGENERATE_LRHSI=1 so the published x8 path stays untouched when off.

COMPOSED NON-LINEAR DEGRADATION (env LSO_COMPLEX_DEGRAD=1, LSO_CX_GAMMA=0.6):
when on, the gaussian OTF is replaced by a composed anisotropic-gaussian*motion
PSF (byte-identical to Efficient-MIF/task_datasets/HISR.py:_composed_otf) and a
monotone gamma `lr = lr.clamp_min(1e-6)**gamma` is applied to the (small) LR
BEFORE the bicubic upsample -- matching the EMIF composed-degradation pipeline.
"""
import os
import math
import numpy as np
import torch
import cv2
import importlib.util as _ilu
from scipy.signal import convolve2d as _cv

_PYPHER_PATH = os.environ["LSO_PYPHER"]
_spec = _ilu.spec_from_file_location("lso_pypher", _PYPHER_PATH)
_Pypher = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_Pypher)


def regen_enabled():
    return os.environ.get("LSO_REGENERATE_LRHSI", "0") == "1"


def _otf(sf, H, W):
    sigma = 0.5 * float(sf)
    ksize = 2 * int(np.ceil(3 * sigma)) + 1
    psf = np.multiply(cv2.getGaussianKernel(ksize, sigma),
                      (cv2.getGaussianKernel(ksize, sigma)).T)
    fft_B = _Pypher.psf2otf(psf, [H, W])
    Bc = torch.from_numpy(fft_B.copy()).to(torch.complex64)[None, None, ...]
    return Bc, sigma, ksize


def _composed_otf(sf, H, W):
    """Composed complex PSF (anisotropic gaussian * motion blur) -> OTF, matches lso/tools/dataset.py."""
    import math as _m
    from scipy.signal import convolve2d as _cv
    Kk = 21; cen = Kk // 2
    ax = np.arange(Kk) - cen; xx, yy = np.meshgrid(ax, ax)
    sx, sy, th = 3.0, 1.2, _m.radians(30); c, sgn = _m.cos(th), _m.sin(th)
    xr = c * xx + sgn * yy; yr = -sgn * xx + c * yy
    ag = np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)); ag = ag / ag.sum()
    mo = np.zeros((Kk, Kk)); L = 7; cm, sm = _m.cos(_m.radians(45)), _m.sin(_m.radians(45))
    for t in np.linspace(-(L - 1) / 2, (L - 1) / 2, L * 4):
        xi = int(round(cen + t * cm)); yi = int(round(cen + t * sm))
        if 0 <= xi < Kk and 0 <= yi < Kk: mo[yi, xi] += 1.0
    mo = mo / mo.sum(); psf = _cv(ag, mo, mode="same"); psf = psf / psf.sum()
    fft_B = _Pypher.psf2otf(psf, [H, W])
    Bc = torch.from_numpy(fft_B.copy()).to(torch.complex64)[None, None, ...]
    print(f"[CX-DEGRAD] composed anisotropic(3.0,1.2,30)*motion(7,45) PSF, sf={sf}", flush=True)
    return Bc, 0.0, Kk


def _Hz(gt, sf, Bc):
    """gt:(C,H,W) -> gaussian LR (C,H/sf,W/sf). Verbatim LSO H_z."""
    z = gt.unsqueeze(0)
    f = torch.fft.fft2(z, dim=(-2, -1))
    Hz = torch.fft.ifft2(f * Bc, dim=(-2, -1))
    x = Hz[:, :, 0::sf, 0::sf].real
    return x.squeeze(0)


def regen_lr_and_up(gt_np, tag=""):
    """gt_np: (N,C,H,W) float32 numpy/array. sf inferred so LR is (N,C,H/sf,W/sf).

    Returns (lr (N,C,h,w), up (N,C,H,W)) as float32 torch tensors.
    `up` = bicubic upsample of the gaussian LR back to (H,W) -- the model's
    "HSI_up" input. sf is taken as the integer making H/sf an integer and
    matching the known x4 stored LR (H/4); we pass it explicitly via caller.
    """
    raise NotImplementedError  # callers use regen_from_gt with explicit sf


def regen_from_gt(GT, sf, tag=""):
    """GT: torch.FloatTensor (N,C,H,W). Returns (lr (N,C,h,w), up (N,C,H,W)).

    LSO_COMPLEX_DEGRAD=1 -> composed anisotropic-gaussian*motion PSF + gamma
    (LSO_CX_GAMMA, default 0.6) applied to LR before the bicubic upsample,
    matching Efficient-MIF/task_datasets/HISR.py.
    """
    if not torch.is_tensor(GT):
        GT = torch.from_numpy(np.asarray(GT, dtype=np.float32)).float()
    GT = GT.float()
    N, C, H, W = GT.shape
    _cx = os.environ.get("LSO_COMPLEX_DEGRAD", "0") == "1"
    if _cx:
        Bc, sigma, ksize = _composed_otf(sf, H, W)
        _gamma = float(os.environ.get("LSO_CX_GAMMA", "0.6"))
    else:
        Bc, sigma, ksize = _otf(sf, H, W)
        _gamma = None
    print(f"[LSO-DEGRAD] {tag} LSO_REGENERATE_LRHSI=1 LSO_COMPLEX_DEGRAD={int(_cx)} "
          f"sf={sf} sigma={sigma} ksize={ksize} gamma={_gamma} GT={tuple(GT.shape)} "
          f"-> regenerating LR + bicubic-up ...",
          flush=True)
    lr = torch.empty((N, C, H // sf, W // sf), dtype=torch.float32)
    with torch.no_grad():
        for i in range(N):
            lr[i] = _Hz(GT[i], sf, Bc)
            if i % 500 == 0 and i > 0:
                print(f"[LSO-DEGRAD] {tag} {i}/{N}", flush=True)
        # composed-degradation gamma on the (small) LR BEFORE bicubic-up (EMIF parity)
        if _cx:
            lr = lr.clamp_min(1e-6).pow(_gamma)
        up = torch.nn.functional.interpolate(
            lr, size=(H, W), mode='bicubic', align_corners=False)
    print(f"[LSO-DEGRAD] {tag} done. LR={tuple(lr.shape)} UP={tuple(up.shape)}", flush=True)
    return lr, up
