"""
H5 dataset adapter for S3O on our CAVE / Harvard fusion data.

Reads the (with_up) HDF5 files used by the LSO baseline:
    GT      : (N, 31,  H,   W)   ground-truth HR-HSI
    HSI_up  : (N, 31,  H,   W)   LR-HSI bicubically upsampled to HR grid
    RGB     : (N,  3,  H,   W)   HR-MSI (3-channel)
    LRHSI   : (N, 31, H/sf, W/sf) low-res HSI

Layout is already PyTorch (N, C, H, W) and float64 in [0, ~1]; we cast to
float32. The S3O models take (coord, up_LR, RGB) and return out + up_LR, so we
hand the model an upsampled LR-HSI as `up_LR`.

Returns per item: (up_LR, RGB, GT)  -- all (C, H, W) float32.

=== LSO GAUSSIAN PROTOCOL (read me) ===
The stored HSI_up / LRHSI are GAUSSIAN-correct for x8 (cave_x8, Harvard_x8 —
verified L1(stored_LRHSI, LSO H_z) == 0) but BICUBIC for x4 (cave_x4,
Harvard_x4 — stored differs from gaussian by ~4 dB on the model input). Using
the stored bicubic guidance for x4 produces numbers that are NOT comparable to
the LSO paper table (the documented session-killing protocol bug).

Therefore: set env  S3O_REGEN_GAUSS_SF=<sf>  (4 for cave_x4 / Harvard_x4) to
make this loader IGNORE the stored HSI_up and instead regenerate the authoritative
LSO gaussian LR from GT on the fly, then bicubic-upsample it to the HR grid:
    sigma = 0.5 * sf ; ksize = 2*ceil(3*sigma)+1
    psf   = outer(getGaussianKernel(ksize, sigma))      (cv2)
    OTF   = psf2otf(psf, (H, W))                         (LSO Pypher)
    LR    = ifft2( fft2(GT) * OTF ).real[..., 0::sf, 0::sf]   (stride-sf decimate)
    up_LR = bicubic_upsample(LR, (H, W))
This is a verbatim port of lso/tools/dataset.py:DatasetFromHdf5.H_z and is
byte-identical to competitors/SpecSolver/data/LSO_H5_Dataset.py. When the env is
UNSET (x8), the stored (already-gaussian) HSI_up is used directly — x8 behaviour
is unchanged.

=== COMPLEX (COMPOSED) DEGRADATION (read me) ===
For the "composed non-linear degradation" universality experiment (matching
Efficient-MIF/task_datasets/HISR.py:_composed_otf), set, in addition to
S3O_REGEN_GAUSS_SF=<sf>:
    LSO_COMPLEX_DEGRAD=1            -> replace the gaussian OTF with a composed
                                      complex PSF: anisotropic gaussian
                                      (sigma_x=3.0, sigma_y=1.2, theta=30deg)
                                      convolved with motion blur (L=7, angle=45deg),
                                      21x21, sum-normalised.
    LSO_CX_GAMMA=0.6 (default)      -> after stride-sf decimation, apply a
                                      non-linear response  lr = lr.clamp_min(1e-6)**gamma.
The LR is then bicubic-upsampled to (H, W) exactly as in the gaussian path. The
PSF / gamma constants here are a verbatim byte-for-byte port of EMIF's
_composed_otf so the degradation seen by S3O is identical to the one seen by
the lformer/MIMO/FeINFN backbones already trained under this protocol.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data
import h5py


def _load_lso_pypher():
    """Load the authoritative LSO psf2otf (the exact module the LSO protocol uses)."""
    import importlib.util as _ilu
    _PYPHER_PATH = os.environ["LSO_PYPHER"]
    _spec = _ilu.spec_from_file_location("lso_pypher_s3o", _PYPHER_PATH)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod


def _gaussian_otf(H, W, sf):
    """Authoritative LSO gaussian OTF as a complex64 tensor (1,1,H,W)."""
    import cv2
    Pypher = _load_lso_pypher()
    sigma = 0.5 * sf
    ksize = 2 * int(np.ceil(3 * sigma)) + 1
    psf = np.multiply(cv2.getGaussianKernel(ksize, sigma),
                      (cv2.getGaussianKernel(ksize, sigma)).T)
    fft_B = Pypher.psf2otf(psf, [H, W])
    Bc = torch.from_numpy(fft_B.copy()).to(torch.complex64)[None, None, ...]
    return Bc, sigma, ksize


def _composed_otf(H, W, sf):
    """Composed complex PSF (anisotropic gaussian * motion blur) -> OTF.

    Byte-for-byte port of Efficient-MIF/task_datasets/HISR.py:_composed_otf so the
    composed degradation is identical to the one the EMIF backbones train under.
    """
    import math as _m
    from scipy.signal import convolve2d as _cv
    Pypher = _load_lso_pypher()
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
    fft_B = Pypher.psf2otf(psf, [H, W])
    Bc = torch.from_numpy(fft_B.copy()).to(torch.complex64)[None, None, ...]
    print(f"[CX-DEGRAD] composed anisotropic(3.0,1.2,30)*motion(7,45) PSF, sf={sf}", flush=True)
    return Bc, 0.0, Kk


def _lso_Hz(gt, sf, Bc):
    """LSO gaussian-blur + stride-sf downsample. gt:(C,H,W) -> (C,h,w).

    Verbatim port of lso/tools/dataset.py:DatasetFromHdf5.H_z
    (start=0 stride downsample, real part).
    """
    z = gt.unsqueeze(0).to(torch.float32)              # (1,C,H,W)
    f = torch.fft.fft2(z, dim=(-2, -1))
    Hz = torch.fft.ifft2(f * Bc, dim=(-2, -1))
    x = Hz[:, :, 0::sf, 0::sf].real
    return x.squeeze(0)


class CaveH5Dataset(data.Dataset):
    def __init__(self, file_path, in_memory=True):
        super().__init__()
        self.file_path = file_path
        # x4 (cave_x4 / Harvard_x4): stored HSI_up is BICUBIC -> regenerate gaussian.
        # x8: env unset -> use stored (already-gaussian) HSI_up.
        regen_sf = os.environ.get("S3O_REGEN_GAUSS_SF", "").strip()
        self.regen_sf = int(regen_sf) if regen_sf else None
        # Composed (complex) degradation gate -- matches EMIF _composed_otf.
        self.complex_degrad = os.environ.get("LSO_COMPLEX_DEGRAD", "0") == "1"
        self.cx_gamma = float(os.environ.get("LSO_CX_GAMMA", "0.6"))

        with h5py.File(file_path, 'r') as f:
            keys = set(f.keys())
            need = ('GT', 'RGB') if self.regen_sf else ('GT', 'HSI_up', 'RGB')
            for req in need:
                if req not in keys:
                    raise KeyError(f"{file_path}: missing key '{req}'. Have {sorted(keys)}")
            self.GT = torch.from_numpy(np.asarray(f['GT'], dtype=np.float32))
            self.RGB = torch.from_numpy(np.asarray(f['RGB'], dtype=np.float32))
            if self.regen_sf is None:
                self.up = torch.from_numpy(np.asarray(f['HSI_up'], dtype=np.float32))

        N, C, H, W = self.GT.shape
        if self.regen_sf is not None:
            sf = self.regen_sf
            if self.complex_degrad:
                Bc, sigma, ksize = _composed_otf(H, W, sf)
            else:
                Bc, sigma, ksize = _gaussian_otf(H, W, sf)
            print(f"[S3O-GAUSS] {os.path.basename(file_path)} REGENERATING "
                  f"{'COMPOSED' if self.complex_degrad else 'gaussian'} LR "
                  f"sf={sf} sigma={sigma} ksize={ksize} "
                  f"{('gamma=' + str(self.cx_gamma) + ' ') if self.complex_degrad else ''}"
                  f"GT={tuple(self.GT.shape)} (ignoring stored HSI_up) ...", flush=True)
            up = torch.empty((N, C, H, W), dtype=torch.float32)
            with torch.no_grad():
                for i in range(N):
                    lr = _lso_Hz(self.GT[i], sf, Bc)                 # (C,h,w)
                    if self.complex_degrad:
                        lr = lr.clamp_min(1e-6).pow(self.cx_gamma)   # non-linear response
                    up[i] = F.interpolate(lr.unsqueeze(0), size=(H, W),
                                          mode='bicubic', align_corners=False).squeeze(0)
                    if i % 500 == 0 and i > 0:
                        print(f"[S3O-GAUSS] {i}/{N}", flush=True)
            self.up = up
            print(f"[S3O-GAUSS] done. up_LR={tuple(self.up.shape)}", flush=True)

        assert self.GT.shape[0] == self.up.shape[0] == self.RGB.shape[0], \
            f"N mismatch: GT{tuple(self.GT.shape)} up{tuple(self.up.shape)} RGB{tuple(self.RGB.shape)}"
        self.N = self.GT.shape[0]

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        return self.up[idx], self.RGB[idx], self.GT[idx]
