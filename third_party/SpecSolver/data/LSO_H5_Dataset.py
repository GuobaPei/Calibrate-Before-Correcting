"""
LSO-protocol H5 dataset for SpecSolver competitor training/eval.

CRITICAL: LR-HSI is regenerated on the fly from GT by the *authoritative LSO
gaussian degradation* (NOT the stored bicubic LRHSI in the h5, NOT SpecSolver's
own sigma=2.0/ksize=sf kernel). This makes numbers comparable to the LSO paper
table.

LSO protocol (verbatim from lso/tools/dataset.py):
    sigma  = 0.5 * sf                         # x4 -> 2.0,  x8 -> 4.0
    ksize  = 2 * ceil(3 * sigma) + 1          # x4 -> 13,   x8 -> 25
    psf    = outer(getGaussianKernel(ksize,sigma))
    OTF    = psf2otf(psf, (H, W))             # Pypher
    blur   = ifft2( fft2(GT) * OTF )          # circular conv in freq domain
    LR     = blur[..., 0::sf, 0::sf]          # start=0 stride-sf downsample, take .real

COMPOSITE NON-LINEAR DEGRADATION (paper universality experiment):
    Gated by env LSO_COMPLEX_DEGRAD=1. Replaces the gaussian OTF with a COMPOSED
    complex PSF = anisotropic gaussian(sx=3.0,sy=1.2,theta=30deg) * motion-blur
    (L=7,angle=45deg), 21x21, sum-normalised; then a per-pixel gamma
    lr = lr.clamp_min(1e-6) ** LSO_CX_GAMMA (default 0.6) AFTER decimation.
    Byte-for-byte identical to Efficient-MIF task_datasets/HISR.py:_composed_otf
    so the SpecSolver competitor sees the SAME composite degradation as EMIF's
    lformer/MIMO/FeINFN runs. Default (env unset) behaviour is unchanged gaussian.

Yields (lr_hsi[C,h,w], hr_msi[3,H,W], hr_gt[C,H,W], coord[H,W,2]) so it is a
drop-in for SpecSolver's cave_dataset / harvard_dataset collate
(LR, RGB, HR, COORD). Training does up_LR = interpolate(LR, sf, 'bicubic').

LR is precomputed once at init (matches LSO '[Precompute]' behaviour).
"""
import os
import numpy as np
import torch
import torch.utils.data as tud
import h5py
import cv2

# Use the authoritative LSO Pypher (psf2otf). SpecSolver's bundled data/Pypher.py
# calls np.alltrue which NumPy 2.0 removed; the LSO copy already uses np.all and is
# the exact module the LSO protocol degradation runs through. Import it without
# polluting sys.modules under a name SpecSolver might expect.
import importlib.util as _ilu
_PYPHER_PATH = os.environ["LSO_PYPHER"]
_spec = _ilu.spec_from_file_location("lso_pypher", _PYPHER_PATH)
Pypher = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(Pypher)


def para_setting(kernel_type, ksize, sz, sigma):
    if kernel_type == 'uniform_blur':
        psf = np.ones([ksize, ksize]) / (ksize * ksize)
    elif kernel_type == 'gaussian_blur':
        psf = np.multiply(cv2.getGaussianKernel(ksize, sigma),
                          (cv2.getGaussianKernel(ksize, sigma)).T)
    fft_B = Pypher.psf2otf(psf, sz)
    fft_BT = np.conj(fft_B)
    return fft_B, fft_BT


def _composed_otf(sf, H, W):
    """Composed complex PSF (anisotropic gaussian * motion blur) -> OTF.

    Byte-for-byte port of Efficient-MIF/task_datasets/HISR.py:_composed_otf, which
    itself matches lso/tools/dataset.py. Returns (Bc, 0.0, Kk) so the caller can
    treat it like para_setting's gaussian OTF (sigma reported as 0.0, ksize=Kk).
    """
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
    fft_B = Pypher.psf2otf(psf, [H, W])
    Bc = torch.from_numpy(fft_B.copy()).to(torch.complex64)[None, None, ...]
    print(f"[CX-DEGRAD] composed anisotropic(3.0,1.2,30)*motion(7,45) PSF, sf={sf}", flush=True)
    return Bc, 0.0, Kk


def make_coord(shape, ranges=None, flatten=True):
    """Grid-center coords in [-1, 1]. Identical to SpecSolver utils.make_coord."""
    coord_seqs = []
    for i, n in enumerate(shape):
        if ranges is None:
            v0, v1 = -1, 1
        else:
            v0, v1 = ranges[i]
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing='ij'), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret


def _lso_Hz(gt, factor, Bc):
    """LSO gaussian-blur + stride-sf downsample. gt:(C,H,W) -> (C,h,w).

    Verbatim port of lso/tools/dataset.py:DatasetFromHdf5.H_z
    (start=0 stride downsample, real part).
    """
    z = gt.unsqueeze(0)                                # (1,C,H,W)
    f = torch.fft.fft2(z, dim=(-2, -1))
    Hz = torch.fft.ifft2(f * Bc, dim=(-2, -1))
    x = Hz[:, :, 0::factor, 0::factor].real
    return x.squeeze(0)


class LSO_H5_Dataset(tud.Dataset):
    """LSO-protocol h5 dataset.

    sf=4 or 8. patch_train h5: GT/RGB (N,31,64,64). test h5: GT/RGB (N,31,512/1000,...).
    Same coord/aug as SpecSolver cave/harvard datasets so the model sees identical
    inputs aside from the (now LSO-correct) LR.

    Degradation mode is chosen by env LSO_COMPLEX_DEGRAD:
        unset/0 -> gaussian (sigma=0.5*sf, ksize=2*ceil(3*sigma)+1)
        1       -> composed anisotropic-gaussian * motion-blur PSF + gamma
                   (gamma exponent = env LSO_CX_GAMMA, default 0.6).
    """

    def __init__(self, h5_path, sf, istrain=True, num=None):
        super().__init__()
        self.sf = int(sf)
        self.istrain = istrain
        with h5py.File(h5_path, 'r') as f:
            self.GT = torch.from_numpy(np.array(f['GT'], dtype=np.float32)).float()
            self.RGB = torch.from_numpy(np.array(f['RGB'], dtype=np.float32)).float()
        # GT: (N,C,H,W)
        N, C, H, W = self.GT.shape
        self.N, self.C, self.H, self.W = N, C, H, W

        # ---- degradation OTF: composite (gated) or authoritative LSO gaussian ----
        self.complex_degrad = os.environ.get("LSO_COMPLEX_DEGRAD", "0") == "1"
        self.cx_gamma = float(os.environ.get("LSO_CX_GAMMA", "0.6"))
        if self.complex_degrad:
            Bc, sigma, ksize = _composed_otf(self.sf, H, W)
            print(f"[CX-DEGRAD] {os.path.basename(h5_path)} sf={self.sf} "
                  f"COMPOSITE (gamma={self.cx_gamma}) ksize={ksize} GT={tuple(self.GT.shape)}")
        else:
            sigma = 0.5 * self.sf
            ksize = 2 * int(np.ceil(3 * sigma)) + 1
            fft_B, _ = para_setting('gaussian_blur', ksize, [H, W], sigma)
            Bc = torch.from_numpy(fft_B.copy()).to(torch.complex64)[None, None, ...]
        self.sigma, self.ksize = sigma, ksize

        print(f"[LSO-DEGRAD] {os.path.basename(h5_path)} sf={self.sf} "
              f"sigma={sigma} ksize={ksize} GT={tuple(self.GT.shape)} "
              f"-> precomputing LR ...")
        lr_list = torch.empty((N, C, H // self.sf, W // self.sf), dtype=torch.float32)
        with torch.no_grad():
            for i in range(N):
                lr_list[i] = _lso_Hz(self.GT[i], self.sf, Bc)
                if i % 500 == 0 and i > 0:
                    print(f"[LSO-DEGRAD] {i}/{N}")
            # composite degradation adds a per-pixel gamma AFTER decimation
            # (clamp_min then **gamma), byte-identical to EMIF lso_regenerate_lr_and_up.
            if self.complex_degrad:
                lr_list = lr_list.clamp_min(1e-6).pow(self.cx_gamma)
                print(f"[CX-DEGRAD] applied gamma={self.cx_gamma} "
                      f"LR range[{lr_list.min().item():.4f},{lr_list.max().item():.4f}]")
        self.LRHSI = lr_list
        print(f"[LSO-DEGRAD] done. LR={tuple(self.LRHSI.shape)}")

        # number of samples per epoch (train resamples with aug; test = N)
        if istrain:
            self.num = num if num is not None else N
        else:
            self.num = N

    def __len__(self):
        return self.num

    def __getitem__(self, index):
        if self.istrain:
            idx = np.random.randint(0, self.N)
        else:
            idx = index

        gt = self.GT[idx]      # (C,H,W)
        rgb = self.RGB[idx]    # (3,H,W)
        lr = self.LRHSI[idx]   # (C,h,w)

        if self.istrain:
            # GT/RGB are full 64x64 patches already; apply the same flips/rot as
            # SpecSolver. We re-derive LR after spatial aug to keep LR<->GT aligned.
            k = np.random.randint(0, 4)
            vflip = np.random.randint(0, 2)
            hflip = np.random.randint(0, 2)
            if k or vflip or hflip:
                gt_a = gt
                rgb_a = rgb
                if k:
                    gt_a = torch.rot90(gt_a, k, dims=(-2, -1))
                    rgb_a = torch.rot90(rgb_a, k, dims=(-2, -1))
                if vflip:
                    gt_a = torch.flip(gt_a, dims=(-1,))
                    rgb_a = torch.flip(rgb_a, dims=(-1,))
                if hflip:
                    gt_a = torch.flip(gt_a, dims=(-2,))
                    rgb_a = torch.flip(rgb_a, dims=(-2,))
                gt = gt_a.contiguous()
                rgb = rgb_a.contiguous()
                # LR is a linear (circular-conv + decimation) function of GT; under
                # 90-rot/flip on a square it commutes, so recompute is exact & cheap.
                # Cheaper equivalent: transform the precomputed LR the same way.
                lr_a = self.LRHSI[idx]
                if k:
                    lr_a = torch.rot90(lr_a, k, dims=(-2, -1))
                if vflip:
                    lr_a = torch.flip(lr_a, dims=(-1,))
                if hflip:
                    lr_a = torch.flip(lr_a, dims=(-2,))
                lr = lr_a.contiguous()

        coord = make_coord((gt.shape[-2], gt.shape[-1]), flatten=False)
        return lr, rgb, gt, coord
