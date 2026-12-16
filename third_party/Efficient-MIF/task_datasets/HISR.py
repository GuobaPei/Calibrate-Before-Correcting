import os
import time
from typing import Union
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data
import torchvision.transforms as T
import h5py
import random
from typing import List, Tuple, Optional, Callable

# ---------------------------------------------------------------------------
# LSO-protocol gaussian degradation (regenerate LR-HSI + HSI_up on the fly).
# Mirrors lso/tools/dataset.py:DatasetFromHdf5.H_z and SpecSolver's
# data/LSO_H5_Dataset.py. Gated by env LSO_REGENERATE_LRHSI=1 so default
# (bicubic-stored h5) behaviour is unchanged unless the LSO protocol is asked for.
#   sigma = 0.5 * sf,  ksize = 2*ceil(3*sigma)+1,  circular-conv blur, stride-sf decimate.
# Uses the authoritative LSO Pypher.psf2otf (NumPy-2.0 safe) loaded by path.
# ---------------------------------------------------------------------------
import importlib.util as _ilu
_PYPHER_PATH = os.environ.get("LSO_PYPHER", "")
try:
    _spec = _ilu.spec_from_file_location("lso_pypher_emif", _PYPHER_PATH)
    _LSO_PYPHER = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_LSO_PYPHER)
except Exception as _e:  # pragma: no cover
    _LSO_PYPHER = None
    print(f"[LSO-DEGRAD] WARNING: could not load LSO Pypher from {_PYPHER_PATH}: {_e}")


def _lso_gaussian_otf(sf, H, W):
    import cv2
    sigma = 0.5 * float(sf)
    ksize = 2 * int(np.ceil(3 * sigma)) + 1
    psf = np.multiply(cv2.getGaussianKernel(ksize, sigma),
                      (cv2.getGaussianKernel(ksize, sigma)).T)
    fft_B = _LSO_PYPHER.psf2otf(psf, [H, W])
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
    fft_B = _LSO_PYPHER.psf2otf(psf, [H, W])
    Bc = torch.from_numpy(fft_B.copy()).to(torch.complex64)[None, None, ...]
    print(f"[CX-DEGRAD] composed anisotropic(3.0,1.2,30)*motion(7,45) PSF, sf={sf}", flush=True)
    return Bc, 0.0, Kk


def _lso_Hz(gt_chw, sf, Bc):
    """gt:(C,H,W) -> gaussian-blur + stride-sf downsample -> (C,h,w) real."""
    z = gt_chw.unsqueeze(0)
    f = torch.fft.fft2(z, dim=(-2, -1))
    Hz = torch.fft.ifft2(f * Bc, dim=(-2, -1))
    x = Hz[:, :, 0::sf, 0::sf].real
    return x.squeeze(0)


def lso_regenerate_lr_and_up(gt, sf):
    """gt:(N,C,H,W) float -> (LRHSI (N,C,H/sf,W/sf), HSI_up (N,C,H,W)) under LSO gaussian protocol.
    HSI_up = bicubic upsample of the gaussian LR back to (H,W) — same as eval_lso / DatasetFromHdf5."""
    if _LSO_PYPHER is None:
        raise RuntimeError("LSO Pypher unavailable; cannot regenerate gaussian LR.")
    N, C, H, W = gt.shape
    if os.environ.get("LSO_COMPLEX_DEGRAD", "0") == "1":
        Bc, sigma, ksize = _composed_otf(sf, H, W)
    else:
        Bc, sigma, ksize = _lso_gaussian_otf(sf, H, W)
    print(f"[LSO-DEGRAD] regenerate LR+HSI_up: GT={tuple(gt.shape)} sf={sf} sigma={sigma} ksize={ksize} ...",
          flush=True)
    lr = torch.empty((N, C, H // sf, W // sf), dtype=torch.float32)
    with torch.no_grad():
        for i in range(N):
            lr[i] = _lso_Hz(gt[i], sf, Bc)
            if i % 500 == 0 and i > 0:
                print(f"[LSO-DEGRAD] {i}/{N}", flush=True)
        if os.environ.get("LSO_COMPLEX_DEGRAD", "0") == "1":
            lr = lr.clamp_min(1e-6).pow(float(os.environ.get("LSO_CX_GAMMA", "0.6")))
        up = F.interpolate(lr, size=(H, W), mode="bicubic", align_corners=False)
    print(f"[LSO-DEGRAD] done. LR={tuple(lr.shape)} HSI_up={tuple(up.shape)}", flush=True)
    return lr, up


def default_dataset_fn(*x):
    return x[0]


class HISRDatasets(data.Dataset):
    # FIXME: when use this Dataset, you should set num_works to 0 or it will raise unpickable error
    def __init__(
        self,
        file: Union[h5py.File, str, dict],
        aug_prob=0.0,
        rgb_to_bgr=False,
        full_res=False,
        *,
        dataset_fn=None
    ):
        super(HISRDatasets, self).__init__()
        # warning: you should not save file (h5py.File) in this class,
        # or it will raise CAN NOT BE PICKLED error in multiprocessing
        # FIXME: should pass @path rather than @file which is h5py.File object to avoid can not be pickled error
        if isinstance(file, (str, h5py.File)):
            if isinstance(file, str):
                file = h5py.File(file)
            print(
                "warning: when @file is a h5py.File object, it can not be pickled.",
                "try to set DataLoader number_worker to 0",
            )
            
        # checking dataset_fn type
        if dataset_fn is not None:
            if isinstance(dataset_fn, (list, tuple)):
                def _apply_fn(tensor):
                    for fn in dataset_fn:
                        tensor = fn(tensor)
                    return tensor
                self.dataset_fn = _apply_fn 
            elif isinstance(dataset_fn, Callable):
                self.dataset_fn = dataset_fn
            else: raise TypeError("dataset_fn should be a list of callable or a callable object")
        else:
            self.dataset_fn = default_dataset_fn
        
        self.full_res = full_res
        data_s= self._split_parts(
            file, rgb_to_bgr=rgb_to_bgr, full=full_res
        )
        
        if len(data_s) == 4:
            self.gt, self.lr_hsi, self.rgb, self.hsi_up = data_s

        else:
            self.lr_hsi, self.rgb, self.hsi_up = data_s           
        
        self.size = self.rgb.shape[-2:]
        print("dataset shape:")

        # print dataset info
        if not full_res:
            print("{:^20}{:^20}{:^20}{:^20}".format("lr_hsi", "hsi_up", "rgb", "gt"))
            print(
                "{:^20}{:^20}{:^20}{:^20}".format(
                    str(tuple(self.lr_hsi.shape)),
                    str(tuple(self.hsi_up.shape)),
                    str(tuple(self.rgb.shape)),
                    str(tuple(self.gt.shape)),
                )
            )
            
        else:
            print("{:^20}{:^20}{:^20}".format("lr_hsi", "hsi_up", "rgb"))
            print(
                "{:^20}{:^20}{:^20}".format(
                    str(tuple(self.lr_hsi.shape)),
                    str(tuple(self.hsi_up.shape)),
                    str(tuple(self.rgb.shape)),
                )
            )
            
        # geometrical transformation
        self.aug_prob = aug_prob
        self.geo_trans = (
            T.Compose(
                [
                    # T.RandomHorizontalFlip(p=self.aug_prob),
                    # T.RandomVerticalFlip(p=self.aug_prob),
                    T.RandomApply(
                        [
                            T.RandomErasing(
                                p=self.aug_prob, scale=(0.02, 0.15), ratio=(0.2, 1.0)
                            ),
                            T.RandomAffine(
                                degrees=(0, 70),
                                translate=(0.1, 0.2),
                                scale=(0.95, 1.2),
                                interpolation=T.InterpolationMode.BILINEAR,
                            ),
                        ],
                        p=self.aug_prob,
                    ),
                    # T.RandomAutocontrast(p=self.aug_prob),
                    # T.RandomAdjustSharpness(sharpness_factor=2, p=self.aug_prob)
                    # T.RandomErasing(p=self.aug_prob)
                ]
            )
            if aug_prob != 0.0
            else lambda *x: x
        )

    def _split_parts(self, file, load_all=True, rgb_to_bgr=False, keys=None, full=False):
        # has already been normalized
        
        
        # warning: key RGB is HRMSI when the dataset is GF5-GF1
        if not full:
            keys = ['GT', 'LRHSI', 'RGB', 'HSI_up']
        else:
            keys = ['LRHSI', 'RGB', 'HSI_up']
        
        if load_all:
            # load all data in memory
            data = []
            for k in keys:
                data.append(
                    self.dataset_fn(torch.tensor(file[k][:], dtype=torch.float32)),
                )
            # ---- LSO gaussian protocol: regenerate LR + HSI_up from GT on the fly ----
            # (default off; set env LSO_REGENERATE_LRHSI=1 to make emif numbers comparable
            #  to the LSO paper table — overrides the stored bicubic LRHSI/HSI_up.)
            if (not full) and os.environ.get("LSO_REGENERATE_LRHSI", "0") == "1":
                gt = data[0]
                lr_stored = data[1]
                sf = int(round(gt.shape[-1] / lr_stored.shape[-1]))
                print(f"[LSO-DEGRAD] LSO_REGENERATE_LRHSI=1 -> overriding stored LRHSI/HSI_up "
                      f"(inferred sf={sf} from GT {tuple(gt.shape)} / LRHSI {tuple(lr_stored.shape)})",
                      flush=True)
                lr_new, up_new = lso_regenerate_lr_and_up(gt, sf)
                data[1] = lr_new   # LRHSI
                data[3] = up_new   # HSI_up
            elif full and os.environ.get("LSO_REGENERATE_LRHSI", "0") == "1":
                print("[LSO-DEGRAD] WARNING: full_res mode has no GT; cannot regenerate gaussian LR. "
                      "Using stored LRHSI/HSI_up.", flush=True)
            if rgb_to_bgr:
                print("warning: rgb to bgr, for testing generalization only.")
                # rgb -> bgr
                if not full:
                    data[2] = data[2][:, [-1, 1, 0]]
                else:
                    data[1] = data[1][:, [-1, 1, 0]]
            return data
        else:
            # warning: it will ignore @normalize
            # warning: "GT" can not be access in FULL mode
            return (
                file.get("GT"),
                file.get("LRHSI"),
                file.get("RGB"),
                file.get("HSI_up"),
            )

    def aug_trans(self, *data):
        data_list = []
        seed = torch.random.seed()
        for d in data:
            torch.manual_seed(seed)
            random.seed(seed)
            d = self.geo_trans(d)
            data_list.append(d)
        return tuple(data_list)

    def __getitem__(self, index):
        # gt: [31, 64, 64]
        # lr_hsi: [31, 16, 16]
        # rbg: [3, 64, 64]
        # hsi_up: [31, 64, 64]

        # harvard [rgb]
        # cave [bgr]
        if not self.full_res:
            tuple_data = (
                self.rgb[index],
                self.lr_hsi[index],
                self.hsi_up[index],
                self.gt[index],
            )
        else:
            tuple_data = (
                self.rgb[index],
                self.lr_hsi[index],
                self.hsi_up[index],
            )
        if self.aug_prob != 0.0:
            return self.aug_trans(*tuple_data)
        else:
            return tuple_data

    def __len__(self):
        return len(self.rgb)
