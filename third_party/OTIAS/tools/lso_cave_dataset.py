import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .lso_gauss_regen import regen_enabled, regen_from_gt
except ImportError:
    from lso_gauss_regen import regen_enabled, regen_from_gt


class LsoCaveX4Dataset(Dataset):
    """LSO CAVE x4 H5 adapter for OTIAS.

    Returns tensors in OTIAS' original order:
    HR RGB guide, LR HSI, bicubic-up HSI, HR HSI target.
    """

    required_keys = ("RGB", "LRHSI", "HSI_up", "GT")

    def __init__(self, file_path, max_samples=None):
        self.file_path = os.path.abspath(file_path)
        self.max_samples = max_samples
        self._h5 = None

        with h5py.File(self.file_path, "r") as h5:
            missing = [key for key in self.required_keys if key not in h5]
            if missing:
                raise KeyError(f"{self.file_path} missing keys: {missing}")

            self.shapes = {key: tuple(h5[key].shape) for key in self.required_keys}
            n = self.shapes["GT"][0]
            if self.shapes["RGB"][0] != n or self.shapes["LRHSI"][0] != n or self.shapes["HSI_up"][0] != n:
                raise ValueError(f"Key sample counts differ in {self.file_path}: {self.shapes}")

            if self.shapes["GT"][1] != 31 or self.shapes["HSI_up"][1] != 31 or self.shapes["LRHSI"][1] != 31:
                raise ValueError(f"Expected 31-band HSI tensors, got {self.shapes}")
            if self.shapes["RGB"][1] != 3:
                raise ValueError(f"Expected 3-channel RGB guide, got {self.shapes['RGB']}")

            self.length = n if max_samples is None else min(int(max_samples), n)

        # --- LSO gaussian-protocol regen (env LSO_REGENERATE_LRHSI=1) ---
        # x4 stored LRHSI/HSI_up are BICUBIC; regenerate the authoritative LSO
        # gaussian LR (+ bicubic-up) from GT so numbers match the LSO table.
        self._regen = regen_enabled()
        self._lr_g = None
        self._up_g = None
        if self._regen:
            import h5py as _h5
            with _h5.File(self.file_path, "r") as _f:
                gt_all = _f["GT"][: self.length]
                lr_h = _f["LRHSI"].shape[-1]
            sf = int(round(self.shapes["GT"][-1] / lr_h))
            self._lr_g, self._up_g = regen_from_gt(gt_all, sf, tag=os.path.basename(self.file_path))

    def _file(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.file_path, "r")
        return self._h5

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        h5 = self._file()
        rgb = torch.from_numpy(np.asarray(h5["RGB"][index], dtype=np.float32))
        gt = torch.from_numpy(np.asarray(h5["GT"][index], dtype=np.float32))
        if self._regen:
            lrhsi = self._lr_g[index]
            hsi_up = self._up_g[index]
        else:
            lrhsi = torch.from_numpy(np.asarray(h5["LRHSI"][index], dtype=np.float32))
            hsi_up = torch.from_numpy(np.asarray(h5["HSI_up"][index], dtype=np.float32))
        return rgb, lrhsi, hsi_up, gt

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

