import torch.utils.data as data
import torch
import h5py
import numpy as np
import os

try:
    from lso_gauss_regen import regen_enabled, regen_from_gt
except ImportError:
    from .lso_gauss_regen import regen_enabled, regen_from_gt


class DatasetFromHdf5(data.Dataset):
    def __init__(self, file_path):
        super(DatasetFromHdf5, self).__init__()
        dataset = h5py.File(file_path, "r")

        self.GT = dataset.get("GT")
        # KNLNet feeds the bicubic-UPSAMPLED HSI ("HSI_up") as its LR input.
        self.LRHSI = dataset.get("HSI_up")
        self.RGB = dataset.get("RGB")

        # --- LSO gaussian-protocol regen (env LSO_REGENERATE_LRHSI=1) ---
        # x4 stored HSI_up is BICUBIC; regenerate the authoritative LSO gaussian
        # LR (+ bicubic-up) from GT so numbers match the LSO paper table. x8
        # stored HSI_up is already gaussian -> leave env unset there.
        self._regen = regen_enabled()
        self._up_g = None
        if self._regen:
            gt_all = np.asarray(self.GT, dtype=np.float32)
            raw_lr_h = dataset["LRHSI"].shape[-1]
            sf = int(round(gt_all.shape[-1] / raw_lr_h))
            _lr_g, self._up_g = regen_from_gt(gt_all, sf, tag=os.path.basename(file_path))
            self._gt_mem = torch.from_numpy(gt_all).float()
            self._rgb_mem = torch.from_numpy(np.asarray(self.RGB, dtype=np.float32)).float()

    def __getitem__(self, index):
        if self._regen:
            return self._gt_mem[index], self._up_g[index], self._rgb_mem[index]
        return torch.from_numpy(self.GT[index, :, :, :]).float(), \
               torch.from_numpy(self.LRHSI[index, :, :, :]).float(), \
               torch.from_numpy(self.RGB[index, :, :, :]).float()

    def __len__(self):
        return self.GT.shape[0]
