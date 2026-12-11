"""Write the x8 benchmark files from the x4 files of the LSO data release.

    python baselines/make_x8.py data

The x8 files hold the same GT and RGB as the x4 ones. Every training script
here rebuilds the low-resolution capture from GT under the composed protocol,
so the stored LRHSI and HSI_up only carry the x8 shape, from which some
loaders read the scale. They are filled with an 8x8 box average of GT and its
bicubic upsampling.
"""

import os
import sys

import h5py
import torch
import torch.nn.functional as F

SPLITS = {
    "cave": ["train_cave(with_up)", "validation_cave(with_up)", "test_cave(with_up)"],
    "Harvard": ["train_harvard(with_up)", "validation_harvard(with_up)", "test_harvardv3(with_up)"],
}


def convert(src, dst, sf=8, chunk=16):
    with h5py.File(src, "r") as f, h5py.File(dst, "w") as g:
        f.copy("GT", g)
        f.copy("RGB", g)
        n, c, h, w = f["GT"].shape
        dt = f["GT"].dtype
        lr = g.create_dataset("LRHSI", (n, c, h // sf, w // sf), dtype=dt)
        up = g.create_dataset("HSI_up", (n, c, h, w), dtype=dt)
        for i in range(0, n, chunk):
            gt = torch.from_numpy(f["GT"][i:i + chunk])
            low = F.avg_pool2d(gt, sf)
            lr[i:i + chunk] = low.numpy()
            up[i:i + chunk] = F.interpolate(low, size=(h, w), mode="bicubic",
                                            align_corners=False).numpy()


def main(root):
    for name, stems in SPLITS.items():
        os.makedirs(os.path.join(root, f"{name}_x8"), exist_ok=True)
        for stem in stems:
            src = os.path.join(root, f"{name}_x4", f"{stem}x4.h5")
            dst = os.path.join(root, f"{name}_x8", f"{stem}x8.h5")
            if os.path.exists(dst):
                print("exists:", dst)
                continue
            convert(src, dst)
            print("wrote:", dst)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
