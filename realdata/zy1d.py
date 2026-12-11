#!/usr/bin/env python3
"""ZY1-02D real-data experiment: the Wald-protocol repair ladder (paper Sec. 5 and its
supplementary table) and the band figures of the supplement.

    python realdata/zy1d.py --data DIR --out runs/zy1d \
        --ours weights/gaussian_edsr_adapter_cave_x4.pth \
        --lso  LSO/checkpoints/cave/lso_x4_cave_x4_202601210644/model_best.pth.tar

DIR holds hs_last.npy and ms_last.npy of the ZY1-02D pair; realdata/README.md says where
to get them and both checkpoints. Both backbones were trained at x4 on simulated CAVE data
and run here unchanged at x3.

Wald test: the 30 m HSI crop is the reference. A declared Gaussian blur (sigma 1.5) and
stride 3 degrade it to the LR-HSI and the 10 m MSI to 30 m. Each backbone's output is then
corrected by MCC through that operator, after two fits that use only the LR-HSI: the
sampling phase (integer shift with the lowest LR error) and a per-band gain and offset.
The reference enters only the final metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import sys
import types
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

TOP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOP / "lso"), str(TOP)]
os.environ.update({"USE_SFT": "0", "UNET_LAYERS_AS_TTT": "0", "BACKBONE": "edsr", "SKIP_PROC1": "0",
                   "SKIP_PROC2": "0", "SKIP_PROC3": "0", "USE_CA": "0", "OBS_SIGMA": "0", "OBS_DOWN": "gauss"})
from scripts.lso_utils import CAVE_CONFIG, apply_dataset_config, build_lso_model, fill_lso_defaults  # noqa: E402
from baselines.adapters import entry  # noqa: E402

SF = 3
# 180x180 HSI window at column 1260 (first 31 bands); the matching 540x540 MSI window, bands 3, 2, 1.
HSI_ROWS, HSI_COLS, MSI_BANDS = slice(0, 180), slice(1260, 1440), [2, 1, 0]
MSI_ROWS, MSI_COLS = slice(0, 540), slice(3780, 4320)
# SHA-256 of the prepared arrays' bytes in the paper's run.
PAPER_INPUTS = {"lr": "801d1cbaa395b7c290cd0813ed826e2d41d104a918d2f56b26e50ad98ac12d5d",
                "msi": "a8d9df6ff2523b6d13b4d204c97c629bf09a13dcd4406f66ddae2dbda6d00845"}
SIGMA, ALPHA, STEPS, PHASE_RADIUS = 1.5, 2.0, 320, 3


def normalize_cube(array):
    array = array.astype(np.float32)
    p99 = float(np.percentile(array, 99.0))
    return np.clip(array / max(p99, 1e-6), 0.0, 1.0)


def prepare(data):
    hsi = np.load(data / "hs_last.npy", mmap_mode="r")
    msi = np.load(data / "ms_last.npy", mmap_mode="r")
    lr = normalize_cube(np.asarray(hsi[list(range(31)), HSI_ROWS, HSI_COLS]))
    hr = normalize_cube(np.asarray(msi[MSI_BANDS, MSI_ROWS, MSI_COLS]))
    for name, a in (("lr", lr), ("msi", hr)):
        same = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() == PAPER_INPUTS[name]
        print(f"{name} {a.shape}: {'same crop as the paper' if same else 'DIFFERS from the paper crop'}")
    return lr, hr


def load_backbone(path, device):
    """An LSO release checkpoint (it carries its config), or a released file of this
    repository (its config is in baselines/weights.json)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "config" in ck:
        cfg, lso = ck["config"], True
        state = {}
        for k, v in (ck.get("model_state_dict") or ck["state_dict"]).items():
            k = k.replace("_orig_mod.", "")
            state[k[len("model."):] if k.startswith("model.") else k] = v
    else:
        e = entry(str(path))
        cfg, lso, state = e["meta"]["config"], e["family"] == "lso", ck
    os.environ["PROC_AS_TTT"] = "0" if lso else "1"
    opt = types.SimpleNamespace(**cfg)
    opt.dataset = getattr(opt, "dataset", None) or "cave_x4"
    opt = fill_lso_defaults(apply_dataset_config(opt, CAVE_CONFIG))
    opt.sf = SF
    model = build_lso_model(opt, device)
    info = model.load_state_dict(state, strict=False)
    # Checkpoints older than the learnable residual_gamma keep its initial value.
    missing = [k for k in info.missing_keys if k != "residual_gamma"]
    if missing or info.unexpected_keys:
        raise RuntimeError(f"{path}: missing={missing} unexpected={info.unexpected_keys}")
    return model.eval()


def psf2otf(psf, shape):
    padded = np.zeros(shape, dtype=np.float32)
    padded[: psf.shape[0], : psf.shape[1]] = psf.astype(np.float32)
    for axis, size in enumerate(psf.shape):
        padded = np.roll(padded, -int(size / 2), axis=axis)
    return np.fft.fft2(padded)


class GaussianOperator:
    """Blur by a sigma Gaussian (circular, via FFT), then keep every sf-th pixel."""

    def __init__(self, sigma, sf, shape, device):
        self.sf, self.shape = int(sf), tuple(shape)
        one = cv2.getGaussianKernel(2 * int(math.ceil(3 * sigma)) + 1, sigma)
        otf = psf2otf(np.multiply(one, one.T), self.shape)
        self.otf = torch.from_numpy(otf.copy()).to(device=device, dtype=torch.complex64)[None, None]

    def down(self, x):
        blurred = torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * self.otf, dim=(-2, -1)).real
        return blurred[:, :, :: self.sf, :: self.sf]

    def adjoint(self, residual):
        expanded = torch.zeros(*residual.shape[:2], *self.shape, device=residual.device, dtype=residual.dtype)
        expanded[:, :, :: self.sf, :: self.sf] = residual
        return torch.fft.ifft2(torch.fft.fft2(expanded, dim=(-2, -1)) * self.otf, dim=(-2, -1)).real


def mcc(initial, lr_hsi, op):
    estimate = initial.clone()
    for _ in range(STEPS):
        estimate = (estimate + ALPHA * op.adjoint(lr_hsi[None] - op.down(estimate[None]))[0]).clamp(0.0, 1.0)
    return estimate


def metrics(estimate, target, lr_hsi, op):
    error = estimate - target
    mse_band = error.square().mean((-2, -1)).clamp_min(1e-12)
    dot = (estimate * target).sum(0)
    denom = estimate.square().sum(0).sqrt() * target.square().sum(0).sqrt()
    cosine = (dot / denom.clamp_min(1e-12)).clamp(-1.0, 1.0)
    mean_band = target.mean((-2, -1)).clamp_min(1e-6)
    return {
        "MPSNR": float((10.0 * torch.log10(1.0 / mse_band)).mean()),
        "SAM": float(torch.rad2deg(torch.acos(cosine[denom > 1e-8])).mean()),
        "ERGAS": float((100.0 / SF) * torch.sqrt((mse_band / mean_band.square()).mean())),
        "lr_mae": float((op.down(estimate[None])[0] - lr_hsi).abs().mean()),
    }


def fit_band_affine(estimate, lr_hsi, op):
    """Per-band gain and offset that best map D(estimate) onto the LR-HSI (fixed bounds)."""
    p = op.down(estimate[None])[0].flatten(1)
    t = lr_hsi.flatten(1)
    pm, tm = p.mean(1, keepdim=True), t.mean(1, keepdim=True)
    gain = ((p - pm) * (t - tm)).mean(1) / (p - pm).square().mean(1).clamp_min(1e-8)
    bias = tm[:, 0] - gain * pm[:, 0]
    gain, bias = gain.clamp(0.5, 2.0), bias.clamp(-0.25, 0.25)
    return (gain[:, None, None] * estimate + bias[:, None, None]).clamp(0, 1)


def select_integer_phase(estimate, lr_hsi, op):
    """The integer shift (up to PHASE_RADIUS pixels) whose projection best matches the LR-HSI."""
    best = None
    for dy in range(-PHASE_RADIUS, PHASE_RADIUS + 1):
        for dx in range(-PHASE_RADIUS, PHASE_RADIUS + 1):
            shifted = torch.roll(estimate, shifts=(dy, dx), dims=(-2, -1))
            loss = float((op.down(shifted[None])[0] - lr_hsi).square().mean())
            if best is None or (loss, dy, dx) < best[:3]:
                best = (loss, dy, dx, shifted)
    return best[3]


@torch.no_grad()
def wald(lr, msi, models, device):
    target = torch.from_numpy(lr).to(device)
    hsi_op = GaussianOperator(SIGMA, SF, target.shape[-2:], device)
    msi_op = GaussianOperator(SIGMA, SF, msi.shape[-2:], device)
    lr_hsi = hsi_op.down(target[None])[0]
    hr_msi = msi_op.down(torch.from_numpy(msi).to(device)[None])[0]
    cubes = {}
    for name, model in models.items():
        cubes[name, "Open"] = model(hr_msi[None], lr_hsi[None], adapter_chunk_pixels=65536)[0].clamp(0, 1)
        cubes[name, "MCC"] = mcc(cubes[name, "Open"], lr_hsi, hsi_op)
    # The repairs and all metrics run on the CPU, as in the paper's run.
    cpu = torch.device("cpu")
    cubes = {k: v.cpu() for k, v in cubes.items()}
    target, lr_hsi = target.cpu(), lr_hsi.cpu()
    op = GaussianOperator(SIGMA, SF, target.shape[-2:], cpu)
    rows = []
    for name in models:
        open_cube = cubes[name, "Open"]
        shifted = select_integer_phase(open_cube, lr_hsi, op)
        ladder = {
            "Open": open_cube,
            "MCC": cubes[name, "MCC"],
            "Affine+MCC": mcc(fit_band_affine(open_cube, lr_hsi, op), lr_hsi, op),
            "Phase+MCC": mcc(shifted, lr_hsi, op),
            "Phase+Affine+MCC": mcc(fit_band_affine(shifted, lr_hsi, op), lr_hsi, op),
        }
        rows += [{"method": name, "variant": v, **metrics(c, target, lr_hsi, op)} for v, c in ladder.items()]
    return rows


def stretch(a, lo=None, hi=None):
    if lo is None:
        lo, hi = np.percentile(a, (1, 99))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def grid(images, rows, cols, size, path, xlabels=None, ylabels=None):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False,
                             gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([]), ax.set_yticks([])
        if i < len(images):
            ax.imshow(images[i], cmap="gray")
        else:
            ax.axis("off")
    for c, label in enumerate(xlabels or []):
        axes[-1, c].set_xlabel(label, fontsize=20, family="serif")
    for r, label in enumerate(ylabels or []):
        axes[r, 0].set_ylabel(label, fontsize=20, family="serif")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def native(lr, msi, models, device, out):
    """No reference exists at 10 m: the band figures of the supplement."""
    lr_t, msi_t = torch.from_numpy(lr)[None].to(device), torch.from_numpy(msi)[None].to(device)
    recon = {"Bicubic": F.interpolate(lr_t, scale_factor=SF, mode="bicubic", align_corners=False).clamp(0, 1)}
    for name, model in models.items():
        recon[name if name == "LSO" else "Ours (open)"] = model(msi_t, lr_t, adapter_chunk_pixels=65536).clamp(0, 1)
    recon = {k: v[0].cpu().numpy() for k, v in recon.items()}
    grid([stretch(b) for b in msi], 1, 3, (9, 3.1), out / "real_msi_bands.png",
         xlabels=[f"band {b + 1}" for b in range(3)])
    grid([stretch(b) for b in lr], 6, 6, (11, 11), out / "real_hsi_bands.png",
         ylabels=[f"{r * 6}–{min(r * 6 + 5, 30)}" if r < 5 else "30" for r in range(6)])
    bands = (0, 5, 10, 15, 20, 25, 30)
    images = []
    for name in recon:
        for b in bands:
            lo, hi = np.percentile(np.concatenate([recon[m][b].ravel() for m in recon]), (1, 99))
            images.append(stretch(recon[name][b], lo, hi))
    grid(images, len(recon), len(bands), (2.0 * len(bands), 2.0 * len(recon)), out / "real_recon_bands.png",
         xlabels=[f"band {b + 1}" for b in bands], ylabels=list(recon))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with hs_last.npy and ms_last.npy")
    ap.add_argument("--ours", type=Path, required=True, help="weights/gaussian_edsr_adapter_cave_x4.pth")
    ap.add_argument("--lso", type=Path, required=True, help="the LSO release's CAVE x4 checkpoint")
    ap.add_argument("--out", type=Path, default=TOP / "runs" / "zy1d")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    device = torch.device(args.device)
    lr, msi = prepare(args.data)
    models = {"LSO": load_backbone(args.lso, device), "Ours": load_backbone(args.ours, device)}
    rows = wald(lr, msi, models, device)
    with open(args.out / "wald_metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'':24s} MPSNR    SAM   ERGAS  LR-MAE")
    for r in rows:
        print(f"{r['method'] + ' ' + r['variant']:24s} {r['MPSNR']:6.2f} {r['SAM']:6.2f} {r['ERGAS']:6.2f}  {r['lr_mae']:.1e}")
    native(lr, msi, models, device, args.out)
    print(f"wrote {args.out}/wald_metrics.csv and the three band figures")


if __name__ == "__main__":
    main()
