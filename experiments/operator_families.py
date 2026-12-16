"""Operator-family diagnostics on CAVE (supplementary Table 8).

    python -m experiments.operator_families --config configs/gaussian_cave_x4.yaml --device cuda \
        --set backbone.kind=baseline \
        --set backbone.weights=weights/gaussian_edsr_adapter_cave_x4.pth

and the same with ``gaussian_cave_x8`` for the x8 rows. The frozen
EDSR+adapter predicts from captures made with a known PSF; a PSF is fitted
from the frozen outputs and the captures alone, and MCC (alpha 2, K 320) runs
through it. Rec. is the share of the gain that MCC through the true PSF
reaches. Each fit starts from a uniform kernel and minimises, with Adam at
lr 0.1, the mean L1 distance between the captures and a reflect-padded
spatial blur of the frozen outputs; MCC then uses the circular operator of
``src/operators.py``.

Rows (x4, K = 21 support)                     Delta     Rec.   (paper)
  Gaussian       shared free PSF, 800 steps    +1.283   99.0%
  Gaussian       per-image free PSF, 400 steps +1.047   80.8%
  anisotropic    shared free PSF, 900 steps    +1.339   96.4%
  anisotropic    isotropic Gaussian (wrong)   -11.932     --
  motion L = 9   shared free PSF, 900 steps    +0.422   85.9%
  motion L = 9   isotropic Gaussian (wrong)   -16.734     --
Rows (x8, K = 25 support)
  Gaussian       rank-1 PSF, 800 steps         +2.133   95.1%
  Gaussian       full free PSF, 800 steps      +2.024   90.2%

The anisotropic PSF is an axis-aligned Gaussian with widths 3 (rows) and 1
(columns); the motion PSF is a horizontal line of nine pixels. The Gaussian
rows use the protocol's own captures, and their true PSF is the protocol's
Gaussian on the fitted support. The isotropic family is fitted by a grid over
its width (0.80 to 4.00 in steps of 0.05).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from src import backbones, correct, metrics
from src import operators as ops
from src.config import load_config
from src.data import build_testset
from src.evaluate import set_seed


def conv_down(x, w, scale):
    """Blur with a reflect-padded spatial convolution, then decimate."""
    p = w.shape[-1] // 2
    ker = w[None, None].repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), ker, groups=x.shape[1])[:, :, ::scale, ::scale]


def residual(x0s, ys, w, scale):
    return sum((conv_down(x, w, scale) - y).abs().mean() for x, y in zip(x0s, ys)) / len(x0s)


def fit(x0s, ys, scale, ksize, steps, rank1=False):
    """A non-negative unit-sum PSF: softmax over all K*K entries, or the outer
    product of two softmax profiles (rank 1)."""
    dev = x0s[0].device
    shapes = [(ksize,), (ksize,)] if rank1 else [(ksize * ksize,)]
    params = [torch.zeros(s, device=dev, requires_grad=True) for s in shapes]

    def psf():
        if rank1:
            return torch.softmax(params[0], 0)[:, None] * torch.softmax(params[1], 0)[None, :]
        return torch.softmax(params[0], 0).reshape(ksize, ksize)

    opt = torch.optim.Adam(params, lr=0.1)
    for _ in range(steps):
        opt.zero_grad()
        residual(x0s, ys, psf(), scale).backward()
        opt.step()
    return psf().detach()


def fit_isotropic(x0s, ys, scale, ksize):
    best = None
    for s in [round(0.8 + 0.05 * i, 3) for i in range(65)]:
        w = torch.tensor(ops.isotropic_gaussian_psf(s, ksize), dtype=torch.float32, device=x0s[0].device)
        with torch.no_grad():
            loss = float(residual(x0s, ys, w, scale))
        if best is None or loss < best[0]:
            best = (loss, w)
    return best[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.operator_families")
    ap.add_argument("--config", required=True, help="configs/gaussian_cave_x4.yaml or gaussian_cave_x8.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="write the results JSON here")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    set_seed(int(cfg.get("seed", 0)))
    dev = torch.device(args.device)
    scale = int(cfg["scale"])
    if cfg["degradation"]["family"] != "gaussian" or scale not in (4, 8):
        raise SystemExit("use configs/gaussian_cave_x4.yaml or configs/gaussian_cave_x8.yaml")
    alpha, K = float(cfg["correction"]["alpha"]), int(cfg["correction"]["steps"])
    ksize = {4: 21, 8: 25}[scale]
    backbone = backbones.build_backbone(cfg, device=args.device)

    g1 = lambda s: ops.gaussian_kernel_1d(ksize, s)[:, 0]
    motion = np.zeros((ksize, ksize))
    motion[ksize // 2, ksize // 2 - 4:ksize // 2 + 5] = 1.0 / 9
    gaussian = ops.isotropic_gaussian_psf(0.5 * scale, ksize)
    if scale == 4:
        families = {"Gaussian": (None, [("shared free PSF", "shared", 800), ("per-image free PSF", "per_image", 400)]),
                    "anisotropic 3:1": (np.outer(g1(3.0), g1(1.0)), [("shared free PSF", "shared", 900),
                                                                    ("isotropic (wrong)", "isotropic", 0)]),
                    "motion L=9": (motion, [("shared free PSF", "shared", 900), ("isotropic (wrong)", "isotropic", 0)])}
    else:
        families = {"Gaussian": (None, [("rank-1 PSF", "rank1", 800), ("full free PSF", "shared", 800)])}

    results = []
    for family, (true_psf, fits) in families.items():
        # None = the protocol's own captures (regenerated with the config's operator).
        capture_op = ops.build_operator(cfg) if true_psf is None else ops.SpatialOperator(true_psf, scale)
        x0s, ys, gts = [], [], []
        for msi, lr, gt in build_testset(cfg, operator=capture_op):
            msi, lr = msi.to(dev), lr.to(dev)
            x0s.append(backbone.forward(msi, lr))
            ys.append(lr)
            gts.append(metrics.to_hwc(gt))
        true_psf = gaussian if true_psf is None else true_psf
        w_true = torch.tensor(true_psf, dtype=torch.float32, device=dev)

        def score(xs):
            return float(np.mean([metrics.mpsnr(g, metrics.to_hwc(x))[0] for g, x in zip(gts, xs)]))

        def through(psf, idx=None):
            op = ops.SpatialOperator(psf.double().cpu().numpy(), scale)
            items = range(len(x0s)) if idx is None else [idx]
            return [correct.mcc(x0s[i], ys[i], op, alpha, K) for i in items]

        open_loop = score(x0s)
        oracle = score(through(w_true))
        for label, how, steps in fits:
            if how == "per_image":
                ws = [fit([x], [y], scale, ksize, steps) for x, y in zip(x0s, ys)]
                xs = [through(w, i)[0] for i, w in enumerate(ws)]
                kernel_l1 = float(np.mean([float((w - w_true).abs().sum()) for w in ws]))
            else:
                w = (fit_isotropic(x0s, ys, scale, ksize) if how == "isotropic"
                     else fit(x0s, ys, scale, ksize, steps, rank1=how == "rank1"))
                xs = through(w)
                kernel_l1 = float((w - w_true).abs().sum())
            corrected = score(xs)
            delta = corrected - open_loop
            rec = None if how == "isotropic" else 100.0 * delta / (oracle - open_loop)
            results.append({"scale": scale, "family": family, "fit": label, "open_loop": open_loop,
                            "corrected": corrected, "true_psf": oracle, "delta": delta,
                            "recovered_percent": rec, "kernel_l1_to_true": kernel_l1})
            print(f"x{scale}  {family:16s} {label:20s} open {open_loop:.3f}  MCC {corrected:.3f}  "
                  f"true PSF {oracle:.3f}  delta {delta:+.3f}  "
                  f"rec {'--' if rec is None else f'{rec:.1f}%'}", flush=True)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"[out] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
