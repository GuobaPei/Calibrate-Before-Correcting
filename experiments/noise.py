"""LR-HSI noise and the iteration budget (supplementary Table 15).

    python -m experiments.noise --config configs/composed_cave_x4.yaml --device cuda \
        --set backbone.kind=baseline --set backbone.weights=weights/composed_edsr_cave_x4.pth \
        --snr 40

The composed capture gets zero-mean Gaussian noise after the gamma, at
``--snr`` dB per scene (``clean`` for none), clipped to [0, 1]. The frozen
backbone, the calibration and the correction all see the noisy capture. The
exponent and the PSF are selected as in ``src/evaluate.py`` (post-MCC HR-MSI
consistency at K = 160) and held fixed; the script reports SC-MCC at each K in
``--ks``, and MCC through the generating operator at K = 160. The noise is
drawn for all scenes at once from a CPU generator seeded with ``--seed``,
which reproduces the paper's draw.

Paper (EDSR; open-loop MPSNR, then the change in dB)
                  SNR    Open   K=20   K=160  True op.
  CAVE x4        clean  48.41  +1.76  +0.70  +2.79
                 40 dB  46.97  +0.79  -1.66  -0.87
                 30 dB  42.36  -0.52  -3.98  -4.02
  CAVE x8        clean  46.73  +1.05  +1.18  +1.72
                 40 dB  45.75  +0.81  +0.68  +1.07
                 30 dB  42.00  +0.37  -0.10  +0.02
  Harvard x4     clean  47.72  +1.27  +1.11  +1.65
                 40 dB  46.70  +0.65  -1.00  -0.81
                 30 dB  42.60  -0.93  -3.44  -4.11
  Harvard x8     clean  47.06  +0.65  +0.80  +0.97
                 40 dB  46.32  +0.54  +0.49  +0.62
                 30 dB  42.95  +0.13  -0.34  -0.33
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from src import backbones, calibrate, correct, metrics
from src import operators as ops
from src import spectral as spec
from src.config import load_config
from src.data import build_testset
from src.evaluate import set_seed


def add_noise(clean: torch.Tensor, snr_db: float, seed: int) -> torch.Tensor:
    """Per-scene SNR on an (N, C, h, w) CPU stack, clipped to [0, 1]."""
    dims = tuple(range(1, clean.ndim))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    unit = torch.randn(clean.shape, generator=gen, dtype=torch.float32)
    unit = unit / unit.square().mean(dim=dims, keepdim=True).sqrt()
    rms = clean.square().mean(dim=dims, keepdim=True).sqrt()
    return (clean + unit * rms / 10.0 ** (snr_db / 20.0)).clamp(0.0, 1.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.noise")
    ap.add_argument("--config", required=True, help="a configs/composed_*.yaml file")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--snr", default="40", help="clean, or the SNR in dB")
    ap.add_argument("--ks", default="20,160", help="MCC iteration budgets to report")
    ap.add_argument("--seed", type=int, default=20260809)
    ap.add_argument("--out", default=None, help="write the results JSON here")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if cfg["degradation"]["family"] != "composed":
        raise SystemExit("this experiment uses the composed protocol (configs/composed_*.yaml)")
    set_seed(int(cfg.get("seed", 0)))
    dev = torch.device(args.device)
    scale = int(cfg["scale"])
    cal, alpha = cfg["calibration"], float(cfg["correction"]["alpha"])
    gamma_true = float(cfg["degradation"]["gamma"])
    ks = sorted({int(k) for k in args.ks.split(",")})
    response = spec.load_spectral_response(cfg["spectral_response"]["path"], int(cfg["bands"]),
                                           int(cfg.get("msi_bands", 3)), device=dev)

    op = ops.build_operator(cfg)
    msis, ys, gts = zip(*build_testset(cfg, operator=op))
    capture = torch.cat(ys)
    if args.snr.lower() != "clean":
        capture = add_noise(capture, float(args.snr), args.seed)
    ys = [capture[i:i + 1].to(dev) for i in range(len(capture))]
    msis = [m.to(dev) for m in msis]
    gts = [metrics.to_hwc(g) for g in gts]

    backbone = backbones.build_backbone(cfg, device=args.device)
    x0s = [backbone.forward(m, y) for m, y in zip(msis, ys)]

    def score(xs):
        return float(np.mean([metrics.mpsnr(g, metrics.to_hwc(x))[0] for g, x in zip(gts, xs)]))

    gamma_hat, psf_hat, corrected_160, table = calibrate.select_gamma(
        x0s, ys, msis, scale, response, candidates=tuple(cal["gamma_candidates"]),
        ksize=int(cal["ksize"]), psf_steps=int(cal["psf_steps"]), mcc_alpha=alpha,
        mcc_steps=160, device=dev, msi_forward_gain=float(cal["msi_forward_gain"]))
    cal_op = ops.SpatialOperator(psf_hat, scale)
    zs = [calibrate.linearize(y, gamma_hat) for y in ys]
    open_loop = score(x0s)
    sc_mcc = {k: score(corrected_160 if k == 160 else
                       [correct.mcc(x, z, cal_op, alpha, k) for x, z in zip(x0s, zs)]) for k in ks}
    true_op = score([correct.mcc(x, calibrate.linearize(y, gamma_true), op, alpha, 160)
                     for x, y in zip(x0s, ys)])

    result = {"config": os.path.basename(cfg["_config_path"]), "snr_db": args.snr, "seed": args.seed,
              "gamma_hat": gamma_hat, "gamma_table": table, "open_loop": open_loop,
              "sc_mcc": {str(k): v for k, v in sc_mcc.items()},
              "true_operator_k160": true_op}
    gains = "  ".join(f"K={k} {v - open_loop:+.2f}" for k, v in sc_mcc.items())
    print(f"{result['config']}  SNR {args.snr}  open {open_loop:.2f}  {gains}  "
          f"true op. {true_op - open_loop:+.2f}  (gamma_hat {gamma_hat:.2f})")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"[out] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
