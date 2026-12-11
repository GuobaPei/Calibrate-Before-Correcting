"""Main entry point: calibrate the degradation, then correct.

    python -m src.evaluate --config configs/composed_cave_x4.yaml

The pipeline, in the order the paper describes it:

  1. run the frozen backbone on every test capture (open loop);
  2. calibrate the operator from the observation residual alone -- the
     entrywise nonlinearity by finite-grid post-MCC HR-MSI consistency, with
     one shared backbone-conditioned effective PSF per candidate;
  3. correct each output through the calibrated operator (MCC);
  4. score open-loop and corrected against ground truth.

Steps 2 and 3 never touch ground truth. Ground truth is used only in step 4
to report the metrics.

Determinism: seeds are fixed, the operators are FFT arithmetic, and the
calibration optimizers start from a fixed initialization, so repeated runs
on the same data give identical numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from . import backbones, calibrate, correct, metrics
from . import operators as ops
from . import spectral as spec
from .config import describe, load_config
from .data import build_testset


def set_seed(seed: int = 0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def _fmt(row: dict) -> str:
    return (f"MPSNR {row['mpsnr']:7.3f}  SAM {row['sam']:6.3f}  "
            f"ERGAS {row['ergas']:6.3f}")


def run(cfg: dict, device: str = "cpu", verbose: bool = True) -> dict:
    set_seed(int(cfg.get("seed", 0)))
    dev = torch.device(device)

    scale = int(cfg["scale"])
    bands = int(cfg["bands"])
    operator = ops.build_operator(cfg)
    rel = ops.verify_adjoint(operator)
    if verbose:
        print(f"[setup] {describe(cfg)}")
        print(f"[setup] adjoint self-check: relative mismatch {rel:.2e}")

    response_cfg = cfg.get("spectral_response", {})
    response = spec.load_spectral_response(
        response_cfg.get("path"), bands, int(cfg.get("msi_bands", 3)), device=dev
    )
    if verbose:
        source = response_cfg.get("path") or "synthetic default"
        print(f"[setup] spectral response = {source}")
    testset = build_testset(cfg, operator=operator)
    backbone = backbones.build_backbone(cfg, device=device)
    if verbose:
        print(f"[data]  {len(testset)} scenes from {testset.path}")
        print(f"[model] backbone = {backbone.name}")

    # ---- 1. open loop -----------------------------------------------------
    t0 = time.time()
    x0s, ys, msis, gts = [], [], [], []
    for msi, lr, gt in testset:
        msi, lr, gt = msi.to(dev), lr.to(dev), gt.to(dev)
        x0s.append(backbone.forward(msi, lr))
        ys.append(lr)
        msis.append(msi)
        gts.append(gt)
    open_loop_s = time.time() - t0

    # ---- 2. calibrate -----------------------------------------------------
    cal = cfg.get("calibration", {})
    mode = cal.get("mode", "auto")
    if mode == "auto":
        mode = "kernel" if cfg["degradation"]["family"] == "composed" else "sigma"

    t0 = time.time()
    gamma_hat, sigma_hat, psf_hat, gamma_table = None, None, None, []
    selected_corrected = None

    if mode == "none":
        cal_op = operator
        if verbose:
            print("[cal]   disabled: using the supplied operator (oracle)")

    elif mode == "sigma":
        sigma_hat, _ = calibrate.estimate_sigma(
            x0s, ys, scale,
            bounds=tuple(cal.get("sigma_bounds", (0.25, 8.0))),
            coarse_steps=int(cal.get("coarse_steps", 32)),
            refine_rounds=int(cal.get("refine_rounds", 6)))
        cal_op = ops.SpatialOperator(ops.isotropic_gaussian_psf(sigma_hat), scale,
                                     cache_key=("cal_sigma", round(sigma_hat, 6)))
        if verbose:
            print(f"[cal]   sigma_hat = {sigma_hat:.4f}")

    elif mode == "kernel":
        cands = tuple(cal.get("gamma_candidates", (0.5, 0.6, 0.7, 0.8)))
        search_gamma = bool(cal.get(
            "search_gamma",
            cal.get("force_gamma_search",
                    cfg["degradation"]["family"] == "composed"),
        ))
        if search_gamma:
            gamma_hat, psf_hat, selected_corrected, gamma_table = (
                calibrate.select_gamma(
                    x0s, ys, msis, scale, response, candidates=cands,
                    ksize=int(cal.get("ksize", 21)),
                    psf_steps=int(cal.get("psf_steps", 80)),
                    mcc_alpha=float(cfg["correction"]["alpha"]),
                    mcc_steps=int(cfg["correction"]["steps"]), device=dev,
                    msi_forward_gain=float(cal.get("msi_forward_gain", 1.0)),
                )
            )
            if verbose:
                print(f"[cal]   gamma_hat = {gamma_hat:.2f}  "
                      f"(post-MCC HR-MSI L1, "
                      f"gain {float(cal.get('msi_forward_gain', 1.0)):.8f}; "
                      f"candidates {dict((g, round(s, 6)) for g, s in gamma_table)})")
        else:
            gamma_hat = 1.0
            psf_hat = calibrate.estimate_psf(
                x0s, ys, scale, ksize=int(cal.get("ksize", 21)),
                steps=int(cal.get("psf_steps", 80)), device=dev)
        cal_op = ops.SpatialOperator(psf_hat, scale, cache_key=("cal_psf", id(psf_hat)))
        if verbose:
            print(f"[cal]   kernel support {psf_hat.shape[0]}x{psf_hat.shape[1]}, "
                  f"mass {psf_hat.sum():.4f}")
    else:
        raise ValueError(f"unknown calibration.mode: {mode!r}")
    calib_s = time.time() - t0

    # ---- 3. correct + 4. score -------------------------------------------
    alpha = float(cfg["correction"]["alpha"])
    steps = int(cfg["correction"]["steps"])
    per_scene = []
    t0 = time.time()
    for i, (x0, y, gt) in enumerate(zip(x0s, ys, gts)):
        z = calibrate.linearize(y, gamma_hat) if gamma_hat not in (None, 1.0) else y
        xc = (selected_corrected[i] if selected_corrected is not None else
              correct.mcc(x0, z, cal_op, alpha=alpha, steps=steps))
        g = metrics.to_hwc(gt)
        row = {
            "scene": i,
            "open_loop": metrics.evaluate_all(g, metrics.to_hwc(x0)),
            "corrected": metrics.evaluate_all(g, metrics.to_hwc(xc)),
            "residual_before": correct.residual_norm(x0, z, cal_op),
            "residual_after": correct.residual_norm(xc, z, cal_op),
        }
        per_scene.append(row)
        if verbose:
            print(f"  scene {i:2d}  open {_fmt(row['open_loop'])}   "
                  f"-> corrected {_fmt(row['corrected'])}  "
                  f"(dMPSNR {row['corrected']['mpsnr'] - row['open_loop']['mpsnr']:+.3f})")
    correct_s = time.time() - t0

    def mean_of(stage, key):
        return float(np.mean([r[stage][key] for r in per_scene]))

    summary = {
        "config": os.path.basename(cfg.get("_config_path", "")),
        "description": describe(cfg),
        "scenes": len(per_scene),
        "calibration": {"mode": mode, "sigma_hat": sigma_hat,
                        "gamma_hat": gamma_hat,
                        "gamma_table": gamma_table,
                        "gamma_selector": ("post_mcc_hr_msi_l1"
                                             if mode == "kernel" and gamma_table
                                             else None),
                        "msi_forward_gain": (
                            float(cal.get("msi_forward_gain", 1.0))
                            if gamma_table else None),
                        "kernel_support": None if psf_hat is None else list(psf_hat.shape)},
        "correction": {"alpha": alpha, "steps": steps},
        "open_loop": {k: mean_of("open_loop", k) for k in ("mpsnr", "sam", "ergas")},
        "corrected": {k: mean_of("corrected", k) for k in ("mpsnr", "sam", "ergas")},
        "timing_seconds": {"open_loop": open_loop_s, "calibration": calib_s,
                           "correction": correct_s},
        "per_scene": per_scene,
    }
    summary["delta_mpsnr"] = summary["corrected"]["mpsnr"] - summary["open_loop"]["mpsnr"]

    if verbose:
        print("-" * 72)
        print(f"open loop   {_fmt(summary['open_loop'])}")
        print(f"corrected   {_fmt(summary['corrected'])}")
        print(f"delta MPSNR {summary['delta_mpsnr']:+.3f} dB over "
              f"{summary['scenes']} scenes")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.evaluate",
        description="Calibrate the degradation, then correct: evaluation.")
    ap.add_argument("--config", required=True, help="path to a YAML config")
    ap.add_argument("--device", default="cpu", help="cpu or cuda[:i]")
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config key, e.g. --set correction.steps=80")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the operator and validate the config without "
                         "reading data")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)

    if args.dry_run:
        operator = ops.build_operator(cfg)
        rel = ops.verify_adjoint(operator)
        print(f"[dry-run] config OK: {describe(cfg)}")
        print(f"[dry-run] operator built, adjoint mismatch {rel:.2e}")
        print(f"[dry-run] data path that would be read: {cfg['data']['path']}")
        print(f"[dry-run] exists: {os.path.exists(cfg['data']['path'])}")
        return 0

    summary = run(cfg, device=args.device, verbose=not args.quiet)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[out]   wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
