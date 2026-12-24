"""Supplementary diagnostics.

    python -m src.diagnostics --config configs/composed_cave_x4.yaml --which all

Four controls, each answering an objection the main table cannot:

``wrong_operator``  Correct through a deliberately mismatched operator (an
                    isotropic Gaussian, when the true operator is composed).
                    If any smoothing would do, this should still help. It
                    does not, which is what shows the *calibrated* operator
                    carries the gain rather than the correction loop being
                    generically beneficial. Two numbers are reported:
                    ``wrong_operator`` inverts the exponent first, so only the
                    PSF is wrong; ``wrong_operator_raw_capture`` does not, and
                    is the "Wrong op." column of the paper (see README).

``hidden_scale``    Hide the operator's width and re-estimate it while the
                    true width is swept away from the trained setting. Tests
                    whether calibration tracks a shifting operator.

``alpha_sweep``     Vary the correction step size. The reported plateau is
                    the evidence that alpha is not a tuned quantity.

``convergence``     MPSNR against iteration count, for the convergence plot.

``measurement_only``  Select gamma by two-fold registered-measurement
                    residual, fit the PSF on all measurement pairs, then run
                    the same frozen-backbone MCC.  This isolates whether the
                    backbone output is needed for operator calibration.

Every diagnostic reports the metric it moves; none of them tunes anything
used by the main entry point.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from . import backbones, calibrate, correct, metrics
from . import operators as ops
from . import spectral as spec
from .config import load_config
from .data import build_testset
from .evaluate import set_seed


def _prepare(cfg, device):
    dev = torch.device(device)
    operator = ops.build_operator(cfg)
    testset = build_testset(cfg, operator=operator)
    backbone = backbones.build_backbone(cfg, device=device)
    x0s, ys, msis, gts = [], [], [], []
    for msi, lr, gt in testset:
        msi, lr, gt = msi.to(dev), lr.to(dev), gt.to(dev)
        x0s.append(backbone.forward(msi, lr))
        ys.append(lr)
        msis.append(msi)
        gts.append(gt)
    return dev, operator, x0s, ys, msis, gts


def _mean_mpsnr(gts, xs):
    return float(np.mean([metrics.mpsnr(metrics.to_hwc(g), metrics.to_hwc(x))[0]
                          for g, x in zip(gts, xs)]))


def wrong_operator(cfg, device="cpu"):
    """Matched vs. mismatched operator, iteration budget held fixed."""
    dev, operator, x0s, ys, msis, gts = _prepare(cfg, device)
    scale = int(cfg["scale"])
    gamma = float(cfg["degradation"].get("gamma", 1.0))
    alpha = float(cfg["correction"]["alpha"])
    steps = int(cfg["correction"]["steps"])
    zs = [calibrate.linearize(y, gamma) for y in ys]

    base = _mean_mpsnr(gts, x0s)
    matched = _mean_mpsnr(gts, [correct.mcc(x, z, operator, alpha, steps)
                                for x, z in zip(x0s, zs)])
    wrong_op = ops.SpatialOperator(
        ops.isotropic_gaussian_psf(0.5 * scale), scale, cache_key=("wrong", scale))
    wrong = _mean_mpsnr(gts, [correct.mcc(x, z, wrong_op, alpha, steps)
                              for x, z in zip(x0s, zs)])
    # The paper's column: the same wrong PSF on the raw capture, exponent left in.
    raw = _mean_mpsnr(gts, [correct.mcc(x, y, wrong_op, alpha, steps)
                            for x, y in zip(x0s, ys)])
    return {"open_loop": base, "matched_operator": matched,
            "wrong_operator": wrong, "wrong_operator_raw_capture": raw,
            "delta_matched": matched - base, "delta_wrong": wrong - base,
            "delta_wrong_raw_capture": raw - base}


def hidden_scale(cfg, device="cpu", factors=(0.75, 1.0, 1.25, 1.5)):
    """Re-estimate the width while the true width is swept."""
    dev, _, _, _, _, gts = _prepare(cfg, device)
    scale = int(cfg["scale"])
    alpha = float(cfg["correction"]["alpha"])
    steps = int(cfg["correction"]["steps"])
    backbone = backbones.build_backbone(cfg, device=device)
    sigma_star = 0.5 * scale
    rows = []
    for f in factors:
        sigma_true = sigma_star * f
        true_op = ops.SpatialOperator(ops.isotropic_gaussian_psf(sigma_true), scale,
                                      cache_key=("true", round(sigma_true, 6)))
        ts = build_testset(cfg, operator=true_op)
        x0s, ys, gts_f = [], [], []
        for msi, _, gt in ts:
            msi, gt = msi.to(dev), gt.to(dev)
            y = true_op.forward(gt)
            x0s.append(backbone.forward(msi, y))
            ys.append(y)
            gts_f.append(gt)
        sigma_hat, _ = calibrate.estimate_sigma(x0s, ys, scale)
        blind_op = ops.SpatialOperator(ops.isotropic_gaussian_psf(sigma_hat), scale,
                                       cache_key=("blind", round(sigma_hat, 6)))
        base = _mean_mpsnr(gts_f, x0s)
        blind = _mean_mpsnr(gts_f, [correct.mcc(x, y, blind_op, alpha, steps)
                                    for x, y in zip(x0s, ys)])
        oracle = _mean_mpsnr(gts_f, [correct.mcc(x, y, true_op, alpha, steps)
                                     for x, y in zip(x0s, ys)])
        recovered = ((blind - base) / (oracle - base) * 100.0
                     if abs(oracle - base) > 1e-9 else float("nan"))
        rows.append({"factor": f, "sigma_true": sigma_true,
                     "sigma_hat": sigma_hat, "sigma_abs_error": abs(sigma_hat - sigma_true),
                     "open_loop": base, "blind": blind, "oracle": oracle,
                     "recovered_percent": recovered})
    return rows


def alpha_sweep(cfg, device="cpu", alphas=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0)):
    """Sensitivity of the final metric to the correction step size."""
    dev, operator, x0s, ys, _, gts = _prepare(cfg, device)
    gamma = float(cfg["degradation"].get("gamma", 1.0))
    steps = int(cfg["correction"]["steps"])
    zs = [calibrate.linearize(y, gamma) for y in ys]
    rows = [{"alpha": a,
             "mpsnr": _mean_mpsnr(gts, [correct.mcc(x, z, operator, a, steps)
                                        for x, z in zip(x0s, zs)])}
            for a in alphas]
    spread = max(r["mpsnr"] for r in rows) - min(r["mpsnr"] for r in rows)
    return {"rows": rows, "spread_db": spread}


def convergence(cfg, device="cpu", checkpoints=(0, 10, 20, 40, 80, 160, 320)):
    """MPSNR as a function of the number of correction iterations."""
    dev, operator, x0s, ys, _, gts = _prepare(cfg, device)
    gamma = float(cfg["degradation"].get("gamma", 1.0))
    alpha = float(cfg["correction"]["alpha"])
    zs = [calibrate.linearize(y, gamma) for y in ys]
    marks = sorted(set(int(c) for c in checkpoints))
    traces = {m: [] for m in marks}
    for x0, z in zip(x0s, zs):
        x = x0.clone()
        if 0 in traces:
            traces[0].append(x.clone())
        prev = 0
        for m in [m for m in marks if m > 0]:
            x = correct.mcc(x, z, operator, alpha, m - prev)
            traces[m].append(x.clone())
            prev = m
    return [{"iterations": m, "mpsnr": _mean_mpsnr(gts, traces[m])} for m in marks]


def measurement_only(cfg, device="cpu"):
    """Measurement-only gamma/PSF calibration followed by the same MCC."""
    dev, _, x0s, ys, msis, gts = _prepare(cfg, device)
    scale = int(cfg["scale"])
    cal = cfg.get("calibration", {})
    response_cfg = cfg.get("spectral_response", {})
    response = spec.load_spectral_response(
        response_cfg.get("path"), int(cfg["bands"]),
        int(cfg.get("msi_bands", 3)), device=dev,
    )
    gamma_hat, psf_hat, gamma_table = calibrate.select_gamma_measurement_only(
        msis, ys, scale, response,
        candidates=tuple(cal.get("gamma_candidates", (0.5, 0.6, 0.7, 0.8))),
        ksize=int(cal.get("ksize", 21)),
        psf_steps=int(cal.get("psf_steps", 80)),
        device=dev,
        msi_forward_gain=float(cal.get("msi_forward_gain", 1.0)),
    )
    op = ops.SpatialOperator(
        psf_hat, scale, cache_key=("measurement_only", id(psf_hat)),
    )
    zs = [calibrate.linearize(y, gamma_hat) for y in ys]
    corrected = [
        correct.mcc(
            x0, z, op,
            alpha=float(cfg["correction"]["alpha"]),
            steps=int(cfg["correction"]["steps"]),
        )
        for x0, z in zip(x0s, zs)
    ]
    base = _mean_mpsnr(gts, x0s)
    result = _mean_mpsnr(gts, corrected)
    return {
        "gamma_hat": gamma_hat,
        "gamma_selector": "two_fold_measurement_l1",
        "gamma_table": gamma_table,
        "kernel_support": list(psf_hat.shape),
        "kernel_mass": float(psf_hat.sum()),
        "open_loop": base,
        "measurement_only_calibration_mcc": result,
        "delta_mpsnr": result - base,
    }


DIAGNOSTICS = {"wrong_operator": wrong_operator, "hidden_scale": hidden_scale,
               "alpha_sweep": alpha_sweep, "convergence": convergence,
               "measurement_only": measurement_only}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.diagnostics",
                                 description="Supplementary diagnostics.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--which", default="all",
                    help="comma-separated: " + ",".join(DIAGNOSTICS) + ", or all")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 0)))
    names = list(DIAGNOSTICS) if args.which == "all" else \
        [w.strip() for w in args.which.split(",")]
    unknown = [n for n in names if n not in DIAGNOSTICS]
    if unknown:
        raise SystemExit(f"unknown diagnostic(s): {unknown}; "
                         f"available: {sorted(DIAGNOSTICS)}")

    results = {}
    for n in names:
        print(f"\n=== {n} ===")
        results[n] = DIAGNOSTICS[n](cfg, device=args.device)
        print(json.dumps(results[n], indent=2, default=float))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=float)
        print(f"\n[out]   wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
