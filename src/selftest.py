"""Self-contained correctness checks -- no data download required.

    python -m src.selftest

Builds a small synthetic scene, degrades it with a known operator, and
checks that the implementation does what the paper says it does:

  1. D and D^T are genuine adjoints (this is what makes the correction step
     a descent direction);
  2. the composed PSF is non-negative and sums to one;
  3. scalar calibration recovers a hidden Gaussian width from the
     observation residual alone;
  4. free-kernel calibration recovers a hidden kernel;
  5. the nonlinearity is identified by the finite-grid post-MCC HR-MSI score;
  6. the independent measurement-only two-fold control identifies the same
     nonlinearity and returns a valid PSF;
  7. correction through the matched operator improves MPSNR, and through a
     mismatched operator it does not.

Exit status is non-zero if any check fails.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import calibrate, correct, metrics
from . import operators as ops
from . import spectral as spec

PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    _results.append((PASS if ok else FAIL, name, detail))
    print(f"[{PASS if ok else FAIL}] {name}" + (f"  --  {detail}" if detail else ""))
    return ok


def make_scene(n=2, bands=31, size=192, seed=0):
    """A spectrally correlated synthetic cube plus its MSI.

    The spatial content is multi-octave on purpose. A blur kernel is only
    identifiable from frequencies the scene actually contains, so a single
    smooth octave leaves a free kernel under-determined -- which is the same
    reason the paper shares one kernel across captures rather than fitting
    one per image.
    """
    rng = np.random.default_rng(seed)

    def octave(div):
        c = torch.tensor(rng.random((n, 1, size // div, size // div)),
                         dtype=torch.float32)
        return F.interpolate(c, size=(size, size), mode="bicubic",
                             align_corners=False)

    big = octave(8) + 0.5 * octave(4) + 0.25 * octave(2)
    ramp = torch.linspace(0.4, 1.0, bands)[None, :, None, None]
    gt = big * ramp
    gt = (gt - gt.min()) / (gt.max() - gt.min())
    response = spec.default_spectral_response(bands, 3)
    return gt, spec.project(gt, response), response


def main(argv=None) -> int:
    torch.manual_seed(0)
    np.random.seed(0)
    scale, bands = 4, 31
    gt, msi, response = make_scene(bands=bands)
    scenes = [gt[i:i + 1] for i in range(gt.shape[0])]
    msis = [msi[i:i + 1] for i in range(msi.shape[0])]

    # 1. adjointness -------------------------------------------------------
    gauss = ops.SpatialOperator(ops.isotropic_gaussian_psf(0.5 * scale), scale)
    rel_g = ops.verify_adjoint(gauss)
    check("Gaussian operator: <Dx,y> == <x,D^T y>", rel_g < 1e-5, f"rel={rel_g:.2e}")

    psf_c = ops.compose_psf(
        ops.anisotropic_gaussian_psf(21, 3.0, 1.2, 30),
        ops.motion_psf(7, 45))
    composed = ops.ComposedOperator(psf_c, scale, gamma=0.6)
    rel_c = ops.verify_adjoint(composed)
    check("Composed operator: <Dx,y> == <x,D^T y>", rel_c < 1e-5, f"rel={rel_c:.2e}")

    # 2. PSF is a probability kernel ---------------------------------------
    check("Composed PSF is non-negative and sums to 1",
          psf_c.min() >= -1e-12 and abs(psf_c.sum() - 1.0) < 1e-9,
          f"min={psf_c.min():.2e} sum={psf_c.sum():.6f}")

    # 3. scalar calibration recovers a hidden width -------------------------
    sigma_star = 2.0
    true_op = ops.SpatialOperator(ops.isotropic_gaussian_psf(sigma_star), scale,
                                  cache_key=("st", sigma_star))
    ys = [true_op.forward(s) for s in scenes]
    sigma_hat, _ = calibrate.estimate_sigma(scenes, ys, scale)
    check("scalar calibration recovers a hidden Gaussian width",
          abs(sigma_hat - sigma_star) < 0.05,
          f"sigma_hat={sigma_hat:.4f} vs {sigma_star}")

    # 4. free-kernel calibration recovers a hidden kernel --------------------
    # The absolute error depends on how much texture the scene offers; what
    # must hold is that the fitted kernel is far closer to the truth than a
    # plainly wrong kernel of the same support.
    psf_hat = calibrate.estimate_psf(scenes, ys, scale, ksize=13, steps=300)
    psf_true = ops.isotropic_gaussian_psf(sigma_star, ksize=13)
    psf_bad = ops.isotropic_gaussian_psf(0.6, ksize=13)
    l1 = float(np.abs(psf_hat - psf_true).sum())
    l1_bad = float(np.abs(psf_bad - psf_true).sum())
    check("free-kernel calibration recovers the hidden kernel",
          l1 < 0.25 and l1 < 0.4 * l1_bad,
          f"||w_hat - w_true||_1 = {l1:.4f} vs wrong-kernel baseline {l1_bad:.4f}")

    # 5. nonlinearity identified by post-MCC HR-MSI consistency -------------
    gamma_star = 0.6
    msi_forward_gain = 1.00390625
    ys_nl = [composed.forward(s) for s in scenes]
    stored_msis = [msi_forward_gain * msi for msi in msis]
    gamma_hat, _, selected_corrected, table = calibrate.select_gamma(
        scenes, ys_nl, stored_msis, scale, response,
        candidates=(0.5, 0.6, 0.7, 0.8), ksize=21, psf_steps=40,
        mcc_alpha=2.0, mcc_steps=40,
        msi_forward_gain=msi_forward_gain)
    check("post-MCC HR-MSI consistency selects the true nonlinearity",
          abs(gamma_hat - gamma_star) < 1e-9 and
          len(selected_corrected) == len(scenes),
          f"gamma_hat={gamma_hat} vs {gamma_star}; scores={[(g, round(s, 5)) for g, s in table]}")

    # 6. measurement-only two-fold control ---------------------------------
    direct_gamma, direct_psf, direct_table = \
        calibrate.select_gamma_measurement_only(
            stored_msis, ys_nl, scale, response,
            candidates=(0.5, 0.6, 0.7, 0.8), ksize=21, psf_steps=40,
            msi_forward_gain=msi_forward_gain)
    check("two-fold measurement-only calibration selects gamma and a valid PSF",
          abs(direct_gamma - gamma_star) < 1e-9 and
          direct_psf.min() >= 0.0 and abs(direct_psf.sum() - 1.0) < 1e-6,
          f"gamma_hat={direct_gamma} vs {gamma_star}; "
          f"mass={direct_psf.sum():.6f}; "
          f"scores={[(g, round(s, 5)) for g, s in direct_table]}")

    # 7. matched correction helps; mismatched does not ----------------------
    x0s = [F.interpolate(y, scale_factor=scale, mode="bicubic",
                         align_corners=False).clamp(0, 1) for y in ys]
    base = float(np.mean([metrics.mpsnr(metrics.to_hwc(g), metrics.to_hwc(x))[0]
                          for g, x in zip(scenes, x0s)]))
    matched = float(np.mean([
        metrics.mpsnr(metrics.to_hwc(g),
                      metrics.to_hwc(correct.mcc(x, y, true_op, 2.0, 120)))[0]
        for g, x, y in zip(scenes, x0s, ys)]))
    wrong_op = ops.SpatialOperator(ops.isotropic_gaussian_psf(0.6), scale,
                                   cache_key=("wr", 0.6))
    wrong = float(np.mean([
        metrics.mpsnr(metrics.to_hwc(g),
                      metrics.to_hwc(correct.mcc(x, y, wrong_op, 2.0, 120)))[0]
        for g, x, y in zip(scenes, x0s, ys)]))
    check("correction through the MATCHED operator improves MPSNR",
          matched > base + 1.0, f"{base:.3f} -> {matched:.3f} dB")
    check("correction through a MISMATCHED operator is worse than matched",
          wrong < matched, f"wrong {wrong:.3f} vs matched {matched:.3f} dB")

    # ---------------------------------------------------------------------
    n_fail = sum(1 for s, _, _ in _results if s == FAIL)
    print("-" * 68)
    print(f"{len(_results) - n_fail}/{len(_results)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
