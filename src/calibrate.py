"""Self-calibration of the degradation operator -- the operator-space step.

Everything here fits the operator from observed captures, optionally together
with the frozen open-loop prediction ``x0``. No ground truth is used, so the
whole procedure runs at test time.

Three parameterizations, in increasing generality:

``estimate_sigma``   one scalar: the width of an isotropic Gaussian.
``estimate_psf``     a free K x K kernel, softmax-parameterized so it stays
                     non-negative and sums to one.
``estimate_psf_lowrank``  a separable rank-r kernel; at x8 the free kernel
                     has more parameters than the LR grid constrains, and
                     the low-rank form restores identifiability.

and two selectors for one nonlinearity:

``select_gamma``     picks the entrywise exponent by the paper's finite-grid
                     post-MCC HR-MSI consistency score.  Each candidate gets
                     its own backbone-conditioned effective PSF and corrected
                     reconstruction before it is projected through the known
                     spectral response.

``select_gamma_measurement_only``  supplementary control that selects the exponent
                     from held-out registered HR-MSI/LR-HSI residuals, then
                     fits one shared PSF from all measurement pairs.  It does
                     not use a backbone output.

Sharing matters. All estimators fit ONE operator shared across the test
captures, because a per-image fit overfits the individual residual
(recovering ~81% of the oracle gain, against ~99% shared).
"""

from __future__ import annotations

import numpy as np
import torch

from . import operators as ops
from . import spectral as spec


# --------------------------------------------------------------------------
# Nonlinearity
# --------------------------------------------------------------------------

def linearize(y: torch.Tensor, gamma: float, floor: float = 1e-6) -> torch.Tensor:
    """Undo ``g(t) = t ** gamma`` on a measured capture."""
    if gamma == 1.0:
        return y
    return y.clamp_min(floor) ** (1.0 / gamma)


# --------------------------------------------------------------------------
# 1. Scalar Gaussian width
# --------------------------------------------------------------------------

@torch.no_grad()
def estimate_sigma(x0_list, y_list, scale: int, bounds=(0.25, 8.0),
                   coarse_steps: int = 32, refine_rounds: int = 6):
    """Fit the Gaussian width by minimizing the L1 observation residual.

    ``sigma_hat = argmin_sigma  sum_i || D_sigma(x0_i) - y_i ||_1``

    A coarse grid over ``bounds`` followed by golden-section style bracket
    refinement, giving sub-grid precision (the reported estimates land within
    ~0.006 of the true width when the operator is in family).

    Returns ``(sigma_hat, curve)`` where ``curve`` is the list of
    ``(sigma, loss)`` pairs evaluated, for plotting.
    """
    curve = []

    def loss_at(sigma: float) -> float:
        op = ops.SpatialOperator(ops.isotropic_gaussian_psf(sigma), scale,
                                 cache_key=("gauss", round(sigma, 6)))
        tot = 0.0
        for x0, y in zip(x0_list, y_list):
            tot += float((op.forward(x0) - y).abs().mean())
        val = tot / max(len(x0_list), 1)
        curve.append((sigma, val))
        return val

    lo, hi = bounds
    grid = np.linspace(lo, hi, coarse_steps)
    vals = [loss_at(float(s)) for s in grid]
    j = int(np.argmin(vals))
    lo = float(grid[max(j - 1, 0)])
    hi = float(grid[min(j + 1, len(grid) - 1)])

    for _ in range(refine_rounds):                 # ternary-search refinement
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if loss_at(m1) < loss_at(m2):
            hi = m2
        else:
            lo = m1
    sigma_hat = 0.5 * (lo + hi)
    return sigma_hat, curve


# --------------------------------------------------------------------------
# 2. Free kernel
# --------------------------------------------------------------------------

def _psf2otf_torch(psf: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Differentiable psf2otf: corner-pad then roll the centre to (0, 0)."""
    K = psf.shape[-1]
    P = K // 2
    full = torch.zeros(H, W, device=psf.device, dtype=psf.dtype)
    full[:K, :K] = psf
    full = torch.roll(full, (-P, -P), (0, 1))
    return torch.fft.fft2(full)[None, None]


def _apply_otf(x: torch.Tensor, otf: torch.Tensor, scale: int) -> torch.Tensor:
    y = torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * otf, dim=(-2, -1)).real
    return y[:, :, ::scale, ::scale]


def estimate_psf(x0_list, y_list, scale: int, ksize: int = 21,
                 steps: int = 80, lr: float = 0.1, device=None) -> np.ndarray:
    """Fit one shared free K x K PSF by gradient descent on the L1 residual.

    ``w = softmax(v)`` guarantees a non-negative, unit-sum kernel without a
    projection step. ``v`` starts at zero, i.e. a uniform kernel, so the fit
    carries no shape prior -- deliberately: a smoothness prior helps on
    Gaussian operators but destroys sharp motion kernels.
    """
    device = device or x0_list[0].device
    H, W = x0_list[0].shape[-2:]
    raw = torch.zeros(ksize * ksize, device=device, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(int(steps)):
        opt.zero_grad()
        psf = torch.softmax(raw, 0).view(ksize, ksize)
        otf = _psf2otf_torch(psf, H, W)
        loss = sum((_apply_otf(x0, otf, scale) - y).abs().mean()
                   for x0, y in zip(x0_list, y_list)) / len(x0_list)
        loss.backward()
        opt.step()
    with torch.no_grad():
        psf = torch.softmax(raw.detach(), 0).view(ksize, ksize)
    return psf.cpu().numpy().astype(np.float64)


def estimate_psf_lowrank(x0_list, y_list, scale: int, ksize: int = 25,
                         rank: int = 1, steps: int = 80, lr: float = 0.1,
                         device=None) -> np.ndarray:
    """Separable rank-``r`` variant: ``w = sum_j softmax(u_j) softmax(v_j)^T``.

    At x8 the free kernel has more free parameters than the low-resolution
    grid constrains and its recovery degrades; the separable form has far
    fewer parameters and recovers more, which is the intended behaviour for
    physically near-separable point-spread functions.
    """
    device = device or x0_list[0].device
    H, W = x0_list[0].shape[-2:]
    u = torch.zeros(rank, ksize, device=device, requires_grad=True)
    v = torch.zeros(rank, ksize, device=device, requires_grad=True)
    wts = torch.zeros(rank, device=device, requires_grad=True)
    opt = torch.optim.Adam([u, v, wts], lr=lr)

    def build():
        cu = torch.softmax(u, dim=1)
        cv = torch.softmax(v, dim=1)
        cw = torch.softmax(wts, dim=0)
        psf = sum(cw[j] * torch.outer(cu[j], cv[j]) for j in range(rank))
        return psf / psf.sum()

    for _ in range(int(steps)):
        opt.zero_grad()
        otf = _psf2otf_torch(build(), H, W)
        loss = sum((_apply_otf(x0, otf, scale) - y).abs().mean()
                   for x0, y in zip(x0_list, y_list)) / len(x0_list)
        loss.backward()
        opt.step()
    with torch.no_grad():
        psf = build().detach()
    return psf.cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------
# 3. Nonlinearity selection against the observed HR-MSI
# --------------------------------------------------------------------------

@torch.no_grad()
def _msi_consistency(x, msi, response, msi_forward_gain: float) -> float:
    """L1 distance between a projected HR-HSI estimate and observed HR-MSI."""
    projected = float(msi_forward_gain) * spec.project(x, response)
    return float((projected - msi).abs().mean())


def select_gamma(x0_list, y_list, msi_list, scale: int, response,
                 candidates=(0.5, 0.6, 0.7, 0.8), ksize: int = 21,
                 psf_steps: int = 80, mcc_alpha: float = 2.0,
                 mcc_steps: int = 160, device=None,
                 msi_forward_gain: float = 1.0):
    """Choose the entrywise exponent by post-MCC HR-MSI consistency.

    For every candidate ``g`` in the declared finite grid, the LR-HSI capture
    is linearized, one shared effective PSF is fitted from the frozen backbone
    outputs to that linearization, and MCC is run through that candidate PSF.
    The candidate is then scored by

    ``mean_i || gain * R^T x_mcc_i(g) - msi_i ||_1``.

    ``gain`` is fixed benchmark metadata that accounts for a known storage
    conversion; it is never estimated from ground truth.  Ground truth is not
    used by the selector.

    Returns ``(gamma_hat, psf_hat, corrected_list, table)`` where ``table``
    lists ``(gamma, post_mcc_hr_msi_l1)`` for every candidate.  Returning the
    winning corrected list lets the evaluator reuse it instead of running MCC
    a second time.
    """
    from .correct import mcc

    device = device or x0_list[0].device
    if not (len(x0_list) == len(y_list) == len(msi_list)):
        raise ValueError("x0, LR-HSI, and MSI scene lists must have equal length")
    if not candidates:
        raise ValueError("gamma candidates must not be empty")

    best = (float("inf"), None, None, None)
    table = []
    for g in candidates:
        z = [linearize(y, g) for y in y_list]
        psf = estimate_psf(x0_list, z, scale, ksize=ksize,
                           steps=psf_steps, device=device)
        op = ops.SpatialOperator(
            psf, scale, cache_key=("cal_gamma", float(g), id(psf)),
        )
        corrected = [
            mcc(x0, zi, op, alpha=mcc_alpha, steps=mcc_steps)
            for x0, zi in zip(x0_list, z)
        ]
        value = float(np.mean([
            _msi_consistency(out, msi, response, msi_forward_gain)
            for out, msi in zip(corrected, msi_list)
        ]))
        table.append((float(g), value))
        if value < best[0]:
            best = (value, float(g), psf, corrected)

    return best[1], best[2], best[3], table


def select_gamma_measurement_only(msi_list, y_list, scale: int, response,
                                  candidates=(0.5, 0.6, 0.7, 0.8),
                                  ksize: int = 21, psf_steps: int = 80,
                                  device=None,
                                  msi_forward_gain: float = 1.0):
    """Supplementary control: calibrate gamma and PSF from measurements alone.

    Registered HR-MSI and LR-HSI obey the commuting relation

    ``D(msi_i) = gain * R^T linearize(lr_hsi_i, gamma)``.

    Scenes are split by alternating index.  For each gamma candidate, a PSF
    fitted on one half is scored by mean L1 residual on the other half, in
    both directions.  After gamma is selected, one non-negative unit-sum PSF
    is fitted on all scenes.  No frozen-backbone prediction or ground truth
    enters this control.

    Returns ``(gamma_hat, psf_hat, table)`` where ``table`` contains
    ``(gamma, heldout_measurement_l1)`` for every candidate.
    """
    if len(msi_list) != len(y_list) or len(msi_list) < 2:
        raise ValueError(
            "measurement-only calibration needs at least two paired scenes"
        )

    device = device or msi_list[0].device
    fold_of_scene = [i % 2 for i in range(len(msi_list))]
    table = []
    best_gamma = None
    best_value = float("inf")

    for g in candidates:
        targets = [
            float(msi_forward_gain) * spec.project(linearize(y, g), response)
            for y in y_list
        ]
        heldout_scores = []
        for fold in (0, 1):
            train = [i for i, f in enumerate(fold_of_scene) if f != fold]
            heldout = [i for i, f in enumerate(fold_of_scene) if f == fold]
            psf = estimate_psf(
                [msi_list[i] for i in train],
                [targets[i] for i in train],
                scale, ksize=ksize, steps=psf_steps, device=device,
            )
            op = ops.SpatialOperator(
                psf, scale, cache_key=("measurement_cv", float(g), fold, id(psf)),
            )
            heldout_scores.extend(
                float((op.forward(msi_list[i]) - targets[i]).abs().mean())
                for i in heldout
            )

        value = float(np.mean(heldout_scores))
        table.append((float(g), value))
        if value < best_value:
            best_value, best_gamma = value, float(g)

    selected_targets = [
        float(msi_forward_gain) * spec.project(linearize(y, best_gamma), response)
        for y in y_list
    ]
    psf_hat = estimate_psf(
        msi_list, selected_targets, scale, ksize=ksize,
        steps=psf_steps, device=device,
    )
    return best_gamma, psf_hat, table
