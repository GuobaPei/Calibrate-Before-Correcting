"""Measurement-consistency correction (MCC) -- the output-space step.

Given a frozen open-loop prediction ``x0`` and the measured low-resolution
capture ``y``, MCC descends the data-fidelity term in the *output*
coordinate:

    x <- clip( x + alpha * D^T ( y - D x ),  0, 1 )

repeated for K iterations. This is the classical Irani-Peleg
back-projection; the paper claims no novelty for the update rule itself.
What matters is that ``D`` here is the *calibrated* operator (see
``calibrate``): running the identical update through a mismatched operator
loses several dB rather than gaining (``diagnostics.wrong_operator_control``).

Published settings
------------------
supplied-Gaussian protocol : alpha = 2.0, K = 320
composed protocol          : alpha = 2.0, K = 160

The step size is a flat plateau: over alpha in [0.5, 3] the final MPSNR
moves by less than 0.06 dB, so alpha is not a tuned quantity.
The correction is applied identically to every backbone -- no per-model
tuning -- which is what makes the universality comparison fair.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def mcc(x0: torch.Tensor, y: torch.Tensor, operator, alpha: float = 2.0,
        steps: int = 320, clamp=(0.0, 1.0), callback=None) -> torch.Tensor:
    """Run measurement-consistency correction.

    Parameters
    ----------
    x0        : (B, C, H, W) open-loop prediction, in [0, 1].
    y         : (B, C, h, w) measured low-resolution capture.
    operator  : object exposing ``forward``/``adjoint`` (see ``operators``).
                If it carries a nonlinearity, ``y`` must already be
                linearized (see ``calibrate.linearize``).
    alpha     : step size.
    steps     : number of iterations K.
    callback  : optional ``fn(iteration, x)`` for convergence traces.
    """
    lin = getattr(operator, "linear_forward", operator.forward)
    x = x0.clone()
    for k in range(int(steps)):
        x = x + alpha * operator.adjoint(y - lin(x))
        if clamp is not None:
            x = x.clamp(*clamp)
        if callback is not None:
            callback(k + 1, x)
    return x


@torch.no_grad()
def residual_norm(x: torch.Tensor, y: torch.Tensor, operator) -> float:
    """Mean absolute observation residual ``|D x - y|``.

    This is the quantity the loop drives down, and the only signal available
    at test time: it needs no ground truth.
    """
    lin = getattr(operator, "linear_forward", operator.forward)
    return float((lin(x) - y).abs().mean())
