"""Test-time training (TTT) -- the model-space step.

The same observation energy that drives calibration and correction can also
be descended in the *weight* coordinate: freeze everything except a small
adapter scope, take a few gradient steps on the observation residual for the
current capture, predict, then restore the weights.

This module supplies the weight-coordinate control used in the paper.  Its
result is an empirical comparison with output-space correction, not a
guarantee about which coordinate must improve more.

Published settings: 10 steps, AdamW at lr 5e-5, anchor weight 0.5, applied
per tile, with the adapter weights restored after every tile.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import spectral as spec

DEFAULT_ADAPT_SCOPE = ("process1", "process2", "process3", "ttt_l")


def observation_loss(x_hat, lr_hsi, msi, response, operator,
                     msi_forward_gain: float = 1.0) -> torch.Tensor:
    """Observation loss; the optional gain matches stored MSI quantization."""
    lin = getattr(operator, "linear_forward", operator.forward)
    pred_lr = lin(x_hat)
    if pred_lr.shape[-2:] != lr_hsi.shape[-2:]:
        pred_lr = pred_lr[:, :, :lr_hsi.shape[-2], :lr_hsi.shape[-1]]
    pred_msi = float(msi_forward_gain) * spec.project(x_hat, response)
    return F.l1_loss(pred_lr, lr_hsi) + F.l1_loss(pred_msi, msi)


def select_parameters(model, scope=DEFAULT_ADAPT_SCOPE):
    """Collect the adapter parameters named by ``scope``."""
    if not hasattr(model, "named_parameters"):
        return []
    return [p for n, p in model.named_parameters()
            if any(tag in n for tag in scope)]


def test_time_adapt(model, msi, lr_hsi, response, operator, steps: int = 10,
                    lr: float = 5e-5, anchor_weight: float = 0.5,
                    scope=DEFAULT_ADAPT_SCOPE, msi_forward_gain: float = 1.0):
    """Adapt ``model`` on this capture, predict, then restore the weights.

    The anchor term keeps the adapted prediction near the frozen open-loop
    output, which is what prevents the few-step update from drifting.
    Weights are always restored, so scenes are independent and the order of
    evaluation cannot change the result.
    """
    params = select_parameters(model, scope)
    if not params:
        raise RuntimeError(
            "no adaptable parameters matched the scope "
            f"{tuple(scope)}. TTT requires a backbone exposing an adapter "
            "scope; the weight-free 'bicubic' backbone has none."
        )

    snapshot = [p.detach().clone() for p in params]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    with torch.no_grad():
        anchor = model(msi, lr_hsi).clamp(0, 1)

    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    for _ in range(int(steps)):
        opt.zero_grad()
        pred = model(msi, lr_hsi)
        loss = observation_loss(
            pred, lr_hsi, msi, response, operator,
            msi_forward_gain=msi_forward_gain)
        if anchor_weight:
            loss = loss + anchor_weight * F.l1_loss(pred.clamp(0, 1), anchor)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        out = model(msi, lr_hsi).clamp(0, 1)

    for p, s in zip(params, snapshot):           # always restore
        p.data.copy_(s)
    return out
