import os
import numpy as np
import torch
import torch.nn.functional as F
import cv2

from tools import Pypher


_OTF_CACHE = {}


def _otf_for(x, scale_factor):
    _, _, H, W = x.shape
    sigma = float(os.environ.get("OBS_SIGMA", "0")) or (0.5 * int(scale_factor))
    key = (H, W, int(scale_factor), sigma, x.device.type, x.device.index, x.dtype)
    cached = _OTF_CACHE.get(key)
    if cached is not None:
        return cached
    ksize = 2 * int(np.ceil(3 * sigma)) + 1
    psf = np.multiply(cv2.getGaussianKernel(ksize, sigma), cv2.getGaussianKernel(ksize, sigma).T)
    otf = Pypher.psf2otf(psf, [H, W])
    bc = torch.from_numpy(otf.copy()).to(device=x.device, dtype=torch.complex64)
    bc = bc[None, None, ...]
    _OTF_CACHE[key] = bc
    return bc


def spatial_downsample_hz(x, scale_factor, target_size=None):
    _mode = os.environ.get("OBS_DOWN", "gauss")
    sf = int(scale_factor)
    if _mode == "bicubic":
        y = F.interpolate(x, scale_factor=1.0 / sf, mode="bicubic", align_corners=False)
    elif _mode == "avgpool":
        y = F.avg_pool2d(x, sf)
    else:
        bc = _otf_for(x, scale_factor)
        y = torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * bc, dim=(-2, -1)).real
        y = y[:, :, 0::sf, 0::sf]
    if target_size is not None and y.shape[-2:] != tuple(target_size):
        y = y[:, :, : target_size[0], : target_size[1]]
    return y


def default_spectral_response(hsi_bands, msi_bands, device, dtype):
    bands = torch.arange(hsi_bands, device=device, dtype=dtype)
    if msi_bands == 3:
        centers = torch.tensor([hsi_bands - 1, (hsi_bands - 1) / 2, 0], device=device, dtype=dtype)
    else:
        centers = torch.linspace(hsi_bands - 1, 0, msi_bands, device=device, dtype=dtype)
    sigma = max(float(hsi_bands) / (2.5 * max(msi_bands, 1)), 1.0)
    response = torch.exp(-0.5 * ((bands[:, None] - centers[None, :]) / sigma) ** 2)
    return response / response.sum(dim=0, keepdim=True).clamp_min(1e-12)


def load_spectral_response(path, hsi_bands, msi_bands, device, dtype):
    if path is None:
        return default_spectral_response(hsi_bands, msi_bands, device, dtype)
    arr = np.load(path)
    response = torch.as_tensor(arr, device=device, dtype=dtype)
    if response.shape == (msi_bands, hsi_bands):
        response = response.t().contiguous()
    if response.shape != (hsi_bands, msi_bands):
        raise ValueError(
            f"spectral_response must have shape {(hsi_bands, msi_bands)} "
            f"or {(msi_bands, hsi_bands)}, got {tuple(response.shape)}"
        )
    return response / response.sum(dim=0, keepdim=True).clamp_min(1e-12)


def spectral_project(x, spectral_response):
    return torch.einsum("bchw,cm->bmhw", x, spectral_response)


def observation_loss(x_hat, lr_hsi, hr_msi, spectral_response, scale_factor):
    pred_lr_hsi = spatial_downsample_hz(x_hat, scale_factor=scale_factor, target_size=lr_hsi.shape[-2:])
    pred_hr_msi = spectral_project(x_hat, spectral_response)
    loss = F.l1_loss(pred_lr_hsi, lr_hsi) + F.l1_loss(pred_hr_msi, hr_msi)
    _gw = float(os.environ.get("OBS_GRAD_WEIGHT", "0"))
    if _gw:
        loss = loss + _gw * (
            F.l1_loss(pred_hr_msi[:, :, :, 1:] - pred_hr_msi[:, :, :, :-1], hr_msi[:, :, :, 1:] - hr_msi[:, :, :, :-1])
            + F.l1_loss(pred_hr_msi[:, :, 1:, :] - pred_hr_msi[:, :, :-1, :], hr_msi[:, :, 1:, :] - hr_msi[:, :, :-1, :])
        )
    return loss


def _adaptation_loss(x_hat, lr_hsi, hr_msi, spectral_response, scale_factor, anchor=None, anchor_weight=0.0, delta_weight=0.0):
    obs = observation_loss(
        x_hat=x_hat,
        lr_hsi=lr_hsi,
        hr_msi=hr_msi,
        spectral_response=spectral_response,
        scale_factor=scale_factor,
    )
    anchor_term = x_hat.new_tensor(0.0)
    delta_term = x_hat.new_tensor(0.0)
    if anchor is not None:
        if anchor_weight > 0:
            anchor_term = F.l1_loss(x_hat, anchor)
        if delta_weight > 0:
            delta_term = F.mse_loss(x_hat, anchor)
    total = obs + float(anchor_weight) * anchor_term + float(delta_weight) * delta_term
    return total, obs.detach(), anchor_term.detach(), delta_term.detach()


def test_time_adapt(
    model,
    hr_msi,
    lr_hsi,
    spectral_response,
    scale_factor,
    steps=5,
    lr=1e-4,
    chunk_pixels=65536,
    restore=True,
    update_scope="adapter",
    anchor_weight=0.0,
    delta_weight=0.0,
    weight_decay=0.0,
    select_best=False,
    accept_obs_improve=False,
    log_prefix=None,
):
    if not getattr(model, "use_ttt_adapter", False):
        raise ValueError("test_time_adapt requires model.use_ttt_adapter=True.")
    if update_scope not in {"adapter", "head", "adapter_head", "head_only", "all"}:
        raise ValueError(f"Unknown TTT update_scope={update_scope!r}.")
    if anchor_weight < 0 or delta_weight < 0:
        raise ValueError("TTT anchor/delta weights must be non-negative.")

    was_training = model.training
    requires_grad_state = {name: p.requires_grad for name, p in model.named_parameters()}
    restore_state = None
    if restore:
        if update_scope == "adapter":
            restore_state = ("adapter", {key: value.detach().clone() for key, value in model.ttt_adapter.state_dict().items()})
        else:
            restore_state = ("model", {key: value.detach().clone() for key, value in model.state_dict().items()})

    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    if update_scope == "all":
        for name, p in model.named_parameters():
            if requires_grad_state[name]:
                p.requires_grad_(True)
                trainable.append(p)
    else:
        use_adapter = update_scope in {"adapter", "head", "adapter_head"}
        use_head = update_scope in {"head", "adapter_head", "head_only"}
        if use_adapter:
            for p in model.ttt_adapter.parameters():
                p.requires_grad_(True)
                trainable.append(p)
        if use_head:
            head = getattr(model, "flat_out", None) if getattr(model, "use_flat_ttt_head", False) else getattr(model, "outc", None)
            if head is not None:
                for p in head.parameters():
                    p.requires_grad_(True)
                    trainable.append(p)
            if hasattr(model, "residual_gamma"):
                model.residual_gamma.requires_grad_(True)
                trainable.append(model.residual_gamma)
    if not trainable:
        raise ValueError(f"TTT update_scope={update_scope!r} selected no trainable parameters.")

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    model.eval()
    with torch.no_grad():
        anchor = model(hr_msi, lr_hsi, adapter_chunk_pixels=chunk_pixels).detach()
        init_total, init_obs, init_anchor, init_delta = _adaptation_loss(
            x_hat=anchor,
            lr_hsi=lr_hsi,
            hr_msi=hr_msi,
            spectral_response=spectral_response,
            scale_factor=scale_factor,
            anchor=anchor,
            anchor_weight=anchor_weight,
            delta_weight=delta_weight,
        )
        best_total_value = float(init_total.detach().item())
        best_obs_value = float(init_obs.item())
        best_step = 0
        best_out = anchor.detach()
    if log_prefix is not None:
        print(
            f"[ttt] {log_prefix} step=0 total={best_total_value:.6e} "
            f"obs={best_obs_value:.6e} anchor={float(init_anchor.item()):.6e} "
            f"delta={float(init_delta.item()):.6e}"
        )
    model.train()

    for step_idx in range(1, steps + 1):
        x_hat = model(hr_msi, lr_hsi, adapter_chunk_pixels=chunk_pixels)
        loss, _, _, _ = _adaptation_loss(
            x_hat=x_hat,
            lr_hsi=lr_hsi,
            hr_msi=hr_msi,
            spectral_response=spectral_response,
            scale_factor=scale_factor,
            anchor=anchor,
            anchor_weight=anchor_weight,
            delta_weight=delta_weight,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if select_best or log_prefix is not None:
            model.eval()
            with torch.no_grad():
                candidate = model(hr_msi, lr_hsi, adapter_chunk_pixels=chunk_pixels).detach()
                cand_total, cand_obs, cand_anchor, cand_delta = _adaptation_loss(
                    x_hat=candidate,
                    lr_hsi=lr_hsi,
                    hr_msi=hr_msi,
                    spectral_response=spectral_response,
                    scale_factor=scale_factor,
                    anchor=anchor,
                    anchor_weight=anchor_weight,
                    delta_weight=delta_weight,
                )
                cand_total_value = float(cand_total.detach().item())
                cand_obs_value = float(cand_obs.item())
                if select_best and cand_total_value < best_total_value:
                    best_total_value = cand_total_value
                    best_obs_value = cand_obs_value
                    best_step = step_idx
                    best_out = candidate.detach()
                if log_prefix is not None:
                    print(
                        f"[ttt] {log_prefix} step={step_idx} total={cand_total_value:.6e} "
                        f"obs={cand_obs_value:.6e} anchor={float(cand_anchor.item()):.6e} "
                        f"delta={float(cand_delta.item()):.6e}"
                    )
            model.train()

    model.eval()
    with torch.no_grad():
        if select_best:
            x_hat = best_out
            selected_total_value = best_total_value
            selected_obs_value = best_obs_value
            selected_step = best_step
        else:
            x_hat = model(hr_msi, lr_hsi, adapter_chunk_pixels=chunk_pixels)
            selected_total, selected_obs, _, _ = _adaptation_loss(
                x_hat=x_hat,
                lr_hsi=lr_hsi,
                hr_msi=hr_msi,
                spectral_response=spectral_response,
                scale_factor=scale_factor,
                anchor=anchor,
                anchor_weight=anchor_weight,
                delta_weight=delta_weight,
            )
            selected_total_value = float(selected_total.detach().item())
            selected_obs_value = float(selected_obs.item())
            selected_step = steps
        if accept_obs_improve and selected_obs_value >= float(init_obs.item()):
            x_hat = anchor
            if log_prefix is not None:
                print(
                    f"[ttt] {log_prefix} rejected adaptation: "
                    f"selected_obs={selected_obs_value:.6e} init_obs={float(init_obs.item()):.6e}"
                )
        elif log_prefix is not None:
            print(
                f"[ttt] {log_prefix} selected_step={selected_step} "
                f"selected_total={selected_total_value:.6e} selected_obs={selected_obs_value:.6e}"
            )
        x_hat = x_hat.clamp(0.0, 1.0)

    if restore_state is not None:
        target, state = restore_state
        if target == "adapter":
            model.ttt_adapter.load_state_dict(state)
        else:
            model.load_state_dict(state)
    for name, p in model.named_parameters():
        p.requires_grad_(requires_grad_state[name])
    model.train(was_training)
    return x_hat
