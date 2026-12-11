import argparse
import datetime
import os
import random
import sys
import time
from os.path import abspath, dirname, join

script_dir = dirname(abspath(__file__))
project_root = dirname(script_dir)
os.chdir(project_root)
for path in [project_root, script_dir]:
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from scripts.lso_utils import add_lso_args, apply_dataset_config, build_lso_model, fill_lso_defaults, get_device, load_lso_checkpoint, save_lso_checkpoint
from scripts.ttt_utils import load_spectral_response, observation_loss, test_time_adapt
from tools.dataset import DatasetFromHdf5
from tools.metrics import PSNR


def set_random_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True


def _gaussian_window(window_size, sigma, channels, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    win2d = (g.t() @ g).unsqueeze(0).unsqueeze(0)  # [1,1,ws,ws]
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


def _gaussian_ssim_loss(out, ref, window_size=11, sigma=1.5, data_range=1.0):
    """Band-averaged SSIM on [0,1] tensors. Returns (1 - mean_SSIM) so it can be
    added as a loss term. out/ref: [B, C, H, W]. Depthwise (per-band) windows."""
    out = out.clamp(0.0, 1.0)
    ref = ref.clamp(0.0, 1.0)
    B, C, H, W = out.shape
    ws = min(window_size, H, W)
    if ws < 3:
        return out.new_zeros(())
    if ws % 2 == 0:
        ws -= 1
    win = _gaussian_window(ws, sigma, C, out.device, out.dtype)
    pad = ws // 2
    mu_x = F.conv2d(out, win, padding=pad, groups=C)
    mu_y = F.conv2d(ref, win, padding=pad, groups=C)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.conv2d(out * out, win, padding=pad, groups=C) - mu_x2
    sigma_y2 = F.conv2d(ref * ref, win, padding=pad, groups=C) - mu_y2
    sigma_xy = F.conv2d(out * ref, win, padding=pad, groups=C) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return 1.0 - ssim_map.mean()



def build_parser(description, default_dataset, dataset_choices, default_dataroot, default_model):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", type=str, default=default_dataset, choices=dataset_choices)
    parser.add_argument("--dataroot", type=str, default=default_dataroot)
    parser.add_argument("--model", type=str, default=default_model, choices=["lso_x4", "lso_x8"])
    parser.add_argument("--batchSize", type=int, default=16)
    parser.add_argument("--testBatchSize", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--val_threads", type=int, default=2)
    parser.add_argument("--start_epochs", type=int, default=0)
    parser.add_argument("--n_epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_interval", type=int, default=10)
    parser.add_argument("--save_root", type=str, default=join(project_root, "checkpoints"))
    parser.add_argument("--save_every", type=int, default=0, help="Save periodic epoch checkpoints when > 0")
    parser.add_argument("--max_train_batches", type=int, default=None, help="Optional limit for smoke tests")
    parser.add_argument("--max_val_batches", type=int, default=None, help="Optional limit for smoke tests")
    parser.add_argument("--no_save", action="store_true", default=False, help="Disable checkpoint writes during smoke tests")
    parser.add_argument("--resume_model_path", type=str, default=None, help="Resume model weights from a previous LSO checkpoint")
    add_lso_args(parser)
    return parser


def _ttt_trainable_params(model, update_scope):
    if not getattr(model, "use_ttt_adapter", False):
        raise ValueError("--ttt_steps > 0 requires --use_ttt_adapter.")
    if update_scope not in {"adapter", "head", "adapter_head", "head_only", "all"}:
        raise ValueError(f"Unknown TTT update_scope={update_scope!r}.")

    params = []
    seen = set()

    def add_param(p):
        if p is None or not p.requires_grad or id(p) in seen:
            return
        seen.add(id(p))
        params.append(p)

    if update_scope == "all":
        for p in model.parameters():
            add_param(p)
    else:
        use_adapter = update_scope in {"adapter", "head", "adapter_head"}
        use_head = update_scope in {"head", "adapter_head", "head_only"}
        if use_adapter:
            for p in model.ttt_adapter.parameters():
                add_param(p)
        if use_head:
            head = getattr(model, "flat_out", None) if getattr(model, "use_flat_ttt_head", False) else getattr(model, "outc", None)
            if head is not None:
                for p in head.parameters():
                    add_param(p)
            if hasattr(model, "residual_gamma"):
                add_param(model.residual_gamma)

    if not params:
        raise ValueError(f"TTT update_scope={update_scope!r} selected no trainable parameters.")
    return params


def _restore_params(params, snapshot):
    with torch.no_grad():
        for p, saved in zip(params, snapshot):
            p.copy_(saved)


def _train_time_ttt_forward(model, input_rgb, ms, opt, spectral_response):
    inner_params = _ttt_trainable_params(model, opt.ttt_update_scope)
    snapshot = [p.detach().clone() for p in inner_params]
    requires_grad_state = {name: p.requires_grad for name, p in model.named_parameters()}
    adapter_chunk_pixels = None if opt.ttt_chunk_pixels <= 0 else opt.ttt_chunk_pixels

    model.eval()
    with torch.no_grad():
        anchor = model(input_rgb, ms, adapter_chunk_pixels=adapter_chunk_pixels).detach()

    for p in model.parameters():
        p.requires_grad_(False)
    for p in inner_params:
        p.requires_grad_(True)

    inner_optimizer = optim.AdamW(inner_params, lr=opt.ttt_lr, weight_decay=opt.ttt_weight_decay)
    model.train()
    current_response = model.get_spectral_response() if opt.learn_spectral_response else spectral_response
    for _ in range(opt.ttt_steps):
        out = model(input_rgb, ms, adapter_chunk_pixels=adapter_chunk_pixels)
        loss = observation_loss(
            x_hat=out,
            lr_hsi=ms,
            hr_msi=input_rgb,
            spectral_response=current_response,
            scale_factor=opt.sf,
        )
        if opt.ttt_anchor_weight > 0:
            loss = loss + opt.ttt_anchor_weight * F.l1_loss(out, anchor)
        if opt.ttt_delta_weight > 0:
            loss = loss + opt.ttt_delta_weight * F.mse_loss(out, anchor)
        inner_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        inner_optimizer.step()

    for name, p in model.named_parameters():
        p.requires_grad_(requires_grad_state[name])
    for p in model.parameters():
        p.grad = None

    model.train()
    out = model(input_rgb, ms, adapter_chunk_pixels=adapter_chunk_pixels)
    return out, inner_params, snapshot


def run_training(opt, dataset_config, train_file, val_file, checkpoint_group):
    set_random_seed(opt.seed)
    opt = fill_lso_defaults(apply_dataset_config(opt, dataset_config))
    device = get_device(opt.gpu)
    train_set = DatasetFromHdf5(join(opt.dataroot, train_file), opt.dataset)
    val_set = DatasetFromHdf5(join(opt.dataroot, val_file), opt.dataset)
    train_loader = DataLoader(train_set, batch_size=opt.batchSize, shuffle=True, num_workers=opt.threads, pin_memory=torch.cuda.is_available(), persistent_workers=opt.threads > 0)
    val_loader = DataLoader(val_set, batch_size=opt.testBatchSize, shuffle=False, num_workers=opt.val_threads, pin_memory=torch.cuda.is_available())

    model = build_lso_model(opt, device)
    resumed_epoch = None
    if opt.resume_model_path:
        resumed_epoch, _ = load_lso_checkpoint(opt.resume_model_path, model, device)
        if resumed_epoch is not None and opt.start_epochs <= int(resumed_epoch):
            opt.start_epochs = int(resumed_epoch) + 1
        print(f"Resumed model from {opt.resume_model_path}; checkpoint_epoch={resumed_epoch}; start_epoch={opt.start_epochs}")
    loss_fn = nn.L1Loss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    if os.environ.get("LR_SCHED","cosine")=="step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(os.environ.get("STEP_SIZE","300")), gamma=float(os.environ.get("STEP_GAMMA","0.6")))
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.n_epochs, eta_min=opt.lr * 0.01)
    if opt.ttt_steps > 0 and not opt.use_ttt_adapter:
        raise ValueError("--ttt_steps > 0 requires --use_ttt_adapter.")
    spectral_response = None
    needs_spectral_response = (opt.use_obs_loss or opt.ttt_steps > 0) and not opt.learn_spectral_response
    if needs_spectral_response:
        spectral_response = load_spectral_response(
            opt.spectral_response_path,
            hsi_bands=opt.n_bands,
            msi_bands=opt.n_bands_rgb,
            device=device,
            dtype=torch.float32,
        )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print("=" * 70)
    print(f"LSO training: dataset={opt.dataset}, model={opt.model}, sf={opt.sf}")
    print(f"Data root: {opt.dataroot}")
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")
    print(f"Trainable parameters: {trainable:,} ({trainable / 1e6:.2f}M)")
    print(f"Total parameters: {total:,} ({total / 1e6:.2f}M)")
    print(f"Architecture: {'flat EDSR -> TTT -> residual head' if opt.use_flat_ttt_head else 'LSO U-Net/NSB -> HSI residual + optional output adapter'}")
    if hasattr(model, "residual_gamma"):
        print(f"Residual gamma init/current: {model.residual_gamma.detach().item():.6f}")
    print(f"TTT adapter: {'enabled' if opt.use_ttt_adapter else 'disabled'}")
    if opt.use_ttt_adapter:
        print(f"TTT adapter type: {opt.ttt_adapter_type}")
        if opt.ttt_adapter_type == "lact_window":
            print(
                "LaCT window adapter: "
                f"hidden={opt.ttt_hidden}, head_dim={opt.ttt_head_dim}, "
                f"window={opt.ttt_lact_window_size}, depth={opt.ttt_lact_depth}, "
                f"shift={opt.ttt_lact_shift_windows}, muon={opt.ttt_lact_use_muon}"
            )
        elif opt.ttt_adapter_type == "vittt":
            print(
                "ViT3 TTT adapter: "
                f"hidden={opt.ttt_hidden}, head_dim={opt.ttt_head_dim}, "
                f"depth={opt.ttt_vit_depth}, inner_lr={opt.ttt_inner_lr}"
            )
        elif opt.ttt_adapter_type == "vittt_lact":
            print(
                "ViT3 + LaCT window adapter: "
                f"hidden={opt.ttt_hidden}, head_dim={opt.ttt_head_dim}, "
                f"vit_depth={opt.ttt_vit_depth}, lact_depth={opt.ttt_lact_depth}, "
                f"window={opt.ttt_lact_window_size}, shift={opt.ttt_lact_shift_windows}, "
                f"inner_lr={opt.ttt_inner_lr}, scale={opt.ttt_scale}"
            )
    print(f"Observation loss: {'enabled' if opt.use_obs_loss else 'disabled'}")
    print(f"Train-time TTT inner update: {'enabled' if opt.ttt_steps > 0 else 'disabled'}")
    if opt.ttt_steps > 0:
        print(
            "Train-time TTT: "
            f"steps={opt.ttt_steps}, lr={opt.ttt_lr}, scope={opt.ttt_update_scope}, "
            f"anchor={opt.ttt_anchor_weight}, delta={opt.ttt_delta_weight}, "
            f"inner_weight_decay={opt.ttt_weight_decay}"
        )
    print(f"Outer optimizer weight decay: {opt.weight_decay}")
    print(f"Spectral response: {'learned' if opt.learn_spectral_response else 'fixed'}")
    if needs_spectral_response:
        print(f"Spectral response path: {opt.spectral_response_path or 'default'}")
    print("=" * 70)

    timestamp = time.strftime("%Y%m%d%H%M")
    run_name = f"{opt.model}_{opt.dataset}_{timestamp}"
    checkpoint_dir = join(opt.save_root, checkpoint_group, run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_psnr = 0.0

    # --- optional L1 + SSIM loss (env-gated, default off keeps L1-only behavior) ---
    _use_ssim = os.environ.get("USE_SSIM", "0") == "1"
    _ssim_w = float(os.environ.get("SSIM_W", "0.1"))
    if _use_ssim:
        print(f"SSIM loss enabled: weight={_ssim_w} (total = L1 + {_ssim_w}*(1-SSIM))")

    # --- EMA (single-model weight averaging) ---
    _use_ema = os.environ.get("USE_EMA", "1") == "1"
    _ema_decay = float(os.environ.get("EMA_DECAY", "0.999"))
    _ema = None
    if _use_ema:
        _ema = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        print(f"EMA enabled: decay={_ema_decay}")

    # --- phase-safe regularizing augmentation ---
    _aug = os.environ.get("AUG", "0") == "1"
    _aug_int = float(os.environ.get("AUG_INT", "0.25"))
    _aug_mix = float(os.environ.get("AUG_MIX", "0.3"))
    _aug_noise = float(os.environ.get("AUG_NOISE", "0.008"))
    if _aug:
        print(f"AUG enabled: intensity={_aug_int} mixup={_aug_mix} noise={_aug_noise}")

    for epoch in range(opt.start_epochs, opt.n_epochs + 1):
        model.train()
        print(f"Train_Epoch_{epoch}: lr={optimizer.param_groups[0]['lr']}")
        for iteration, batch in enumerate(train_loader, 1):
            if opt.max_train_batches is not None and iteration > opt.max_train_batches:
                break
            input_rgb = batch[0].to(device, non_blocking=True)
            ms = batch[1].to(device, non_blocking=True)
            ref = batch[2].to(device, non_blocking=True)
            if _aug:
                _B = input_rgb.shape[0]
                if _aug_int > 0:
                    _a = (1.0 - _aug_int) + _aug_int * torch.rand(_B, 1, 1, 1, device=device)
                    input_rgb = input_rgb * _a; ms = ms * _a; ref = ref * _a
                if _aug_mix > 0 and float(torch.rand(1)) < _aug_mix:
                    _perm = torch.randperm(_B, device=device)
                    _lam = float(torch.distributions.Beta(0.2, 0.2).sample())
                    input_rgb = _lam * input_rgb + (1 - _lam) * input_rgb[_perm]
                    ms = _lam * ms + (1 - _lam) * ms[_perm]
                    ref = _lam * ref + (1 - _lam) * ref[_perm]
                if _aug_noise > 0:
                    input_rgb = (input_rgb + _aug_noise * torch.randn_like(input_rgb)).clamp(0.0, 1.0)
                    ms = (ms + _aug_noise * torch.randn_like(ms)).clamp(0.0, 1.0)
            adapt_params = None
            adapt_snapshot = None
            if opt.ttt_steps > 0:
                out, adapt_params, adapt_snapshot = _train_time_ttt_forward(
                    model=model,
                    input_rgb=input_rgb,
                    ms=ms,
                    opt=opt,
                    spectral_response=spectral_response,
                )
            else:
                out = model(input_rgb, ms)
            loss_rec = loss_fn(out, ref)
            loss = loss_rec
            if _use_ssim:
                loss = loss + _ssim_w * _gaussian_ssim_loss(out, ref)
            if os.environ.get("GRAD_W"):
                _gw = float(os.environ["GRAD_W"])
                _gxo = out[:, :, :, 1:] - out[:, :, :, :-1]; _gxr = ref[:, :, :, 1:] - ref[:, :, :, :-1]
                _gyo = out[:, :, 1:, :] - out[:, :, :-1, :]; _gyr = ref[:, :, 1:, :] - ref[:, :, :-1, :]
                loss = loss + _gw * ((_gxo - _gxr).abs().mean() + (_gyo - _gyr).abs().mean())
            if os.environ.get("FFL_W"):
                _fw = float(os.environ["FFL_W"])
                _d = (torch.fft.rfft2(out, dim=(-2, -1)) - torch.fft.rfft2(ref, dim=(-2, -1))).abs()
                loss = loss + _fw * (_d * _d).mean()
            if opt.use_obs_loss:
                current_response = model.get_spectral_response() if opt.learn_spectral_response else spectral_response
                loss = loss + opt.ttt_obs_weight * observation_loss(
                    x_hat=out,
                    lr_hsi=ms,
                    hr_msi=input_rgb,
                    spectral_response=current_response,
                    scale_factor=opt.sf,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if adapt_params is not None:
                _restore_params(adapt_params, adapt_snapshot)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(os.environ.get("GRAD_CLIP", "1.0")))
            optimizer.step()
            if _ema is not None:
                with torch.no_grad():
                    _msd = model.state_dict()
                    for _k in _ema:
                        _ema[_k].mul_(_ema_decay).add_(_msd[_k].detach().float(), alpha=1.0 - _ema_decay)
            _iter_log = int(os.environ.get("ITER_LOG", "0"))
            if _iter_log > 0 and iteration % _iter_log == 0:
                print(f"  iter {iteration} loss={float(loss.detach()):.4f}", flush=True)
        scheduler.step()

        if epoch % opt.val_interval == 0 or epoch == opt.n_epochs:
            _ema_backup = None
            if _ema is not None:
                _msd = model.state_dict()
                _ema_backup = {_k: _msd[_k].detach().clone() for _k in _ema}
                for _k in _ema:
                    _msd[_k].copy_(_ema[_k].to(_msd[_k].dtype))
            model.eval()
            values = []
            for val_iteration, batch in enumerate(val_loader, 1):
                if opt.max_val_batches is not None and val_iteration > opt.max_val_batches:
                    break
                input_rgb = batch[0].to(device, non_blocking=True)
                ms = batch[1].to(device, non_blocking=True)
                ref = batch[2].to(device, non_blocking=True)
                if opt.ttt_steps > 0:
                    current_response = model.get_spectral_response().detach() if opt.learn_spectral_response else spectral_response
                    out = test_time_adapt(
                        model,
                        hr_msi=input_rgb,
                        lr_hsi=ms,
                        spectral_response=current_response,
                        scale_factor=opt.sf,
                        steps=opt.ttt_steps,
                        lr=opt.ttt_lr,
                        chunk_pixels=opt.ttt_chunk_pixels,
                        update_scope=opt.ttt_update_scope,
                        anchor_weight=opt.ttt_anchor_weight,
                        delta_weight=opt.ttt_delta_weight,
                        select_best=opt.ttt_select_best,
                        accept_obs_improve=opt.ttt_accept_obs_improve,
                    )
                else:
                    with torch.no_grad():
                        out = model(input_rgb, ms, adapter_chunk_pixels=opt.ttt_chunk_pixels).clamp(0.0, 1.0)
                ref_np = ref[0].permute(1, 2, 0).cpu().numpy()
                out_np = out[0].detach().permute(1, 2, 0).cpu().numpy()
                values.append(float(PSNR(ref_np, out_np)[0]))
            current_psnr = float(np.mean(values))
            print(f"Validation PSNR: {current_psnr:.4f}")
            improved = current_psnr > best_psnr
            if opt.no_save:
                print("Checkpoint saving disabled by --no_save")
            else:
                last_path = join(checkpoint_dir, "model_last.pth.tar")
                save_lso_checkpoint(last_path, model, epoch, opt.model, vars(opt), source_checkpoint=opt.resume_model_path)
                print(f"Last checkpoint saved to {last_path}")
                if improved:
                    path = join(checkpoint_dir, "model_best.pth.tar")
                    save_lso_checkpoint(path, model, epoch, opt.model, vars(opt), source_checkpoint=opt.resume_model_path)
                    with open(join(checkpoint_dir, "best_epoch_info.txt"), "w", encoding="utf-8") as f:
                        f.write(f"Best Model Epoch: {epoch}\n")
                        f.write(f"Best PSNR: {current_psnr:.4f}\n")
                        f.write(f"Last Updated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    print(f"Best checkpoint saved to {path}")
                if opt.save_every > 0 and epoch % opt.save_every == 0:
                    epoch_path = join(checkpoint_dir, f"model_epoch_{epoch}.pth.tar")
                    save_lso_checkpoint(epoch_path, model, epoch, opt.model, vars(opt), source_checkpoint=opt.resume_model_path)
                    print(f"Periodic checkpoint saved to {epoch_path}")
            if improved:
                best_psnr = current_psnr
            if _ema_backup is not None:
                _msd = model.state_dict()
                for _k in _ema_backup:
                    _msd[_k].copy_(_ema_backup[_k])
    print(f"Best PSNR: {best_psnr:.4f}")
    return best_psnr
