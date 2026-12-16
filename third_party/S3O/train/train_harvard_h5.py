"""
S3O training on our LSO Harvard-x4 HDF5 fusion data (GT / HSI_up / RGB / LRHSI).

Harvard x4 (sf=4); LRHSI 16x16 -> 64x64 patches.
Degradation is IDENTICAL to train_cave_h5.py: the LSO gaussian-regenerated LR is
baked into the (with_up) h5 (HSI_up / LRHSI fields) and fed straight to the model
-- no in-code or on-the-fly downsample, no env var. Only the data path, the
HarvardModel class, the ERGAS scale factor and NaN mitigation differ.

NaN mitigation (S3O rho/sel_ratio enhancement can spike grads): per-step
torch.nn.utils.clip_grad_norm_(--grad_clip, default 1.0) between backward() and
step(), plus a lower default --sel_max 0.05 (vs 0.10 for cave). Set --grad_clip 0
to disable clipping.
"""
import os
import sys
import time
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import MultiStepLR
import torch.utils.data as tud

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.CAVE_H5_Dataset import CaveH5Dataset
from models.s3o_models import S3OHarvardModel
from utils.metrics import cal_psnr, compute_sam, compute_ergas, compute_ssim

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def set_enhancement_ratio(model, ratio):
    for m in model.modules():
        if hasattr(m, 'sel_ratio'):
            m.sel_ratio = ratio


@torch.no_grad()
def evaluate(model, loader, device, max_imgs=None):
    model.eval()
    psnr = ssim = sam = ergas = 0.0
    k = 0
    for up_LR, RGB, GT in loader:
        up_LR, RGB, GT = up_LR.to(device), RGB.to(device), GT.to(device)
        out = model(None, up_LR, RGB)
        out = out.clamp(0.0, 1.0)
        GTc = GT.clamp(0.0, 1.0)
        for b in range(out.shape[0]):
            p = out[b].cpu().numpy().transpose(1, 2, 0)
            g = GTc[b].cpu().numpy().transpose(1, 2, 0)
            psnr += cal_psnr(p, g)
            ssim += compute_ssim(p, g)
            sam += compute_sam(p, g)
            ergas += compute_ergas(p, g, 4)
            k += 1
            if max_imgs is not None and k >= max_imgs:
                return psnr / k, ssim / k, sam / k, ergas / k
    return psnr / k, ssim / k, sam / k, ergas / k


def build_param_groups(model):
    ssm_keys = ('logA_s', 'B_s', 'C_s', 'D_s', 'log_dt_s', 'logA_c', 'B_c', 'C_c', 'D_c', 'log_dt_c')
    proj_keys = ('in_proj', 'out_proj', 'gate_proj', 'mix_row')
    norm_keys = ('norm', 'bn')
    no_decay, ssm_p, proj_p, enh_p, def_p = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith('.bias') or any(k in n.lower() for k in norm_keys):
            no_decay.append(p)
        elif any(k in n for k in ssm_keys):
            ssm_p.append(p)
        elif 'enhance' in n:
            enh_p.append(p)
        elif any(k in n for k in proj_keys):
            proj_p.append(p)
        else:
            def_p.append(p)
    groups = []
    if ssm_p:  groups.append({'params': ssm_p,  'weight_decay': 1e-3})
    if enh_p:  groups.append({'params': enh_p,  'weight_decay': 5e-4})
    if proj_p: groups.append({'params': proj_p, 'weight_decay': 5e-4})
    if def_p:  groups.append({'params': def_p,  'weight_decay': 1e-4})
    if no_decay: groups.append({'params': no_decay, 'weight_decay': 0.0})
    return groups


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    print(f"[env] device={device} cuda_avail={torch.cuda.is_available()} "
          f"visible={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    # Infer patch size H=W from the train h5.
    train_set = CaveH5Dataset(args.train_h5)
    H = train_set.GT.shape[-2]; W = train_set.GT.shape[-1]
    print(f"[data] train N={len(train_set)} patch={H}x{W} bands={train_set.GT.shape[1]}", flush=True)

    eval_path = args.val_h5 if args.eval_on == 'val' else args.test_h5
    eval_set = CaveH5Dataset(eval_path)
    print(f"[data] eval({args.eval_on}) N={len(eval_set)} size={eval_set.GT.shape[-2]}x{eval_set.GT.shape[-1]}", flush=True)

    train_loader = tud.DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                 num_workers=args.workers, drop_last=True, pin_memory=True)
    eval_loader = tud.DataLoader(eval_set, batch_size=1, shuffle=False, num_workers=1)

    # Model built at the TRAIN patch resolution (Block SSM scans are sized by H,W).
    model = S3OHarvardModel(n_layers=args.n_layers, n_hidden=64, mlp_ratio=1, out_dim=31, H=H, W=W, spec_dim=16).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] S3OHarvardModel params={n_params/1e6:.4f}M ({n_params})", flush=True)

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(build_param_groups(model), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)

    warmup = int(args.epochs * args.sel_warmup)
    ramp = int(args.epochs * args.sel_ramp)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    best = 0.0
    git = 0  # global iter
    for epoch in range(args.epochs):
        model.train()
        if epoch < warmup:
            rho = 0.0
        elif epoch < warmup + ramp:
            rho = args.sel_max * (epoch - warmup) / max(1, ramp)
        else:
            rho = args.sel_max
        set_enhancement_ratio(model, rho)

        run = 0.0; nit = 0; t0 = time.time()
        for up_LR, RGB, GT in train_loader:
            up_LR, RGB, GT = up_LR.to(device, non_blocking=True), RGB.to(device, non_blocking=True), GT.to(device, non_blocking=True)
            out = model(None, up_LR, RGB)
            loss = criterion(out, GT)
            loss_val = loss.detach().item()
            if torch.isfinite(loss):
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip if (args.grad_clip and args.grad_clip > 0) else 1.0)
                optimizer.step()
                del out, loss
            else:
                optimizer.zero_grad()
                print(f"  [nan-skip] e{epoch+1} it{git} non-finite loss, skipped step", flush=True)
                # NaN path never calls backward(): free the live autograd graph so the
                # next forward's SSM cumprod does not OOM (root cause of the ~ep100 crash).
                del out, loss
                torch.cuda.empty_cache()
            run += loss_val; nit += 1; git += 1
            if git % args.log_every == 0:
                print(f"  e{epoch+1} it{git} loss={loss_val:.6f} rho={rho:.3f}", flush=True)
            if args.max_iters and git >= args.max_iters and epoch >= args.min_epochs - 1:
                break
        avg = run / max(1, nit)
        psnr, ssim, sam, ergas = evaluate(model, eval_loader, device, max_imgs=args.eval_imgs)
        dt = time.time() - t0
        print(f"[epoch {epoch+1}/{args.epochs}] loss={avg:.6f} | "
              f"PSNR={psnr:.4f} SSIM={ssim:.4f} SAM={sam:.4f} ERGAS={ergas:.4f} | "
              f"rho={rho:.3f} lr={optimizer.param_groups[0]['lr']:.6f} | {dt:.1f}s", flush=True)
        if (epoch + 1) % 25 == 0 or (epoch + 1) == args.epochs:
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, f'model_e{epoch+1:03d}.pth'))
        if psnr > best:
            best = psnr
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, 'best.pth'))
        scheduler.step()
        if args.max_iters and git >= args.max_iters and epoch >= args.min_epochs - 1:
            print(f"[stop] reached max_iters={args.max_iters}", flush=True)
            break

    print(f"[done] best PSNR={best:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_h5', required=True)
    ap.add_argument('--val_h5', required=True)
    ap.add_argument('--test_h5', required=True)
    ap.add_argument('--eval_on', choices=['val', 'test'], default='val')
    ap.add_argument('--ckpt_dir', default='./experiments/S3O_Harvard_h5_x4/checkpoint')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--min_epochs', type=int, default=1)
    ap.add_argument('--max_iters', type=int, default=0, help='0 = full epochs')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--milestones', type=int, nargs='+', default=[200, 400, 600, 800])
    ap.add_argument('--gamma', type=float, default=0.9)
    ap.add_argument('--seed', type=int, default=24)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sel_warmup', type=float, default=0.10)
    ap.add_argument('--sel_ramp', type=float, default=0.20)
    ap.add_argument('--sel_max', type=float, default=0.05)
    ap.add_argument('--n_layers', type=int, default=1, help='S3OHarvardModel encoder blocks')
    ap.add_argument('--grad_clip', type=float, default=1.0, help='max grad-norm (0=off) -- NaN mitigation for rho enhancement')
    ap.add_argument('--log_every', type=int, default=25)
    ap.add_argument('--eval_imgs', type=int, default=0, help='0 = all eval imgs')
    args = ap.parse_args()
    if args.max_iters == 0: args.max_iters = None
    if args.eval_imgs == 0: args.eval_imgs = None
    main(args)
