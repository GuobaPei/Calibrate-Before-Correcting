#!/usr/bin/env python
"""
Composed protocol: training of UTAL's fusion network (ThreeBranch_Net) under the
composed operator of the paper:
    I^LR = g_0.6( S_r( k_c (*) X ) ),  k_c = norm[ k_a(3.0,1.2,30deg) * k_m(7,45deg) ], 21x21.

It follows fusion_gaussian.py. Everything that belongs to UTAL's method is unchanged; only the
operator changes:

  * the "exact operator" branch no longer synthesises a Gaussian blur.  It reads the LR-HSI from
    the very same precomputed composed tensor that every other composed backbone in the paper was
    trained on (lso/tools/dataset.py with LSO_COMPLEX_DEGRAD=1 and LSO_CX_GAMMA=0.6), so
    UTAL sees byte-identical training observations to our own EDSR backbone;
  * --exact-prob sets how often that branch is drawn.  The remaining draws use UTAL's own
    randomized blur pool + spectral-response jitter, i.e. their unknown-degradation recipe;
  * UTAL's defaults are kept: batch 6, Adam lr 1e-4, lr = 1e-4 * 0.7**(ep//10), L1 loss.

Selection discipline: the last-epoch checkpoint is the released one (same as the Gaussian run).
--val-h5 only *records* a composed validation PSNR every --val-every epochs; it never selects.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import interpolate

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UAL = os.environ.get("UTAL_DIR", os.path.join(TOP, "third_party", "UAL", "meta-al-UTAL"))
REPO = os.path.join(TOP, "lso")
CX_CACHE = os.environ.get("LSO_LRHSI_CACHE_DIR", os.path.join(TOP, "runs", "cx_cache"))

# The composed generator lives in tools/dataset.py and is switched on by env, so it must be set
# before DatasetFromHdf5 is constructed.  These three lines ARE the composed protocol.
os.environ["LSO_REGENERATE_LRHSI"] = "1"
os.environ["LSO_COMPLEX_DEGRAD"] = "1"
os.environ["LSO_CX_GAMMA"] = "0.6"
os.environ["LSO_LRHSI_CACHE_DIR"] = CX_CACHE
os.environ["LSO_INNER_CROP"] = "0"

sys.path.insert(0, REPO)
from tools.dataset import DatasetFromHdf5  # noqa: E402

sys.path.insert(0, UAL)
from ThreeBranch_3 import ThreeBranch_Net  # noqa: E402
from Spa_downs import Spa_Downs  # noqa: E402

_CWD = os.getcwd()


def _abs(a):
    """The script moves into UTAL's folder (Spa_downs reads f_set.mat by a relative path), so
    paths given on the command line are resolved against the folder it was started from."""
    for k in ("train_h5", "val_h5", "response", "out", "fusion_ckpt", "meta_ckpt", "csv"):
        if getattr(a, k, None):
            setattr(a, k, os.path.join(_CWD, getattr(a, k)))


os.chdir(UAL)

WS_THEIRS = [[7, 1 / 2], [8, 3], [9, 2], [13, 4], [15, 1.5]]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def band_psnr(ref, pred):
    """Paper convention: per-band 10log10(1/MSE) on [0,1], mean over bands, mean over images."""
    mse = ((ref - pred.clamp(0, 1)) ** 2).mean(dim=(2, 3)).clamp_min(1e-12)
    return float((10 * torch.log10(1.0 / mse)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-h5", required=True)
    ap.add_argument("--val-h5", default=None)
    ap.add_argument("--ds-cfg", required=True, help="dataset_type for DatasetFromHdf5, e.g. cave_x8")
    ap.add_argument("--response", default=os.path.join(UAL, "P_N_V2.mat"))  # UTAL's RGB response
    ap.add_argument("--sf", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--exact-prob", type=float, required=True)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20260726)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _abs(a)

    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    dev = torch.device("cuda:0")
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    script_sha = sha256_file(os.path.abspath(__file__))
    response_sha = sha256_file(a.response)

    import scipy.io as sio
    P_np = np.asarray(sio.loadmat(a.response)["P"], dtype=np.float32)
    if P_np.shape == (31, 3):
        P_np = P_np.T
    if P_np.shape != (3, 31):
        raise ValueError(f"response P must be (31,3) or (3,31), got {P_np.shape}")
    P = torch.from_numpy(P_np).float().to(dev)

    # --- composed training observations, straight from the paper's own generator ---
    ds = DatasetFromHdf5(a.train_h5, a.ds_cfg)
    GT_all, RGB_all, LR_all = ds.GT, ds.RGB, ds.LRHSI
    assert ds.ds_factor == a.sf, f"ds_factor {ds.ds_factor} != sf {a.sf}"
    N = GT_all.shape[0]
    assert RGB_all.shape[0] == N and RGB_all.shape[1] == 3
    assert LR_all.shape == (N, GT_all.shape[1],
                            GT_all.shape[-2] // a.sf, GT_all.shape[-1] // a.sf), \
        f"composed LR shape {tuple(LR_all.shape)} unexpected"
    del ds

    val = None
    if a.val_h5:
        dsv = DatasetFromHdf5(a.val_h5, a.ds_cfg)
        val = (dsv.GT, dsv.RGB, dsv.LRHSI)
        del dsv

    print(
        f"[cx-stage2] train={tuple(GT_all.shape)} composed_lr={tuple(LR_all.shape)} "
        f"sf={a.sf} epochs={a.epochs} batch={a.batch} exact_prob={a.exact_prob} "
        f"seed={a.seed} script_sha={script_sha} response_sha={response_sha}",
        flush=True,
    )
    print(f"[cx-stage2] official_ws={WS_THEIRS} composed_branch=cached_LSO_COMPLEX_DEGRAD_gamma0.6",
          flush=True)

    model = ThreeBranch_Net().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    L1 = nn.L1Loss()
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[cx-stage2] ThreeBranch_Net params={nparam}", flush=True)

    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(N)
        tot, nb, n_exact, t0 = 0.0, 0, 0, time.time()
        for i in range(0, N, a.batch):
            ids = perm[i:i + a.batch]
            GT = GT_all[ids].to(dev)
            if GT.shape[0] < 2:
                continue
            B, C, H, W = GT.shape
            if float(torch.rand(1)) < a.exact_prob:
                # the composed operator, byte-identical to the published composed benchmark
                LR = LR_all[ids].to(dev)
                MSI = RGB_all[ids].to(dev)
                n_exact += 1
            else:
                # UTAL's own randomized-degradation recipe
                ws = WS_THEIRS[np.random.randint(0, len(WS_THEIRS))]
                ks = int(np.random.randint(0, 10))
                down = Spa_Downs(C, a.sf, kernel_type=ks,
                                 kernel_width=ws[0], sigma=ws[1], preserve_size=True).to(dev)
                LR = down(GT)
                if float(torch.rand(1)) > 0.3:
                    rd = 1e-4 * float(torch.randint(50, 80, [1]))
                    P_re = ((P + rd) / (P.sum(1).unsqueeze(1) + rd * C)).unsqueeze(0)
                    MSI = torch.matmul(P_re, GT.reshape(B, C, H * W)).reshape(B, 3, H, W)
                else:
                    MSI = RGB_all[ids].to(dev)
            UP = interpolate(LR, (H, W), mode="bilinear", align_corners=False)
            out = model(MSI, torch.cat((UP, MSI), 1), UP)
            loss = L1(out, GT)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1

        # Official schedule: every ten epochs, lr = base_lr * 0.7**n (n starts at zero).
        if ep % 10 == 0:
            for group in opt.param_groups:
                group["lr"] = a.lr * (0.7 ** (ep // 10))

        vmsg = ""
        if val is not None and ((ep + 1) % a.val_every == 0 or ep + 1 == a.epochs):
            model.eval()
            ps, vb = [], 16
            with torch.no_grad():
                for j in range(0, val[0].shape[0], vb):
                    g = val[0][j:j + vb].to(dev)
                    msi = val[1][j:j + vb].to(dev)
                    lr_v = val[2][j:j + vb].to(dev)
                    up = interpolate(lr_v, g.shape[-2:], mode="bilinear", align_corners=False)
                    o = model(msi, torch.cat((up, msi), 1), up)
                    ps.append(band_psnr(g, o))
            vmsg = f" val_psnr={float(np.mean(ps)):.4f}"
            model.train()

        print(
            f"[cx-stage2] epoch {ep+1}/{a.epochs} L1={tot/max(nb,1):.5f} "
            f"exact_frac={n_exact/max(nb,1):.3f} lr={opt.param_groups[0]['lr']:.3e} "
            f"{time.time()-t0:.0f}s{vmsg}",
            flush=True,
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "epoch": ep + 1,
                "sf": a.sf,
                "batch": a.batch,
                "seed": a.seed,
                "protocol": "composed",
                "composed_gamma": 0.6,
                "composed_psf": "anisotropic(3.0,1.2,30deg)*motion(7,45deg), 21x21",
                "exact_prob": a.exact_prob,
                "ws_pool": WS_THEIRS,
                "nominal_rgb_source": "train_h5/RGB",
                "response": a.response,
                "response_sha256": response_sha,
                "train_h5": a.train_h5,
                "train_h5_size": os.path.getsize(a.train_h5),
                "ds_cfg": a.ds_cfg,
                "script_sha256": script_sha,
                "official_lr_decay": True,
                "last_val_psnr": vmsg.strip() or None,
            },
            os.path.join(a.out, "utal_fusion_last.pth"),
        )
    print("[cx-stage2] done ->", os.path.join(a.out, "utal_fusion_last.pth"), flush=True)


if __name__ == "__main__":
    main()
