#!/usr/bin/env python
"""
Supplied-Gaussian protocol: training of UTAL's fusion network (ThreeBranch_Net).

UTAL's own recipe is kept, so its robustness to unknown degradations is intact:
  * its randomized-degradation training (random blur from its kernel pool, perturbed spectral
    response);
  * the protocol's Gaussian (width sf/2, the evaluation operator) is drawn for one batch in six;
  * the nominal spectral branch uses the stored training RGB, so training and test share one
    spectral response, while the official jitter branch stays around it;
  * the official batch size and the 0.7 learning-rate decay every 10 epochs.

Only the training split, its patch size and the scale factor change. The 300 epochs match the
HR-pixel exposure of the official run (within about 2%) despite our smaller patches.

Writes the checkpoint and a loss log; eval_gaussian.py scores it.
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import h5py
from torch.nn.functional import interpolate

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UAL = os.environ.get("UTAL_DIR", os.path.join(TOP, "third_party", "UAL", "meta-al-UTAL"))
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

# their pool, plus our exact evaluation operator as the last entry
WS_THEIRS = [[7, 1 / 2], [8, 3], [9, 2], [13, 4], [15, 1.5]]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_operator_for_sf(sf):
    """Match the evaluator's OpenCV Gaussian for either supported scale.

    The evaluator uses sigma=sf/2 and a radius of ceil(3*sigma). Spa_Downs divides
    its coordinate grid by two, hence the corresponding sigma here is sf/4.
    """
    evaluator_sigma = 0.5 * sf
    kernel_width = 2 * int(np.ceil(3.0 * evaluator_sigma)) + 1
    return {
        "kernel_type": 2,
        "kernel_width": kernel_width,
        "sigma": 0.25 * sf,
        "evaluator_sigma": evaluator_sigma,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-h5", required=True)
    ap.add_argument("--response", default=os.path.join(UAL, "P_N_V2.mat"))  # UTAL's RGB response
    ap.add_argument("--sf", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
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
    P = torch.from_numpy(P_np).float().to(dev)  # (3, bands)

    with h5py.File(a.train_h5, "r") as h:
        GT_all = torch.from_numpy(np.asarray(h["GT"], dtype=np.float32))
        RGB_all = torch.from_numpy(np.asarray(h["RGB"], dtype=np.float32))
    N = GT_all.shape[0]
    if RGB_all.shape[0] != N or RGB_all.shape[1] != 3:
        raise ValueError(f"stored RGB has incompatible shape {tuple(RGB_all.shape)}")
    print(
        f"[stage2-full] train={tuple(GT_all.shape)} rgb={tuple(RGB_all.shape)} "
        f"sf={a.sf} epochs={a.epochs} batch={a.batch} seed={a.seed} "
        f"script_sha={script_sha} response_sha={response_sha}",
        flush=True,
    )

    ws_pool = list(WS_THEIRS)
    # Spa_Downs divides its kernel coordinates by two. We sample the exact branch explicitly;
    # merely adding a WS entry would use it only when the independently sampled kernel_type
    # happened to be 2.
    exact_operator = exact_operator_for_sf(a.sf)
    exact_probability = 1.0 / 6.0
    print(
        f"[stage2-full] official_ws={ws_pool} protocol_exact={exact_operator} "
        f"p_exact={exact_probability:.6f}",
        flush=True,
    )

    model = ThreeBranch_Net().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    L1 = nn.L1Loss()

    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(N)
        tot, nb, t0 = 0.0, 0, time.time()
        for i in range(0, N, a.batch):
            ids = perm[i:i + a.batch]
            GT = GT_all[ids].to(dev)
            if GT.shape[0] < 2:
                continue
            if float(torch.rand(1)) < exact_probability:
                ws = [exact_operator["kernel_width"], exact_operator["sigma"]]
                ks = exact_operator["kernel_type"]
            else:
                ws = ws_pool[np.random.randint(0, len(ws_pool))]
                ks = int(np.random.randint(0, 10))
            down = Spa_Downs(GT.shape[1], a.sf, kernel_type=ks,
                             kernel_width=ws[0], sigma=ws[1], preserve_size=True).to(dev)
            # their spectral-response jitter
            use_jitter = float(torch.rand(1)) > 0.3
            if use_jitter:
                rd = 1e-4 * float(torch.randint(50, 80, [1]))
                P_re = ((P + rd) / (P.sum(1).unsqueeze(1) + rd * GT.shape[1])).unsqueeze(0)

            LR = down(GT)
            B, C, H, W = GT.shape
            if use_jitter:
                MSI = torch.matmul(P_re, GT.reshape(B, C, H * W)).reshape(B, 3, H, W)
            else:
                # Exact nominal observation from the training split; this branch cannot leak test
                # data and avoids a mismatched synthetic SRF.
                MSI = RGB_all[ids].to(dev)
            UP = interpolate(LR, (H, W), mode="bilinear", align_corners=False)

            out = model(MSI, torch.cat((UP, MSI), 1), UP)
            loss = L1(out, GT)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        # Official schedule: every ten epochs, lr = base_lr * 0.7**n (n starts at zero).
        if ep % 10 == 0:
            decay_index = ep // 10
            lr_now = a.lr * (0.7 ** decay_index)
            for group in opt.param_groups:
                group["lr"] = lr_now
        print(
            f"[stage2-full] epoch {ep+1}/{a.epochs} L1={tot/max(nb,1):.5f} "
            f"lr={opt.param_groups[0]['lr']:.3e} {time.time()-t0:.0f}s",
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
                "ws_pool": ws_pool,
                "protocol_exact_operator": exact_operator,
                "protocol_exact_probability": exact_probability,
                "nominal_rgb_source": "train_h5/RGB",
                "response": a.response,
                "response_sha256": response_sha,
                "train_h5": a.train_h5,
                "train_h5_size": os.path.getsize(a.train_h5),
                "script_sha256": script_sha,
                "official_lr_decay": True,
            },
            os.path.join(a.out, "utal_fusion_last.pth"),
        )
    print("[stage2-full] done ->", os.path.join(a.out, "utal_fusion_last.pth"), flush=True)


if __name__ == "__main__":
    main()
