#!/usr/bin/env python
"""
Supplied-Gaussian protocol: UTAL's adaptor meta-training.

This follows meta-al-UTAL/MeatTrain_Adaptor.py:
  * the fusion network is frozen;
  * K and P receive the two-step state-restore operator update;
  * the adaptor first receives the observation-loss inner update;
  * its pre-inner state is then restored and updated with the supervised GT outer loss;
  * the official 10-epoch learning-rate decay, random blur pool and response jitter are kept;
  * the nominal spectral branch uses the stored training RGB, so no test GT is used to fit a
    spectral response.

Only the data (the benchmark's training split) and the scale factor change. The 200 epochs
exceed UTAL's official 100-epoch meta-training budget.
"""
import argparse
import hashlib
import os
import sys
import time

import h5py
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.nn.functional import interpolate

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UAL = os.environ.get("UTAL_DIR", os.path.join(TOP, "third_party", "UAL", "meta-al-UTAL"))
sys.path.insert(0, UAL)
from ThreeBranch_3 import ThreeBranch_Net  # noqa: E402
from Spa_downs import Spa_Downs  # noqa: E402
from function import FineNet_SelfAtt_InputK_P_V2, L_Dspec  # noqa: E402
from downsampler import get_kernel  # noqa: E402
_CWD = os.getcwd()


def _abs(a):
    """The script moves into UTAL's folder (Spa_downs reads f_set.mat by a relative path), so
    paths given on the command line are resolved against the folder it was started from."""
    for k in ("train_h5", "val_h5", "response", "out", "fusion_ckpt", "meta_ckpt", "csv"):
        if getattr(a, k, None):
            setattr(a, k, os.path.join(_CWD, getattr(a, k)))


os.chdir(UAL)

WS_POOL = [[7, 1 / 2], [8, 3], [9, 2], [13, 4], [15, 1.5]]
KS = 32
EXACT_PROBABILITY = 1.0 / 6.0


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_operator_for_sf(sf):
    """Return the Spa_Downs parameters matching the evaluator's Gaussian."""
    evaluator_sigma = 0.5 * sf
    kernel_width = 2 * int(np.ceil(3.0 * evaluator_sigma)) + 1
    return {
        "kernel_type": 2,
        "kernel_width": kernel_width,
        "sigma": 0.25 * sf,
        "evaluator_sigma": evaluator_sigma,
    }


def build_downs(sf, dev):
    """Their learnable spatial downsampler: a KS x KS conv, gaussian-initialised, stride sf."""
    k = torch.rand(1, 1, KS, KS)
    k[0, 0] = torch.from_numpy(get_kernel(sf, "gauss", 0, KS, sigma=3))
    conv = nn.Conv2d(1, 1, KS, sf, bias=True)
    conv.weight = nn.Parameter(k)
    return nn.Sequential(nn.ReplicationPad2d(int((KS - sf) / 2.0)), conv).to(dev)


def apply_downs(downs, x, sf):
    """Their `Apply(dow, 1)`: run the 1-channel downsampler band by band.

    The output size is computed in closed form; calling the module twice (once just to read a
    shape) would build a second autograd graph and break the meta step's double backward.
    """
    B, C, H, W = x.shape
    pad = int((KS - sf) / 2.0)
    ho = (H + 2 * pad - KS) // sf + 1
    wo = (W + 2 * pad - KS) // sf + 1
    return downs(x.reshape(B * C, 1, H, W)).reshape(B, C, ho, wo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion-ckpt", required=True)
    ap.add_argument("--train-h5", required=True)
    ap.add_argument("--response", default=os.path.join(UAL, "P_N_V2.mat"))  # UTAL's RGB response
    ap.add_argument("--sf", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-da", type=float, default=1e-4)
    ap.add_argument("--lr-dc", type=float, default=1e-4)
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
    fusion_sha = sha256_file(a.fusion_ckpt)

    P_np = np.asarray(sio.loadmat(a.response)["P"], dtype=np.float32)
    if P_np.shape == (31, 3):
        P_np = P_np.T
    if P_np.shape != (3, 31):
        raise ValueError(f"response P must be (31,3) or (3,31), got {P_np.shape}")
    P_ob = torch.from_numpy(P_np).float().to(dev)  # (3,31)

    fusion = ThreeBranch_Net().to(dev)
    blob = torch.load(a.fusion_ckpt, map_location=dev, weights_only=False)
    fusion.load_state_dict(blob.get("model_state_dict", blob), strict=True)  # also a released file
    fusion.eval()
    for p in fusion.parameters():
        p.requires_grad_(False)

    adaptor = FineNet_SelfAtt_InputK_P_V2().to(dev)
    downs = build_downs(a.sf, dev)
    down_spc = L_Dspec(31, 3, P_ob.clone()).to(dev)

    opt_a = torch.optim.Adam(adaptor.parameters(), lr=a.lr, weight_decay=1e-5)
    opt_d = torch.optim.Adam(downs.parameters(), lr=a.lr_da, weight_decay=1e-5)
    opt_s = torch.optim.Adam(down_spc.parameters(), lr=a.lr_dc, weight_decay=1e-5)
    L1 = nn.L1Loss()

    with h5py.File(a.train_h5, "r") as h:
        GT_all = torch.from_numpy(np.asarray(h["GT"], dtype=np.float32))
        RGB_all = torch.from_numpy(np.asarray(h["RGB"], dtype=np.float32))
    N = GT_all.shape[0]
    if RGB_all.shape[0] != N or RGB_all.shape[1] != 3:
        raise ValueError(f"stored RGB has incompatible shape {tuple(RGB_all.shape)}")
    print(
        f"[2b-full] patches={N} fusion=FROZEN epochs={a.epochs} batch={a.batch} "
        f"seed={a.seed} official_outer_gt=yes script_sha={script_sha} "
        f"fusion_sha={fusion_sha} response_sha={response_sha}",
        flush=True,
    )
    exact_operator = exact_operator_for_sf(a.sf)
    print(
        f"[2b-full] official_ws={WS_POOL} protocol_exact={exact_operator} "
        f"p_exact={EXACT_PROBABILITY:.6f}",
        flush=True,
    )

    for ep in range(a.epochs):
        total_gt, total_obs, nb, t0 = 0.0, 0.0, 0, time.time()
        perm = torch.randperm(N)
        for i in range(0, N, a.batch):
            ids = perm[i:i + a.batch]
            GT = GT_all[ids].to(dev)
            if GT.shape[0] < 2:
                continue
            B, C, H, W = GT.shape
            if float(torch.rand(1)) < EXACT_PROBABILITY:
                ws = [exact_operator["kernel_width"], exact_operator["sigma"]]
                kernel_type = exact_operator["kernel_type"]
            else:
                ws = WS_POOL[np.random.randint(0, len(WS_POOL))]
                kernel_type = int(np.random.randint(2, 9))
            spa = Spa_Downs(C, a.sf, kernel_type=kernel_type,
                            kernel_width=ws[0], sigma=ws[1], preserve_size=True).to(dev)
            use_jitter = float(torch.rand(1)) > 0.3
            if use_jitter:
                rd = 1e-4 * float(torch.randint(50, 80, [1]))
                P_re = ((P_ob + rd) / (P_ob.sum(1).unsqueeze(1) + rd * C)).unsqueeze(0)

            # detach the synthesised observations: `spa` carries parameters, so leaving the graph
            # attached makes the meta step's second backward re-enter it (their code detaches too)
            with torch.no_grad():
                LR = spa(GT).detach()
                if use_jitter:
                    MSI = torch.matmul(P_re, GT.reshape(B, C, H * W)).reshape(B, 3, H, W).detach()
                else:
                    MSI = RGB_all[ids].to(dev)
            UP = interpolate(LR, (H, W), mode="bilinear", align_corners=False)
            with torch.no_grad():
                out0 = fusion(MSI, torch.cat((UP, MSI), 1), UP).clamp(0, 1)

            # UTAL extracts K/P before the operator meta update and treats them as constants
            # for the adaptor's inner and outer steps.
            K = downs[1].weight.detach()[0].unsqueeze(0).repeat(B, 1, 1, 1)          # (B,1,KS,KS)
            Pm = down_spc.P.detach().permute(1, 0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)

            # --- operator inner/outer update (official lines 130--160) ---
            state_d = {k: v.detach().clone() for k, v in downs.state_dict().items()}
            state_s = {k: v.detach().clone() for k, v in down_spc.state_dict().items()}

            opt_d.zero_grad(); opt_s.zero_grad()
            loss_kp_inner = (
                L1(apply_downs(downs, out0.detach(), a.sf), LR)
                + L1(down_spc(out0.detach()), MSI)
            )
            loss_kp_inner.backward()
            opt_d.step(); opt_s.step()

            opt_d.zero_grad(); opt_s.zero_grad()
            loss_kp_outer = (
                L1(apply_downs(downs, out0.detach(), a.sf), LR)
                + L1(down_spc(out0.detach()), MSI)
            )
            loss_kp_outer.backward()
            downs.load_state_dict(state_d)
            down_spc.load_state_dict(state_s)
            opt_d.step(); opt_s.step()

            # --- adaptor observation-loss inner update (official lines 162--179) ---
            state_a = {k: v.detach().clone() for k, v in adaptor.state_dict().items()}
            out_inner = adaptor(out0, K, Pm)
            loss_obs = (
                L1(apply_downs(downs, out_inner, a.sf), LR)
                + 2.0 * L1(down_spc(out_inner), MSI)
            )
            opt_a.zero_grad(); opt_d.zero_grad(); opt_s.zero_grad()
            loss_obs.backward()
            opt_a.step(); opt_d.step(); opt_s.step()

            # --- supervised GT outer update from the restored pre-inner state ---
            # This is the defining meta-training step in official lines 181--194.
            out_inner = out_inner.detach()
            opt_a.zero_grad(); opt_d.zero_grad(); opt_s.zero_grad()
            out_outer = adaptor(out_inner, K, Pm)
            loss_gt = L1(out_outer, GT)
            loss_gt.backward()
            adaptor.load_state_dict(state_a)
            opt_a.step()
            # K/P are detached in this outer loss; these two calls are deliberate no-ops,
            # matching the official optimizer schedule.
            opt_d.step(); opt_s.step()

            total_gt += float(loss_gt.detach())
            total_obs += float(loss_obs.detach())
            nb += 1

        # Official schedule: after each 10-epoch block, lr = base_lr * 0.5**n.
        if ep % 10 == 9:
            decay_index = ep // 10
            lr_now = a.lr * (0.5 ** decay_index)
            for group in opt_a.param_groups:
                group["lr"] = lr_now

        print(
            f"[2b-full] epoch {ep+1}/{a.epochs} "
            f"gt-outer={total_gt/max(nb,1):.5f} obs-inner={total_obs/max(nb,1):.5f} "
            f"lr={opt_a.param_groups[0]['lr']:.3e} {time.time()-t0:.0f}s",
            flush=True,
        )
        torch.save(
            {
                "adaptor": adaptor.state_dict(),
                "downs": downs.state_dict(),
                "down_spc": down_spc.state_dict(),
                "epoch": ep + 1,
                "sf": a.sf,
                "batch": a.batch,
                "seed": a.seed,
                "official_outer_gt": True,
                "protocol_exact_operator": exact_operator,
                "protocol_exact_probability": EXACT_PROBABILITY,
                "fusion_ckpt": a.fusion_ckpt,
                "fusion_sha256": fusion_sha,
                "response": a.response,
                "response_sha256": response_sha,
                "train_h5": a.train_h5,
                "train_h5_size": os.path.getsize(a.train_h5),
                "script_sha256": script_sha,
            },
            os.path.join(a.out, "utal_meta_adaptor_full.pth"),
        )
    print("[2b-full] done ->", os.path.join(a.out, "utal_meta_adaptor_full.pth"), flush=True)


if __name__ == "__main__":
    main()
