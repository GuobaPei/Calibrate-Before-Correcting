#!/usr/bin/env python
"""
Composed protocol: UTAL's adaptor meta-training on linearized observations.

The composed capture is y = (D x)**0.6, while UTAL's spatial operator (a replication-padded,
strided convolution) is affine and cannot represent the power law. Our method linearizes the
capture before it corrects, z = y**(1/gamma_hat), with gamma_hat chosen by consistency with the
MSI. UTAL's fidelity term gets the same z (pass the same --gamma-hat, 0.6 on all four
benchmarks), and its adaptor is meta-trained here on those linearized observations. The frozen
fusion network keeps its raw input y.

Everything else follows meta-al-UTAL/MeatTrain_Adaptor.py: the frozen fusion network, the
two-step state-restore update of K and P, the observation-loss inner step with weight 2 on the
MSI term, the supervised GT outer step from the restored pre-inner state, the 10-epoch
learning-rate halving, batch 16, lr 5e-5.
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.nn.functional import interpolate

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UAL = os.environ.get("UTAL_DIR", os.path.join(TOP, "third_party", "UAL", "meta-al-UTAL"))
REPO = os.path.join(TOP, "lso")
CX_CACHE = os.environ.get("LSO_LRHSI_CACHE_DIR", os.path.join(TOP, "runs", "cx_cache"))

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


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_downs(sf, dev):
    """Their learnable spatial downsampler: a KS x KS conv, gaussian-initialised, stride sf."""
    k = torch.rand(1, 1, KS, KS)
    k[0, 0] = torch.from_numpy(get_kernel(sf, "gauss", 0, KS, sigma=3))
    conv = nn.Conv2d(1, 1, KS, sf, bias=True)
    conv.weight = nn.Parameter(k)
    return nn.Sequential(nn.ReplicationPad2d(int((KS - sf) / 2.0)), conv).to(dev)


def apply_downs(downs, x, sf):
    B, C, H, W = x.shape
    pad = int((KS - sf) / 2.0)
    ho = (H + 2 * pad - KS) // sf + 1
    wo = (W + 2 * pad - KS) // sf + 1
    return downs(x.reshape(B * C, 1, H, W)).reshape(B, C, ho, wo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion-ckpt", required=True)
    ap.add_argument("--train-h5", required=True)
    ap.add_argument("--ds-cfg", required=True)
    ap.add_argument("--response", default=os.path.join(UAL, "P_N_V2.mat"))  # UTAL's RGB response
    ap.add_argument("--sf", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-da", type=float, default=1e-4)
    ap.add_argument("--lr-dc", type=float, default=1e-4)
    ap.add_argument("--exact-prob", type=float, required=True)
    ap.add_argument("--gamma-hat", type=float, required=True,
                    help="linearization exponent, z = y**(1/gamma_hat): the value our MSI-consistency "
                         "selection returns for this benchmark (0.60)")
    ap.add_argument("--seed", type=int, default=20260726)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _abs(a)

    assert 0.05 < a.gamma_hat <= 1.0, f"implausible gamma_hat {a.gamma_hat}"
    inv_g = 1.0 / a.gamma_hat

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
    P_ob = torch.from_numpy(P_np).float().to(dev)

    fusion_blob = torch.load(a.fusion_ckpt, map_location=dev, weights_only=False)
    if "model_state_dict" not in fusion_blob:  # a released file holds only the state dict
        fusion_blob = {"model_state_dict": fusion_blob, "protocol": "composed"}
    assert fusion_blob.get("protocol") == "composed", "fusion ckpt is not a composed-protocol run"
    fusion = ThreeBranch_Net().to(dev)
    fusion.load_state_dict(fusion_blob["model_state_dict"], strict=True)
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

    ds = DatasetFromHdf5(a.train_h5, a.ds_cfg)
    GT_all, RGB_all, LR_all = ds.GT, ds.RGB, ds.LRHSI
    assert ds.ds_factor == a.sf
    del ds
    N = GT_all.shape[0]
    print(
        f"[cx-2b] patches={N} fusion=FROZEN(epoch={fusion_blob.get('epoch')}) "
        f"epochs={a.epochs} batch={a.batch} exact_prob={a.exact_prob} gamma_hat={a.gamma_hat} "
        f"observation_space=LINEARIZED(z=y**{inv_g:.6f}) backbone_input=RAW seed={a.seed} "
        f"official_outer_gt=yes script_sha={script_sha} fusion_sha={fusion_sha} "
        f"response_sha={response_sha}",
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
            if float(torch.rand(1)) < a.exact_prob:
                with torch.no_grad():
                    LR_raw = LR_all[ids].to(dev)          # composed: y = (D x)^gamma
                    MSI = RGB_all[ids].to(dev)            # clean, never gamma-compressed
                    # the linearization our method applies too
                    LR_obs = LR_raw.clamp_min(1e-6) ** inv_g
            else:
                ws = WS_POOL[np.random.randint(0, len(WS_POOL))]
                kernel_type = int(np.random.randint(2, 9))
                spa = Spa_Downs(C, a.sf, kernel_type=kernel_type,
                                kernel_width=ws[0], sigma=ws[1], preserve_size=True).to(dev)
                use_jitter = float(torch.rand(1)) > 0.3
                # detach the synthesised observations: `spa` carries parameters, so leaving the
                # graph attached makes the meta step's second backward re-enter it
                with torch.no_grad():
                    LR_raw = spa(GT).detach()
                    # this branch never applies gamma, so it is already linear -- pass through
                    LR_obs = LR_raw
                    if use_jitter:
                        rd = 1e-4 * float(torch.randint(50, 80, [1]))
                        P_re = ((P_ob + rd) / (P_ob.sum(1).unsqueeze(1) + rd * C)).unsqueeze(0)
                        MSI = torch.matmul(P_re, GT.reshape(B, C, H * W)).reshape(B, 3, H, W).detach()
                    else:
                        MSI = RGB_all[ids].to(dev)
            # the frozen backbone keeps its native (raw) input -- it is NOT retrained
            UP = interpolate(LR_raw, (H, W), mode="bilinear", align_corners=False)
            with torch.no_grad():
                out0 = fusion(MSI, torch.cat((UP, MSI), 1), UP).clamp(0, 1)

            # UTAL extracts K/P before the operator meta update and treats them as constants
            # for the adaptor's inner and outer steps.
            K = downs[1].weight.detach()[0].unsqueeze(0).repeat(B, 1, 1, 1)
            Pm = down_spc.P.detach().permute(1, 0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)

            # --- operator inner/outer update (official lines 130--160) ---
            state_d = {k: v.detach().clone() for k, v in downs.state_dict().items()}
            state_s = {k: v.detach().clone() for k, v in down_spc.state_dict().items()}

            opt_d.zero_grad(); opt_s.zero_grad()
            (L1(apply_downs(downs, out0.detach(), a.sf), LR_obs)
             + L1(down_spc(out0.detach()), MSI)).backward()
            opt_d.step(); opt_s.step()

            opt_d.zero_grad(); opt_s.zero_grad()
            (L1(apply_downs(downs, out0.detach(), a.sf), LR_obs)
             + L1(down_spc(out0.detach()), MSI)).backward()
            downs.load_state_dict(state_d)
            down_spc.load_state_dict(state_s)
            opt_d.step(); opt_s.step()

            # --- adaptor observation-loss inner update (official lines 162--179) ---
            state_a = {k: v.detach().clone() for k, v in adaptor.state_dict().items()}
            out_inner = adaptor(out0, K, Pm)
            loss_obs = (L1(apply_downs(downs, out_inner, a.sf), LR_obs)
                        + 2.0 * L1(down_spc(out_inner), MSI))
            opt_a.zero_grad(); opt_d.zero_grad(); opt_s.zero_grad()
            loss_obs.backward()
            opt_a.step(); opt_d.step(); opt_s.step()

            # --- supervised GT outer update from the restored pre-inner state ---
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
            for group in opt_a.param_groups:
                group["lr"] = a.lr * (0.5 ** (ep // 10))

        print(
            f"[cx-2b] epoch {ep+1}/{a.epochs} gt-outer={total_gt/max(nb,1):.5f} "
            f"obs-inner={total_obs/max(nb,1):.5f} lr={opt_a.param_groups[0]['lr']:.3e} "
            f"{time.time()-t0:.0f}s",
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
                "protocol": "composed",
                "composed_gamma": 0.6,
                "observation_space": "linearized",
                "gamma_hat": a.gamma_hat,
                "linearization": ("adaptor + K/P fidelity terms see z = y.clamp_min(1e-6)**"
                                  "(1/gamma_hat), identical to our method's z; the FROZEN fusion "
                                  "backbone still receives the raw composed observation it was "
                                  "trained on and is not retrained"),
                "exact_prob": a.exact_prob,
                "fusion_ckpt": a.fusion_ckpt,
                "fusion_sha256": fusion_sha,
                "response": a.response,
                "response_sha256": response_sha,
                "train_h5": a.train_h5,
                "ds_cfg": a.ds_cfg,
                "script_sha256": script_sha,
            },
            os.path.join(a.out, "utal_meta_adaptor_full.pth"),
        )
    print("[cx-2b] done ->", os.path.join(a.out, "utal_meta_adaptor_full.pth"), flush=True)


if __name__ == "__main__":
    main()
