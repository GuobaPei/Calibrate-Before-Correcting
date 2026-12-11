#!/usr/bin/env python
"""
Supplied-Gaussian protocol: the three rows of the UTAL control, on one frozen fusion network.

Rows (all on the same frozen ThreeBranch_Net, trained by fusion_gaussian.py):
  open      : their fusion output, no test-time step
  utal      : their full 40-stage recipe. Each stage has 10 K-only, 10 P-only, and 10 joint
              adaptor/K/P steps. K/P are freshly initialized for every scene, while only the
              meta-trained adaptor is loaded, exactly as in meta-al-UTAL/Adaptor.py.
  mcc       : their fusion output + our measurement-consistency correction (a=2, K=320),
              zero learned parameters and zero weight updates.

Absolute levels are not compared with a different backbone. All three rows use the same
ThreeBranch_Net checkpoint, observations, scene set, normalization, and metrics.
"""
import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("LSO_REGENERATE_LRHSI", "1")
os.environ.setdefault("PROC_AS_TTT", "1")
os.environ.setdefault("BACKBONE", "edsr")
os.environ.setdefault("OBS_DOWN", "gauss")
os.environ.setdefault("OBS_SIGMA", "0")

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.nn.functional import interpolate

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UAL = os.environ.get("UTAL_DIR", os.path.join(TOP, "third_party", "UAL", "meta-al-UTAL"))
REPO = os.path.join(TOP, "lso")
DATA = os.environ.get("CBC_DATA", os.path.join(TOP, "data"))
sys.path.insert(0, REPO)
_ARGV = sys.argv[:]
sys.argv = ["x"]
from scripts.ttt_utils import spatial_downsample_hz, _otf_for  # noqa: E402
from tools.metrics import PSNR, SAM  # noqa: E402
from tools.dataset import DatasetFromHdf5  # noqa: E402
sys.argv = _ARGV
sys.path.insert(0, UAL)
from ThreeBranch_3 import ThreeBranch_Net  # noqa: E402
from function import FineNet_SelfAtt_InputK_P_V2, L_Dspec  # noqa: E402
from downsampler import get_kernel  # noqa: E402

# The paper's evaluation conventions (from its evaluation script, verbatim). The x8 benchmarks
# rebuild their capture from the x4 test files, as configs/gaussian_*_x8.yaml do.
BENCHES = {
    "cave_x4": dict(h5=os.path.join(DATA, "cave_x4", "test_cave(with_up)x4.h5"), sf=4, cfg="cave_x4"),
    "cave_x8": dict(h5=os.path.join(DATA, "cave_x4", "test_cave(with_up)x4.h5"), sf=8, cfg="cave_x8"),
    "harvard_x4": dict(h5=os.path.join(DATA, "Harvard_x4", "test_harvardv3(with_up)x4.h5"), sf=4, cfg="Harvard_x4"),
    "harvard_x8": dict(h5=os.path.join(DATA, "Harvard_x4", "test_harvardv3(with_up)x4.h5"), sf=8, cfg="Harvard_x8"),
}


def D_op(x, sf):
    return spatial_downsample_hz(x, sf)


def Dt_op(r, sf):
    B, C, h, w = r.shape
    x = torch.zeros(B, C, h * sf, w * sf, device=r.device, dtype=r.dtype)
    x[:, :, ::sf, ::sf] = r
    otf = _otf_for(x, sf)
    return torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * otf, dim=(-2, -1)).real


def ibp(sr0, lr, sf, a=2.0, K=320):
    sr = sr0.clone()
    for _ in range(K):
        sr = (sr + a * Dt_op(lr - D_op(sr, sf), sf)).clamp(0, 1)
    return sr


def ergas_100sf(ref_hwc, test_hwc, sf):
    """100/sf * sqrt(mean_band((rmse_b/mean_b)^2)). x8 caller multiplies by 2 afterwards."""
    ref = ref_hwc.astype(np.float64)
    test = test_hwc.astype(np.float64)
    diff = ref - test
    mse_c = np.mean(diff ** 2, axis=(0, 1))
    mu_c = np.maximum(np.mean(ref, axis=(0, 1)), 1e-15)
    return float(100.0 / float(sf) * np.sqrt(np.mean(mse_c / (mu_c ** 2))))


def metrics_one(ref_hwc, sr_bchw, sf):
    """ref_hwc:(H,W,C) np GT. sr_bchw:(1,C,H,W) tensor -> dict of the metrics for one image."""
    t = sr_bchw[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float64)
    t = np.clip(t, 0.0, 1.0)
    psnr = float(PSNR(ref_hwc, t)[0])
    sam = float(SAM(ref_hwc, t))
    erg = ergas_100sf(ref_hwc, t, sf)
    if sf == 8:
        erg = erg * 2.0  # paper convention: x8 ERGAS uses fixed 100/4 prefactor == (100/8)*2
    return dict(PSNR=psnr, SSIM=0.0, SAM=sam, ERGAS=erg)


_CWD = os.getcwd()


def _abs(a):
    """The script moves into UTAL's folder (Spa_downs reads f_set.mat by a relative path), so
    paths given on the command line are resolved against the folder it was started from."""
    for k in ("train_h5", "val_h5", "response", "out", "fusion_ckpt", "meta_ckpt", "csv"):
        if getattr(a, k, None):
            setattr(a, k, os.path.join(_CWD, getattr(a, k)))


os.chdir(UAL)

KS = 32


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_downs(sf, dev):
    k = torch.rand(1, 1, KS, KS)
    k[0, 0] = torch.from_numpy(get_kernel(sf, "gauss", 0, KS, sigma=3))
    conv = nn.Conv2d(1, 1, KS, sf, bias=True)
    conv.weight = nn.Parameter(k)
    return nn.Sequential(nn.ReplicationPad2d(int((KS - sf) / 2.0)), conv).to(dev)


def apply_downs(downs, x, sf):
    B, C, H, W = x.shape
    pad = int((KS - sf) / 2.0)
    ho, wo = (H + 2 * pad - KS) // sf + 1, (W + 2 * pad - KS) // sf + 1
    return downs(x.reshape(B * C, 1, H, W)).reshape(B, C, ho, wo)


def fusion_fwd(model, LR, MSI):
    H, W = MSI.shape[-2], MSI.shape[-1]
    UP = interpolate(LR, (H, W), mode="bilinear", align_corners=False)
    return model(MSI, torch.cat((UP, MSI), 1), UP).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion-ckpt", required=True)
    ap.add_argument("--meta-ckpt", required=True)
    ap.add_argument("--response", default=os.path.join(UAL, "P_N_V2.mat"))  # UTAL's RGB response
    ap.add_argument("--bench", default="cave_x4")
    ap.add_argument("--stages", type=int, default=40)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-da", type=float, default=1e-4)
    ap.add_argument("--lr-dc", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20260726)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    _abs(a)

    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    dev = torch.device("cuda:0")
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    if os.path.exists(a.csv):
        raise FileExistsError(f"refusing to append to existing result CSV: {a.csv}")
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    scene_csv = os.path.splitext(a.csv)[0] + "_scenes.csv"
    if os.path.exists(scene_csv):
        raise FileExistsError(f"refusing to overwrite existing scene CSV: {scene_csv}")
    script_sha = sha256_file(os.path.abspath(__file__))
    response_sha = sha256_file(a.response)
    fusion_sha = sha256_file(a.fusion_ckpt)
    meta_sha = sha256_file(a.meta_ckpt)
    info = BENCHES[a.bench]; sf = info["sf"]

    P_np = np.asarray(sio.loadmat(a.response)["P"], dtype=np.float32)
    if P_np.shape == (31, 3):
        P_np = P_np.T
    if P_np.shape != (3, 31):
        raise ValueError(f"response P must be (31,3) or (3,31), got {P_np.shape}")
    P_ob = torch.from_numpy(P_np).float().to(dev)
    fusion_blob = torch.load(a.fusion_ckpt, map_location=dev, weights_only=False)
    fusion = ThreeBranch_Net().to(dev)
    fusion.load_state_dict(fusion_blob.get("model_state_dict", fusion_blob), strict=True)  # also a released file
    fusion.eval()
    for p in fusion.parameters():
        p.requires_grad_(False)

    md = torch.load(a.meta_ckpt, map_location=dev, weights_only=False)
    if "adaptor" not in md:  # a released file holds only the adaptor's state dict
        md = {"adaptor": md}
    expected_fusion_sha = md.get("fusion_sha256")
    if expected_fusion_sha and expected_fusion_sha != fusion_sha:
        raise RuntimeError(
            f"meta checkpoint lineage mismatch: expected fusion {expected_fusion_sha}, got {fusion_sha}"
        )
    print(
        f"[utal-gauss] fusion_epoch={fusion_blob.get('epoch')} meta_epoch={md.get('epoch')} "
        f"official_outer_gt={md.get('official_outer_gt')} stages={a.stages} "
        f"num_steps={a.num_steps} adaptor_lr={a.lr} script_sha={script_sha} "
        f"fusion_sha={fusion_sha} meta_sha={meta_sha} response_sha={response_sha}",
        flush=True,
    )

    ds = DatasetFromHdf5(info["h5"], info["cfg"].lower())
    GT, RGB, LR = ds.GT.to(dev), ds.RGB.to(dev), ds.LRHSI.to(dev)
    N = GT.shape[0]
    L1 = nn.L1Loss()

    def utal_scene(lr_i, msi_i):
        """UTAL's official per-scene schedule, ported without using GT in adaptation."""
        adaptor = FineNet_SelfAtt_InputK_P_V2().to(dev); adaptor.load_state_dict(md["adaptor"])
        # Official Adaptor.py initializes K/P afresh for every test scene; it does not load the
        # meta-training downsampler states.
        downs = build_downs(sf, dev)
        dspc = L_Dspec(31, 3, P_ob.clone()).to(dev)
        oa = torch.optim.Adam(adaptor.parameters(), lr=a.lr, weight_decay=1e-4)
        od = torch.optim.Adam(downs.parameters(), lr=a.lr_da, weight_decay=1e-4)
        os_ = torch.optim.Adam(dspc.parameters(), lr=a.lr_dc, weight_decay=1e-5)
        with torch.no_grad():
            out0 = fusion_fwd(fusion, lr_i, msi_i)
        B = out0.shape[0]
        out = out0
        for _ in range(a.stages):
            # Official K-only phase: fit the current output to LR-HSI.
            for _ in range(a.num_steps):
                od.zero_grad()
                L1(apply_downs(downs, out.detach(), sf), lr_i).backward()
                od.step()

            # Official P-only phase: fit the current output to HR-MSI.
            for _ in range(a.num_steps):
                os_.zero_grad()
                L1(dspc(out.detach()), msi_i).backward()
                os_.step()

            # K/P are held fixed as adaptor inputs within this stage, while their modules and the
            # adaptor are jointly updated by the 1:1 observation loss.
            K = downs[1].weight.detach()[0].unsqueeze(0).repeat(B, 1, 1, 1)
            Pm = dspc.P.detach().permute(1, 0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
            for _ in range(a.num_steps):
                out = adaptor(out0, K, Pm)
                loss = L1(apply_downs(downs, out, sf), lr_i) + L1(dspc(out), msi_i)
                oa.zero_grad(); od.zero_grad(); os_.zero_grad()
                loss.backward()
                oa.step(); od.step(); os_.step()
        return out.detach().clamp(0, 1)

    def score(i, sr):
        ref = np.clip(GT[i].permute(1, 2, 0).cpu().numpy().astype(np.float64), 0, 1)
        return metrics_one(ref, sr, sf)

    rows, scene_rows = {}, []
    for arm in ("open", "utal", "mcc"):
        ms, t0 = [], time.time()
        for i in range(N):
            lr_i, msi_i = LR[i:i + 1], RGB[i:i + 1]
            if arm == "open":
                with torch.no_grad():
                    sr = fusion_fwd(fusion, lr_i, msi_i)
            elif arm == "utal":
                sr = utal_scene(lr_i, msi_i)
            else:
                with torch.no_grad():
                    sr = ibp(fusion_fwd(fusion, lr_i, msi_i), lr_i, sf, a=2.0, K=320)
            metrics = score(i, sr)
            ms.append(metrics)
            scene_rows.append((a.bench, i, arm, metrics))
        sec = (time.time() - t0) / N
        agg = {k: float(np.mean([m[k] for m in ms])) for k in ("PSNR", "SAM", "ERGAS")}
        sd = float(np.std([m["PSNR"] for m in ms]))
        rows[arm] = (agg, sd, sec)
        print(f"{arm:<6} MPSNR {agg['PSNR']:.3f} +/- {sd:.3f}  SAM {agg['SAM']:.3f}  "
              f"ERGAS {agg['ERGAS']:.3f}  {sec:.1f}s/scene", flush=True)

    import csv as _csv
    with open(a.csv, "x", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["bench", "backbone", "arm", "MPSNR", "MPSNR_std", "SAM", "ERGAS",
                    "sec_per_scene", "n_scenes", "stages", "num_steps", "adaptor_lr"])
        for arm, (agg, sd, sec) in rows.items():
            w.writerow([a.bench, "UTAL-ThreeBranch(meta)", arm, f"{agg['PSNR']:.6f}", f"{sd:.6f}",
                        f"{agg['SAM']:.6f}", f"{agg['ERGAS']:.6f}", f"{sec:.3f}", N,
                        a.stages if arm == "utal" else "-",
                        a.num_steps if arm == "utal" else "-",
                        a.lr if arm == "utal" else "-"])

    with open(scene_csv, "x", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["bench", "scene_index", "arm", "PSNR", "SAM", "ERGAS"])
        for bench, scene_index, arm, metrics in scene_rows:
            w.writerow([
                bench, scene_index, arm, f"{metrics['PSNR']:.9f}",
                f"{metrics['SAM']:.9f}", f"{metrics['ERGAS']:.9f}",
            ])
    manifest = {
        "bench": a.bench,
        "dataset_h5": info["h5"],
        "n_scenes": N,
        "fusion_ckpt": a.fusion_ckpt,
        "fusion_epoch": fusion_blob.get("epoch"),
        "fusion_sha256": fusion_sha,
        "meta_ckpt": a.meta_ckpt,
        "meta_epoch": md.get("epoch"),
        "meta_sha256": meta_sha,
        "response": a.response,
        "response_sha256": response_sha,
        "script_sha256": script_sha,
        "seed": a.seed,
        "utal_schedule": {
            "stages": a.stages,
            "num_steps": a.num_steps,
            "adaptor_lr": a.lr,
            "spatial_lr": a.lr_da,
            "spectral_lr": a.lr_dc,
        },
        "mcc_schedule": {"alpha": 2.0, "iterations": 320},
        "metric_scope": (
            f"{N}-scene arithmetic mean; benchmark GT constructs the fixed synthetic "
            "LR-HSI observation and scores outputs, but never enters the test-time "
            "adaptation objective"
        ),
    }
    manifest_path = os.path.splitext(a.csv)[0] + "_manifest.json"
    with open(manifest_path, "x") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print("[utal-gauss] ->", a.csv, scene_csv, manifest_path, flush=True)


if __name__ == "__main__":
    main()
