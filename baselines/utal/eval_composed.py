#!/usr/bin/env python
"""
Composed protocol: the three rows of the UTAL control, on one frozen fusion network.

  open : UTAL's fusion output, no test-time step.
  mcc  : our method on that output -- gamma and one shared PSF calibrated from the observations
         (gamma from {0.5, 0.6, 0.7, 0.8} by consistency with the MSI, 80 Adam steps for the
         21x21 PSF), then MCC (alpha 2, 160 iterations). No ground truth, no weight update.
  utal : UTAL's official per-scene recipe, 40 stages of 10 K-only, 10 P-only and 10 joint
         adaptor/K/P steps, from the adaptor that meta_composed.py trained. Its fidelity term
         targets the capture linearized with our gamma_hat, z = y**(1/gamma_hat), as in its
         meta-training; the frozen fusion network takes the raw capture y in every row.

Neither corrector is given the PSF or gamma. Our row runs first because it produces gamma_hat.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UAL = os.environ.get("UTAL_DIR", os.path.join(TOP, "third_party", "UAL", "meta-al-UTAL"))
REPO = os.path.join(TOP, "lso")
CX_CACHE = os.environ.get("LSO_LRHSI_CACHE_DIR", os.path.join(TOP, "runs", "cx_cache"))
DATA = os.environ.get("CBC_DATA", os.path.join(TOP, "data"))

# the composed protocol (lso/tools/dataset.py reads these when the dataset is built)
os.environ["LSO_REGENERATE_LRHSI"] = "1"
os.environ["LSO_COMPLEX_DEGRAD"] = "1"
os.environ["LSO_CX_GAMMA"] = "0.6"
os.environ["LSO_LRHSI_CACHE_DIR"] = CX_CACHE
os.environ["LSO_INNER_CROP"] = "0"
os.environ.setdefault("PROC_AS_TTT", "1")
os.environ.setdefault("BACKBONE", "edsr")
os.environ.setdefault("OBS_DOWN", "gauss")
os.environ.setdefault("OBS_SIGMA", "0")

import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.nn.functional import interpolate  # noqa: E402

sys.path.insert(0, REPO)
_ARGV = sys.argv[:]
sys.argv = ["x"]
import scripts.ttt_utils as tu  # noqa: E402
from tools.dataset import DatasetFromHdf5  # noqa: E402
from tools.metrics import PSNR, SAM  # noqa: E402
sys.argv = _ARGV

sys.path.insert(0, UAL)
from ThreeBranch_3 import ThreeBranch_Net  # noqa: E402
from function import FineNet_SelfAtt_InputK_P_V2, L_Dspec  # noqa: E402
from downsampler import get_kernel  # noqa: E402

_CWD = os.getcwd()
os.chdir(UAL)  # UTAL's modules read their .mat files by relative paths

KS = 32          # UTAL's learnable downsampler support
KPSF = 21        # our calibration's PSF support
GAMMAS = (0.5, 0.6, 0.7, 0.8)
PSF_STEPS = 80
MCC_ALPHA = 2.0
MCC_ITERS = 160
META_GAMMA = 0.6  # the gamma_hat the released adaptors were meta-trained at

BENCH = {  # the x8 benchmarks rebuild their capture from the x4 test files
    "cave_x4": dict(h5=DATA + "/cave_x4/test_cave(with_up)x4.h5", cfg="cave_x4", sf=4),
    "cave_x8": dict(h5=DATA + "/cave_x4/test_cave(with_up)x4.h5", cfg="cave_x8", sf=8),
    "harvard_x4": dict(h5=DATA + "/Harvard_x4/test_harvardv3(with_up)x4.h5", cfg="Harvard_x4", sf=4),
    "harvard_x8": dict(h5=DATA + "/Harvard_x4/test_harvardv3(with_up)x4.h5", cfg="Harvard_x8", sf=8),
}


def sha256_file(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def metrics_one(ref_hwc, sr_bchw, sf):
    """The paper's conventions: band-mean PSNR, SAM in degrees, ERGAS with 100/4 at both scales."""
    t = np.clip(sr_bchw[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float64), 0.0, 1.0)
    ref = ref_hwc.astype(np.float64)
    mse_c = np.mean((ref - t) ** 2, axis=(0, 1))
    mu_c = np.maximum(np.mean(ref, axis=(0, 1)), 1e-15)
    erg = float(100.0 / float(sf) * np.sqrt(np.mean(mse_c / (mu_c ** 2))))
    if sf == 8:
        erg = erg * 2.0
    return dict(PSNR=float(PSNR(ref_hwc, t)[0]), SAM=float(SAM(ref_hwc, t)), ERGAS=erg)


# ----------------------------------------------------------------- UTAL (as in its Adaptor.py)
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
    ap.add_argument("--meta-ckpt", required=True, help="the adaptor meta_composed.py trained")
    ap.add_argument("--response", default=os.path.join(UAL, "P_N_V2.mat"))  # UTAL's RGB response
    ap.add_argument("--bench", required=True, choices=sorted(BENCH))
    ap.add_argument("--stages", type=int, default=40)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-da", type=float, default=1e-4)
    ap.add_argument("--lr-dc", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20260726)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    for k in ("fusion_ckpt", "meta_ckpt", "response", "csv"):
        setattr(a, k, os.path.join(_CWD, getattr(a, k)))

    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    dev = torch.device("cuda:0")
    np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    scene_csv = os.path.splitext(a.csv)[0] + "_scenes.csv"
    for p in (a.csv, scene_csv):
        if os.path.exists(p):
            raise FileExistsError(f"refusing to overwrite {p}")
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    info = BENCH[a.bench]; sf = info["sf"]

    P_np = np.asarray(sio.loadmat(a.response)["P"], dtype=np.float32)
    if P_np.shape == (31, 3):
        P_np = P_np.T
    P_ob = torch.from_numpy(P_np).float().to(dev)

    fb = torch.load(a.fusion_ckpt, map_location=dev, weights_only=False)
    fusion = ThreeBranch_Net().to(dev)
    fusion.load_state_dict(fb.get("model_state_dict", fb), strict=True)  # also a released file
    fusion.eval()
    for p in fusion.parameters():
        p.requires_grad_(False)
    md = torch.load(a.meta_ckpt, map_location=dev, weights_only=False)
    if "adaptor" not in md:  # a released file holds only the adaptor's state dict
        md = {"adaptor": md, "observation_space": "linearized", "gamma_hat": META_GAMMA}
    assert md.get("observation_space") == "linearized", \
        "the adaptor must be meta-trained on linearized observations (meta_composed.py)"
    gamma_meta = float(md["gamma_hat"])

    ds = DatasetFromHdf5(info["h5"], info["cfg"])
    GT, RGB, LR = ds.GT.to(dev), ds.RGB.to(dev), ds.LRHSI.to(dev)
    del ds
    N, H, W = GT.shape[0], GT.shape[-2], GT.shape[-1]
    assert LR.shape[-2] == H // sf and LR.shape[-1] == W // sf
    L1 = nn.L1Loss()
    srf = tu.default_spectral_response(31, 3, dev, torch.float32)

    # ---------------- our operator algebra ----------------
    P = KPSF // 2

    def psf2otf(psf):
        full = torch.zeros(H, W, device=dev, dtype=psf.dtype)
        full[:KPSF, :KPSF] = psf
        full = torch.roll(full, (-P, -P), (0, 1))
        return torch.fft.fft2(full)[None, None]

    def D_otf(x, otf):
        return torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * otf, dim=(-2, -1)).real[:, :, ::sf, ::sf]

    def Dt_otf(r, otf):
        B, C, h, w = r.shape
        up = torch.zeros(B, C, h * sf, w * sf, device=dev)
        up[:, :, ::sf, ::sf] = r
        return torch.fft.ifft2(torch.fft.fft2(up, dim=(-2, -1)) * torch.conj(otf), dim=(-2, -1)).real

    def mcc(x0, z, otf, alpha=MCC_ALPHA, iters=MCC_ITERS):
        x = x0.clone()
        for _ in range(iters):
            x = (x + alpha * Dt_otf(z - D_otf(x, otf), otf)).clamp(0, 1)
        return x

    def est_psf(X0, Z, steps=PSF_STEPS):
        """One shared PSF for the whole test capture set, from the observation residual only."""
        raw = torch.zeros(KPSF * KPSF, device=dev, requires_grad=True)
        opt = torch.optim.Adam([raw], lr=0.1)
        for _ in range(steps):
            opt.zero_grad()
            otf = psf2otf(torch.softmax(raw, 0).view(KPSF, KPSF))
            loss = sum((D_otf(X0[i], otf) - Z[i]).abs().mean() for i in range(N)) / N
            loss.backward(); opt.step()
        return torch.softmax(raw.detach(), 0).view(KPSF, KPSF)

    # ---------------- UTAL's official per-scene recipe on the linearized capture ----------------
    def utal_scene(lr_raw_i, lr_lin_i, msi_i):
        adaptor = FineNet_SelfAtt_InputK_P_V2().to(dev); adaptor.load_state_dict(md["adaptor"])
        downs = build_downs(sf, dev)
        dspc = L_Dspec(31, 3, P_ob.clone()).to(dev)
        oa = torch.optim.Adam(adaptor.parameters(), lr=a.lr, weight_decay=1e-4)
        od = torch.optim.Adam(downs.parameters(), lr=a.lr_da, weight_decay=1e-4)
        os_ = torch.optim.Adam(dspc.parameters(), lr=a.lr_dc, weight_decay=1e-5)
        with torch.no_grad():
            out0 = fusion_fwd(fusion, lr_raw_i, msi_i)
        B = out0.shape[0]
        out = out0
        for _ in range(a.stages):
            for _ in range(a.num_steps):  # K only, against the LR-HSI
                od.zero_grad(); L1(apply_downs(downs, out.detach(), sf), lr_lin_i).backward(); od.step()
            for _ in range(a.num_steps):  # P only, against the MSI
                os_.zero_grad(); L1(dspc(out.detach()), msi_i).backward(); os_.step()
            K = downs[1].weight.detach()[0].unsqueeze(0).repeat(B, 1, 1, 1)
            Pm = dspc.P.detach().permute(1, 0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
            for _ in range(a.num_steps):  # adaptor, K and P jointly
                out = adaptor(out0, K, Pm)
                loss = L1(apply_downs(downs, out, sf), lr_lin_i) + L1(dspc(out), msi_i)
                oa.zero_grad(); od.zero_grad(); os_.zero_grad()
                loss.backward()
                oa.step(); od.step(); os_.step()
        return out.detach().clamp(0, 1)

    def score(i, sr):
        ref = np.clip(GT[i].permute(1, 2, 0).cpu().numpy().astype(np.float64), 0, 1)
        return metrics_one(ref, sr, sf)

    # ================================ open ================================
    t0 = time.time()
    X0 = []
    for i in range(N):
        with torch.no_grad():
            X0.append(fusion_fwd(fusion, LR[i:i + 1], RGB[i:i + 1]))
    open_sec = (time.time() - t0) / N
    m_open = [score(i, X0[i]) for i in range(N)]

    # ================================ ours: calibrate, then MCC ================================
    YH = [LR[i:i + 1] for i in range(N)]
    t0 = time.time()
    best = (1e9, None, None, None)
    for g in GAMMAS:
        Z = [YH[i].clamp_min(1e-6) ** (1.0 / g) for i in range(N)]
        psf = est_psf(X0, Z)
        otf = psf2otf(psf)
        res = [mcc(X0[i], Z[i], otf) for i in range(N)]
        sc = float(np.mean([float((tu.spectral_project(res[i], srf) - RGB[i:i + 1]).abs().mean())
                            for i in range(N)]))
        print(f"[utal-cx]   gamma={g}: msi_consistency={sc:.6e}", flush=True)
        if sc < best[0]:
            best = (sc, g, psf, res)
        else:
            del res
    mcc_sec = (time.time() - t0) / N
    ghat, mcc_res = best[1], best[3]
    m_mcc = [score(i, mcc_res[i]) for i in range(N)]
    if abs(ghat - gamma_meta) > 1e-9:
        print(f"[utal-cx] WARNING: gamma_hat {ghat} differs from the adaptor's meta-training "
              f"gamma {gamma_meta}; UTAL runs at the selected gamma.", flush=True)

    # ================================ UTAL ================================
    # re-seed so UTAL's random initializations do not depend on the rows before it
    np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    Z_hat = [YH[i].clamp_min(1e-6) ** (1.0 / ghat) for i in range(N)]
    m_utal, t0 = [], time.time()
    for i in range(N):
        m_utal.append(score(i, utal_scene(LR[i:i + 1], Z_hat[i], RGB[i:i + 1])))
    utal_sec = (time.time() - t0) / N

    # ================================ write out ================================
    rows = {}
    with open(a.csv, "x", newline="") as f, open(scene_csv, "x", newline="") as g:
        w, ws = csv.writer(f), csv.writer(g)
        w.writerow(["bench", "backbone", "arm", "MPSNR", "MPSNR_std", "SAM", "SAM_std",
                    "ERGAS", "ERGAS_std", "sec_per_scene", "n_scenes", "stages", "num_steps",
                    "adaptor_lr"])
        ws.writerow(["bench", "scene_index", "arm", "PSNR", "SAM", "ERGAS"])
        for arm, ms, sec in (("open", m_open, open_sec), ("utal", m_utal, utal_sec),
                             ("mcc", m_mcc, mcc_sec)):
            agg = {k: float(np.mean([m[k] for m in ms])) for k in ("PSNR", "SAM", "ERGAS")}
            sd = {k: float(np.std([m[k] for m in ms])) for k in ("PSNR", "SAM", "ERGAS")}
            rows[arm] = agg["PSNR"]
            u = arm == "utal"
            w.writerow([a.bench, "UTAL-ThreeBranch(meta)", arm, f"{agg['PSNR']:.6f}", f"{sd['PSNR']:.6f}",
                        f"{agg['SAM']:.6f}", f"{sd['SAM']:.6f}", f"{agg['ERGAS']:.6f}", f"{sd['ERGAS']:.6f}",
                        f"{sec:.3f}", N, a.stages if u else "-", a.num_steps if u else "-", a.lr if u else "-"])
            for i, m in enumerate(ms):
                ws.writerow([a.bench, i, arm, f"{m['PSNR']:.9f}", f"{m['SAM']:.9f}", f"{m['ERGAS']:.9f}"])
            print(f"{arm:<6} MPSNR {agg['PSNR']:.3f} +/- {sd['PSNR']:.3f}  SAM {agg['SAM']:.3f}  "
                  f"ERGAS {agg['ERGAS']:.3f}  {sec:.3f}s/scene", flush=True)
    manifest = {
        "bench": a.bench, "dataset_h5": info["h5"], "n_scenes": N, "sf": sf, "seed": a.seed,
        "fusion_ckpt": a.fusion_ckpt, "fusion_sha256": sha256_file(a.fusion_ckpt),
        "meta_ckpt": a.meta_ckpt, "meta_sha256": sha256_file(a.meta_ckpt),
        "response_sha256": sha256_file(a.response),
        "utal_schedule": {"stages": a.stages, "num_steps": a.num_steps, "adaptor_lr": a.lr,
                          "spatial_lr": a.lr_da, "spectral_lr": a.lr_dc},
        "mcc_schedule": {"alpha": MCC_ALPHA, "iterations": MCC_ITERS, "psf_support": KPSF,
                         "psf_steps": PSF_STEPS, "gamma_candidates": list(GAMMAS), "gamma_hat": ghat},
        "mpsnr": rows,
    }
    with open(os.path.splitext(a.csv)[0] + "_manifest.json", "x") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print("[utal-cx] ->", a.csv, flush=True)


if __name__ == "__main__":
    main()
