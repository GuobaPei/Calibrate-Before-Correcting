"""What the same test-time objective buys on each target (supplementary Table 2).

    python -m experiments.what_to_adapt --config configs/gaussian_cave_x4.yaml --device cuda \
        --set backbone.kind=baseline \
        --set backbone.weights=weights/gaussian_edsr_adapter_cave_x4.pth

One frozen EDSR+adapter checkpoint under the supplied-Gaussian protocol, four
rows:

``frozen``   the backbone's open-loop output
``adapter``  the observation loss of ``src/ttt.py`` descended in the adapter
             weights, per 256-pixel tile, weights restored after every tile
``all``      the same update on every network weight
``mcc``      operator + output correction through the supplied operator (ours)

The weight rows run over a grid (``--steps`` x ``--lrs`` x ``--anchors``).
The defaults are the best setting of the paper's grid, 10 steps, lr 5e-5 and
anchor 0.5; the paper's full grid is ``--steps 10,30,100 --lrs 5e-5,1e-4
--anchors 0.5,0``. The ``adapter`` row at the defaults is also the "test-time
weight update" row of supplementary Tables 5-6.

Paper (mean MPSNR, dB)  CAVE x4  CAVE x8  Harvard x4  Harvard x8
  frozen                 50.56    47.56    49.02       47.68
  adapter                50.65    47.94    49.05       47.78
  all                    49.56    46.90    48.35       47.13
  mcc                    51.86    49.80    49.70       48.63
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

from baselines.adapters import _edge_tiles, build
from src import correct, metrics, ttt
from src import operators as ops
from src import spectral as spec
from src.config import load_config
from src.data import build_testset
from src.evaluate import set_seed


def _floats(text):
    return [float(v) for v in text.split(",") if v.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.what_to_adapt")
    ap.add_argument("--config", required=True, help="a configs/gaussian_*.yaml file")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rows", default="frozen,adapter,all,mcc")
    ap.add_argument("--steps", default="10")
    ap.add_argument("--lrs", default="5e-5")
    ap.add_argument("--anchors", default="0.5")
    ap.add_argument("--out", default=None, help="write the results JSON here")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if cfg["degradation"]["family"] != "gaussian":
        raise SystemExit("this control uses the supplied-Gaussian protocol (configs/gaussian_*.yaml)")
    set_seed(int(cfg.get("seed", 0)))
    dev = torch.device(args.device)
    scale = int(cfg["scale"])
    op = ops.build_operator(cfg)
    fwd, _ = build(cfg["backbone"]["weights"], repo=cfg["backbone"].get("repo"), device=dev)
    net = fwd.model
    # The paper's weight updates used the synthetic response of src/spectral.py
    # in the MSI term, not the response file the calibration uses.
    response = spec.default_spectral_response(int(cfg["bands"]), int(cfg.get("msi_bands", 3)), device=dev)
    alpha, K = float(cfg["correction"]["alpha"]), int(cfg["correction"]["steps"])

    def frozen(msi, lr):
        with torch.no_grad():
            return fwd(msi, lr)

    def weight_update(scope, steps, lr_, anchor):
        def run(msi, lr):
            step = lambda m, l, adapter_chunk_pixels=None: ttt.test_time_adapt(
                net, m, l, response, op, steps=steps, lr=lr_, anchor_weight=anchor, scope=scope)
            return _edge_tiles(step, msi, lr, scale)
        return run

    wanted = [r.strip() for r in args.rows.split(",") if r.strip()]
    grid = list(itertools.product([int(s) for s in _floats(args.steps)], _floats(args.lrs), _floats(args.anchors)))
    rows = []
    if "frozen" in wanted:
        rows.append(("frozen", {}, frozen))
    for name, scope in (("adapter", ttt.DEFAULT_ADAPT_SCOPE), ("all", ("",))):
        if name in wanted:
            rows += [(name, {"steps": s, "lr": l, "anchor": a}, weight_update(scope, s, l, a))
                     for s, l, a in grid]
    if "mcc" in wanted:
        rows.append(("mcc", {"alpha": alpha, "K": K},
                     lambda msi, lr: correct.mcc(frozen(msi, lr), lr, op, alpha, K)))

    scores = [{"m": [], "t": []} for _ in rows]
    testset = build_testset(cfg, operator=op)
    for i, (msi, lr, gt) in enumerate(testset):
        msi, lr, g = msi.to(dev), lr.to(dev), metrics.to_hwc(gt)
        for (name, setting, run), s in zip(rows, scores):
            t0 = time.time()
            x = run(msi, lr)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            s["t"].append(time.time() - t0)
            s["m"].append(metrics.evaluate_all(g, metrics.to_hwc(x)))
        print(f"  scene {i + 1}/{len(testset)} done", flush=True)

    results = []
    for (name, setting, _), s in zip(rows, scores):
        r = {"row": name, **setting, "scenes": len(s["m"]),
             "sec_per_scene": float(np.mean(s["t"]))}
        for k in ("mpsnr", "sam", "ergas"):
            r[k] = float(np.mean([m[k] for m in s["m"]]))
            r[k + "_std"] = float(np.std([m[k] for m in s["m"]]))
        results.append(r)
        label = " ".join(f"{k}={v:g}" for k, v in setting.items())
        print(f"{name:8s} {label:32s} MPSNR {r['mpsnr']:.3f}  SAM {r['sam']:.3f}  "
              f"ERGAS {r['ergas']:.3f}  {r['sec_per_scene']:.1f} s/scene")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"config": os.path.basename(cfg["_config_path"]),
                       "weights": os.path.basename(cfg["backbone"]["weights"]),
                       "rows": results}, fh, indent=2)
        print(f"[out] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
