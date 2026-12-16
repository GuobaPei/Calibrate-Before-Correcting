"""Forward adapters for the released checkpoints.

Each adapter rebuilds one trained network from its code and a released state
dict, and returns the call that src/evaluate.py makes:

    fwd(msi, lr_hsi) -> (1, 31, H, W) prediction in [0, 1]

Network classes, input conventions and tiling are the ones that produced the
paper's numbers. ``repo`` is the network's code; by default the backbone's
folder in ``third_party/`` (upstream code with our patch applied), and
``lso/`` for EDSR, EDSR+adapter and LSO.

Use one backbone per process: several upstream repositories share top-level
package names (``model``, ``utils``, ``data``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_JSON = os.path.join(HERE, "weights.json")
LSO_DIR = os.path.join(os.path.dirname(HERE), "lso")
THIRD_PARTY = os.path.join(os.path.dirname(HERE), "third_party")
CODE = {"lformer": "Efficient-MIF", "mimo": "Efficient-MIF", "feinfn": "Efficient-MIF",
        "knlconv": "KNLNet", "otias": "OTIAS", "specsolver": "SpecSolver", "s3o": "S3O"}


def entry(weights: str) -> dict:
    """The manifest entry of a released file, matched by file name."""
    name = os.path.basename(weights)
    with open(WEIGHTS_JSON, encoding="utf-8") as fh:
        for e in json.load(fh):
            if e["file"] == name:
                return e
    raise KeyError(f"{name} is not a released checkpoint; see {WEIGHTS_JSON}")


def _load(model, weights, device, allow_missing=()):
    state = torch.load(weights, map_location=device, weights_only=True)
    res = model.load_state_dict(state, strict=False)
    missing = [k for k in res.missing_keys if not any(a in k for a in allow_missing)]
    if missing or res.unexpected_keys:
        raise RuntimeError(f"{os.path.basename(weights)} does not match the network: "
                           f"missing={missing[:5]} unexpected={res.unexpected_keys[:5]}")
    return model.to(device).eval()


def _on_path(repo):
    repo = os.path.abspath(repo)
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"backbone code not found: {repo}; see third_party/README.md")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


def _first(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def _up(lr, size):
    return F.interpolate(lr, size=tuple(size), mode="bicubic", align_corners=False)


def _padded_tiles(fwd, msi, lr, sf, tile, stride):
    """Reflect-pad to a multiple of `tile`, run every tile on its own LR tile
    and that tile's bicubic upsampling, average the overlaps, crop back."""
    _, _, H, W = msi.shape
    ph, pw = (tile - H % tile) % tile, (tile - W % tile) % tile
    msi_p = F.pad(msi, (0, pw, 0, ph), mode="reflect")
    lr_p = F.pad(lr, (0, pw // sf, 0, ph // sf), mode="reflect")
    Hp, Wp = msi_p.shape[-2:]
    out = torch.zeros(1, lr.shape[1], Hp, Wp, device=msi.device)
    cnt = torch.zeros(1, 1, Hp, Wp, device=msi.device)
    for i in range(0, Hp - tile + 1, stride):
        for j in range(0, Wp - tile + 1, stride):
            lt = lr_p[:, :, i // sf:(i + tile) // sf, j // sf:(j + tile) // sf]
            out[:, :, i:i + tile, j:j + tile] += _first(
                fwd(msi_p[:, :, i:i + tile, j:j + tile], lt, _up(lt, (tile, tile))))
            cnt[:, :, i:i + tile, j:j + tile] += 1
    return (out / cnt.clamp_min(1e-6))[:, :, :H, :W]


def _edge_tiles(model, msi, lr, sf, tile=256, stride=128):
    """256-pixel tiles at stride 128 plus one flush with each far edge."""
    _, _, H, W = msi.shape
    acc = torch.zeros(1, lr.shape[1], H, W, device=msi.device)
    cnt = torch.zeros(1, 1, H, W, device=msi.device)
    rows = sorted(set(list(range(0, max(1, H - tile + 1), stride)) + [max(0, H - tile)]))
    cols = sorted(set(list(range(0, max(1, W - tile + 1), stride)) + [max(0, W - tile)]))
    for t in rows:
        for c in cols:
            o = model(msi[:, :, t:t + tile, c:c + tile],
                      lr[:, :, t // sf:(t + tile) // sf, c // sf:(c + tile) // sf],
                      adapter_chunk_pixels=65536).clamp(0, 1)
            acc[:, :, t:t + o.shape[-2], c:c + o.shape[-1]] += o
            cnt[:, :, t:t + o.shape[-2], c:c + o.shape[-1]] += 1
    return (acc / cnt.clamp_min(1e-6)).clamp(0, 1)


def _lso_family(e, weights, repo, device):
    """EDSR (ours), EDSR+adapter (supplied-Gaussian) and LSO share one code base."""
    _on_path(repo or LSO_DIR)
    os.environ["BACKBONE"] = "edsr"
    os.environ["PROC_AS_TTT"] = "0" if e["family"] == "lso" else "1"
    from scripts.lso_utils import (CAVE_CONFIG, HARVARD_CONFIG, apply_dataset_config,
                                   build_lso_model, fill_lso_defaults)
    opt = types.SimpleNamespace(**e["meta"]["config"])
    table = HARVARD_CONFIG if opt.dataset.lower().startswith("harvard") else CAVE_CONFIG
    opt = fill_lso_defaults(apply_dataset_config(opt, table))
    # The adapter checkpoints predate the learnable residual_gamma; it keeps its init value.
    model = _load(build_lso_model(opt, device), weights, device, allow_missing=("residual_gamma",))
    sf = int(opt.sf)
    fwd = lambda msi, lr: _edge_tiles(model, msi, lr, sf)
    fwd.model = model  # experiments/what_to_adapt.py updates its weights at test time
    return fwd


def _efficient_mif(e, weights, repo, device):
    """LFormer, MIMO-SST, FeINFN: val_step(ms=LR, lms=bicubic LR, pan=MSI), whole image."""
    _on_path(repo)
    from model import build_network
    net = _load(build_network(e["meta"]["full_arch"], **e["meta"]["network_configs"]), weights, device)
    return lambda msi, lr: net.val_step(lr, _up(lr, msi.shape[-2:]), msi)


def _knlconv(e, weights, repo, device):
    """KNLConv: model(bicubic LR, MSI) on 256-pixel tiles at stride 128."""
    repo = _on_path(repo)
    spec = importlib.util.spec_from_file_location("knlnet_model", os.path.join(repo, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = _load(mod.KNLNet(), weights, device)
    sf = int(e["bench"][-1])
    return lambda msi, lr: _padded_tiles(lambda r, l, u: model(u, r), msi, lr, sf, 256, 128)


def _otias(e, weights, repo, device):
    """OTIAS: one class per benchmark, model(MSI, bicubic LR, LR) on 64-pixel tiles."""
    _on_path(repo)
    from model import otias as M
    cls = {"cave_x4": M.otias_c_x4, "cave_x8": M.otias_c_x8,
           "harvard_x4": M.otias_h_x4, "harvard_x8": M.otias_h_x8}[e["bench"]]
    model = _load(cls(n_select_bands=3, n_bands=31, feat_dim=128, guide_dim=128, sz=64), weights, device)
    sf = int(e["bench"][-1])
    return lambda msi, lr: _padded_tiles(lambda r, l, u: model(r, u, l), msi, lr, sf, 64, 64)


def _specsolver(e, weights, repo, device):
    """SpecSolver: model(coord, bicubic LR, MSI) on the whole image; coord spans the image."""
    _on_path(repo)
    cave = e["bench"].startswith("cave")
    if cave:
        from Model.SpecSolver import Modelcave as Net
        kw = dict(n_hidden=64, fun_dim=128)
    else:
        from Model.SpecSolver import Modelharvard as Net
        kw = dict(n_hidden=128, fun_dim=96)
    from utils.utils import make_coord
    size = 512 if cave else 1000
    model = _load(Net(n_layers=1, dropout=0.0, n_head=8, mlp_ratio=1, out_dim=31,
                      slice_num=64, ref=8, H=size, W=size, **kw), weights, device)

    def fwd(msi, lr):
        coord = make_coord(tuple(msi.shape[-2:]), flatten=False).unsqueeze(0).to(msi.device)
        return _first(model(coord, _up(lr, msi.shape[-2:]), msi))
    return fwd


def _s3o(e, weights, repo, device):
    """S3O: model(None, bicubic LR, MSI); CAVE whole image, Harvard on 512-pixel tiles."""
    _on_path(repo)
    from models.s3o_models import S3OCaveModel, S3OHarvardModel
    if e["bench"].startswith("cave"):
        model = _load(S3OCaveModel(n_hidden=64, mlp_ratio=1, out_dim=31, H=512, W=512, spec_dim=16),
                      weights, device)
        return lambda msi, lr: _first(model(None, _up(lr, msi.shape[-2:]), msi))
    # A whole 1000x1000 Harvard forward exceeds 24 GB; the weights do not depend on H, W.
    model = _load(S3OHarvardModel(n_layers=1, n_hidden=64, mlp_ratio=1, out_dim=31, H=512, W=512,
                                  spec_dim=16), weights, device)
    sf = int(e["bench"][-1])
    return lambda msi, lr: _padded_tiles(lambda r, l, u: model(None, u, r), msi, lr, sf, 512, 256)


BUILDERS = {
    "edsr": _lso_family, "edsr_adapter_gaussian": _lso_family, "lso": _lso_family,
    "lformer": _efficient_mif, "mimo": _efficient_mif, "feinfn": _efficient_mif,
    "knlconv": _knlconv, "otias": _otias, "specsolver": _specsolver, "s3o": _s3o,
}


def build(weights: str, repo: str | None = None, device="cpu"):
    """Return (fwd, manifest entry) for a released checkpoint."""
    e = entry(weights)
    if e["family"] not in BUILDERS:
        raise ValueError(f"{e['file']} is not a fusion backbone (family {e['family']!r})")
    if repo is None and e["family"] in CODE:
        repo = os.path.join(THIRD_PARTY, CODE[e["family"]])
    return BUILDERS[e["family"]](e, weights, repo, torch.device(device)), e
