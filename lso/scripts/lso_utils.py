import os
from os.path import exists

import torch

DEFAULT_LSO_ARGS = {
    "num_token": 8,
    "num_basis": 24,
    "width": 64,
    "patch_size": 4,
    "n_resblocks": 4,
    "guide_dim": 128,
}

CAVE_CONFIG = {
    "cave_x4": {"n_bands": 31, "image_size": 512, "n_bands_rgb": 3, "sf": 4},
    "cave_x8": {"n_bands": 31, "image_size": 512, "n_bands_rgb": 3, "sf": 8},
    "cave_x12": {"n_bands": 31, "image_size": 512, "n_bands_rgb": 3, "sf": 12},
    "cave_x16": {"n_bands": 31, "image_size": 512, "n_bands_rgb": 3, "sf": 16},
    "cave_x32": {"n_bands": 31, "image_size": 512, "n_bands_rgb": 3, "sf": 32},
}

HARVARD_CONFIG = {
    "Harvard_x4": {"n_bands": 31, "image_size": 1000, "n_bands_rgb": 3, "sf": 4},
    "Harvard_x8": {"n_bands": 31, "image_size": 1000, "n_bands_rgb": 3, "sf": 8},
}


def add_lso_args(parser):
    parser.add_argument("--num_token", type=int, default=None)
    parser.add_argument("--num_basis", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--n_resblocks", type=int, default=None)
    parser.add_argument("--guide_dim", type=int, default=None)
    parser.add_argument("--use_flat_ttt_head", action="store_true", default=False)
    parser.add_argument("--use_ttt_adapter", action="store_true", default=False)
    parser.add_argument("--ttt_adapter_type", type=str, default="spectral", choices=["spectral", "lact_window", "vittt", "vittt_lact"])
    parser.add_argument("--ttt_hidden", type=int, default=32)
    parser.add_argument("--ttt_head_dim", type=int, default=8)
    parser.add_argument("--ttt_vit_depth", type=int, default=1)
    parser.add_argument("--ttt_inner_lr", type=float, default=1.0)
    parser.add_argument("--ttt_kernel_size", type=int, default=7)
    parser.add_argument("--ttt_scale", type=float, default=0.05)
    parser.add_argument("--ttt_steps", type=int, default=0)
    parser.add_argument("--ttt_lr", type=float, default=1e-4)
    parser.add_argument(
        "--ttt_update_scope",
        type=str,
        default="adapter",
        choices=["adapter", "head", "adapter_head", "head_only", "all"],
        help="'head' keeps the old behavior: adapter + output head. Use 'head_only' for the output head only.",
    )
    parser.add_argument("--ttt_chunk_pixels", type=int, default=65536)
    parser.add_argument("--ttt_anchor_weight", type=float, default=0.0)
    parser.add_argument("--ttt_delta_weight", type=float, default=0.0)
    parser.add_argument("--ttt_weight_decay", type=float, default=0.0)
    parser.add_argument("--ttt_select_best", action="store_true", default=False)
    parser.add_argument("--ttt_accept_obs_improve", action="store_true", default=False)
    parser.add_argument("--ttt_log", action="store_true", default=False)
    parser.add_argument("--ttt_lact_window_size", type=int, default=8)
    parser.add_argument("--ttt_lact_depth", type=int, default=2)
    parser.add_argument("--ttt_lact_inter_multi", type=float, default=1.0)
    parser.add_argument("--ttt_lact_shift_windows", action="store_true", default=False)
    parser.add_argument("--ttt_lact_use_muon", action="store_true", default=False)
    parser.add_argument("--ttt_lact_muon_steps", type=int, default=5)
    parser.add_argument("--use_obs_loss", action="store_true", default=False)
    parser.add_argument("--ttt_obs_weight", type=float, default=0.01)
    parser.add_argument("--spectral_response_path", type=str, default=None)
    parser.add_argument("--learn_spectral_response", action="store_true", default=False)


def fill_lso_defaults(opt):
    for key, value in DEFAULT_LSO_ARGS.items():
        if getattr(opt, key, None) is None:
            setattr(opt, key, value)
    return opt


def apply_dataset_config(opt, dataset_config):
    cfg = dataset_config[opt.dataset]
    opt.n_bands = cfg["n_bands"]
    opt.image_size = cfg["image_size"]
    opt.n_bands_rgb = cfg["n_bands_rgb"]
    opt.sf = cfg["sf"]
    return opt


def get_device(gpu="0"):
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if gpu is None or str(gpu) == "":
        return torch.device("cuda")
    return torch.device(f"cuda:{str(gpu).split(',')[0]}")


def build_lso_model(opt, device):
    from model.LSO import LSOModel

    model = LSOModel(
        args=opt,
        bilinear=True,
        n_select_bands=opt.n_bands_rgb,
        n_bands=opt.n_bands,
        sf=opt.sf,
    )
    return model.to(device)


def normalize_state_dict(state_dict):
    out = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        if key.startswith("model."):
            key = key[len("model."):]
        out[key] = value
    return out


def load_lso_checkpoint(checkpoint_path, model, device):
    if not exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
        state_dict = checkpoint["model"]
    elif "model" in checkpoint:
        state_dict = checkpoint["model"].state_dict()
    else:
        raise ValueError(f"Unknown checkpoint format. Keys: {list(checkpoint.keys())}")
    state_dict = normalize_state_dict(state_dict)
    result = model.load_state_dict(state_dict, strict=False)
    allowed_missing = []
    allowed_unexpected = []
    if hasattr(model, "residual_gamma"):
        allowed_missing.append("residual_gamma")
    if getattr(model, "use_ttt_adapter", False):
        allowed_missing.append("ttt_adapter.")
    if getattr(model, "learn_spectral_response", False):
        allowed_missing.append("spectral_response_logits")

    unexpected = [
        key for key in result.unexpected_keys
        if not any(key.startswith(prefix) for prefix in allowed_unexpected)
    ]
    missing = [
        key for key in result.missing_keys
        if not any(key.startswith(prefix) for prefix in allowed_missing)
    ]
    if unexpected or missing:
        raise RuntimeError(
            f"Incompatible checkpoint. missing={missing}, unexpected={unexpected}"
        )
    if result.missing_keys:
        print(f"Initialized missing weights from defaults: {result.missing_keys}")
    return checkpoint.get("epoch"), checkpoint


def save_lso_checkpoint(path, model, epoch, model_name, config, source_checkpoint=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "model_name": model_name,
            "config": dict(config),
            "source_checkpoint": source_checkpoint,
        },
        path,
    )
