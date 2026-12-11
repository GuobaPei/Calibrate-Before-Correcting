"""Configuration loading and validation.

Configs are YAML. Every path in a config is either relative to the config
file itself or absolute on the user's machine -- nothing in this package
hard-codes a machine path. Any config key can be overridden on the command
line with ``--set a.b=value``.
"""

from __future__ import annotations

import os

import yaml

REQUIRED = ("scale", "bands", "degradation", "data")


def _deep_set(d: dict, dotted: str, value):
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def _coerce(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    return text


def load_config(path: str, overrides=()) -> dict:
    """Load a YAML config, apply ``--set`` overrides, and validate it."""
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        _deep_set(cfg, k.strip(), _coerce(v.strip()))

    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"config {path} is missing required keys: {missing}")

    # Resolve data paths relative to the config file, so a config remains
    # valid wherever the package is unpacked.
    base = os.path.dirname(path)
    dpath = cfg["data"].get("path")
    if dpath and not os.path.isabs(dpath):
        cfg["data"]["path"] = os.path.normpath(os.path.join(base, dpath))
    response = cfg.get("spectral_response", {})
    response_path = response.get("path")
    if response_path and not os.path.isabs(response_path):
        response["path"] = os.path.normpath(os.path.join(base, response_path))
        cfg["spectral_response"] = response
    cfg.setdefault("_config_path", path)
    return cfg


def describe(cfg: dict) -> str:
    d = cfg["degradation"]
    bits = [f"scale x{cfg['scale']}", f"{cfg['bands']} bands",
            f"degradation={d['family']}"]
    if d.get("gamma", 1.0) != 1.0:
        bits.append(f"gamma={d['gamma']}")
    bits.append(f"backbone={cfg.get('backbone', {}).get('kind', 'bicubic')}")
    return ", ".join(bits)
