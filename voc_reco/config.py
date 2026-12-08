"""Loads config.yaml once. ${NAME} values are filled from environment variables."""
import os
from pathlib import Path

import yaml

_cfg = None


def _expand(value):
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value


def load(path=None):
    global _cfg
    path = Path(path or os.environ.get("VOC_RECO_CONFIG", "config.yaml"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Copy config.example.yaml to config.yaml and edit it.")
    with open(path, encoding="utf-8") as f:
        _cfg = _expand(yaml.safe_load(f))
    return _cfg


def set_config(cfg):
    """Use an in-memory config (tests)."""
    global _cfg
    _cfg = cfg


def get():
    if _cfg is None:
        load()
    return _cfg


class _Cfg:
    def __getitem__(self, key):
        return get()[key]

    def get(self, key, default=None):
        return get().get(key, default)


CFG = _Cfg()
