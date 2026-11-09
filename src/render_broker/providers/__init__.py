"""GPU providers. Each one can search offers, launch machines and destroy them."""
from __future__ import annotations

from ..config import Config
from .base import LaunchSpec, Provider
from .local import LocalProvider
from .runpod import RunPodProvider
from .salad import SaladProvider
from .vast import VastProvider

_CLASSES = {"vast": VastProvider, "runpod": RunPodProvider, "salad": SaladProvider, "local": LocalProvider}
_INSTANCES: dict[str, Provider] = {}


def get_provider(name: str, cfg: Config) -> Provider:
    if name not in _INSTANCES:
        if name not in _CLASSES:
            raise ValueError(f"unknown provider {name}")
        _INSTANCES[name] = _CLASSES[name](cfg)
    return _INSTANCES[name]


def enabled_providers(cfg: Config) -> list[Provider]:
    out = []
    for n in cfg.providers:
        p = get_provider(n, cfg)
        if p.can_launch():
            out.append(p)
    return out


__all__ = ["Provider", "LaunchSpec", "get_provider", "enabled_providers"]
