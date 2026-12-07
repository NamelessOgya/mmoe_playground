from __future__ import annotations

from typing import Any

from .architectures import (
    AdaTTTwoTower,
    DSelectKTwoTower,
    HoMETwoTower,
    MMoETwoTower,
    MVKETwoTower,
    PLETwoTower,
    SNRTwoTower,
    STEMTwoTower,
    SharedBottomTwoTower,
    YouTubeMMoETwoTower,
)
from .base import BaseMTLTwoTower, ModelOutput

MODEL_REGISTRY: dict[str, type[BaseMTLTwoTower]] = {
    "shared_bottom": SharedBottomTwoTower,
    "mmoe": MMoETwoTower,
    "snr": SNRTwoTower,
    "youtube_mmoe": YouTubeMMoETwoTower,
    "ple": PLETwoTower,
    "dselect_k": DSelectKTwoTower,
    "mvke": MVKETwoTower,
    "adatt": AdaTTTwoTower,
    "stem": STEMTwoTower,
    "home": HoMETwoTower,
}


def build_model(model_name: str, **kwargs: Any) -> BaseMTLTwoTower:
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise KeyError(f"Unknown model '{model_name}'. Available: {available}")
    return MODEL_REGISTRY[model_name](**kwargs)


__all__ = [
    "BaseMTLTwoTower",
    "ModelOutput",
    "MODEL_REGISTRY",
    "build_model",
]
