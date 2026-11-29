"""Models. Importing this package registers every model module listed below."""

from __future__ import annotations

import importlib

from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView
from ids_shortcuts.models.registry import UNAVAILABLE, get_model, list_models, register

# Add new model modules here.
MODEL_MODULES: tuple[str, ...] = (
    "dummy",
    "xgb",
    "mlp",
    "cnn1d",
    "ft_transformer",
    "autoencoder",
)

for _m in MODEL_MODULES:
    try:
        importlib.import_module(f"ids_shortcuts.models.{_m}")
    except ImportError as e:  # optional extra not installed
        UNAVAILABLE[_m] = str(e)

__all__ = ["BaseModel", "FitInfo", "TrainView", "get_model", "list_models", "register"]
