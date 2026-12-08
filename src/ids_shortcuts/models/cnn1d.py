"""1D-CNN over the feature vector treated as a sequence (torch).

The preprocessed feature vector (``n_features`` values) is read as a 1-channel sequence:

    Conv1d(1 -> c1, k) -> ReLU -> MaxPool(2)
    Conv1d(c1 -> c2, k) -> ReLU -> MaxPool(2)
    Flatten -> Dropout -> Linear(-> hidden) -> ReLU -> Dropout -> Linear(-> n_classes)

Tabular features have no natural order, so the convolution only shares weights across
neighbouring columns in the dataset's column order. We keep this model because 1D-CNNs on
flow features are a common baseline in the IDS literature, not because the inductive bias
fits. The layers are flattened (no global pooling), so the head still knows which column
each activation came from.

Training (class weights, early stopping on val macro-F1, seeding, persistence) is shared
with the FT-Transformer in ``models/torch_common.py`` and matches the MLP.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn

from ids_shortcuts.models.registry import register
from ids_shortcuts.models.torch_common import TorchClassifier

if TYPE_CHECKING:
    from optuna.trial import Trial


class CNN1DNetwork(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        channels: list[int],
        kernel_size: int,
        hidden_size: int,
        dropout: float,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd (keeps the sequence length)")
        layers: list[nn.Module] = []
        in_ch, length = 1, n_features
        for out_ch in channels:
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
            ]
            if length >= 2:  # pool only while there is something to pool
                layers.append(nn.MaxPool1d(2))
                length //= 2
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch * length, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.unsqueeze(1)))


@register("cnn1d")
class CNN1DModel(TorchClassifier):
    owner = "Devaansh"

    DEFAULTS: ClassVar[dict] = {
        "channels": [32, 64],
        "kernel_size": 3,
        "hidden_size": 128,
        "dropout": 0.2,
    }
    smoke_params: ClassVar[dict] = {"channels": [8, 16], "max_epochs": 3, "patience": 2}

    @classmethod
    def search_space(cls, trial: Trial) -> dict:
        width = trial.suggest_categorical("width", [16, 32, 64])
        return {
            "channels": [width, 2 * width],
            "kernel_size": trial.suggest_categorical("kernel_size", [3, 5]),
            "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4, step=0.1),
            "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048]),
        }

    def build_network(self, n_features: int, n_classes: int) -> nn.Module:
        hp = self.hp
        return CNN1DNetwork(
            n_features=n_features,
            n_classes=n_classes,
            channels=list(hp["channels"]),
            kernel_size=int(hp["kernel_size"]),
            hidden_size=int(hp["hidden_size"]),
            dropout=float(hp["dropout"]),
        )
