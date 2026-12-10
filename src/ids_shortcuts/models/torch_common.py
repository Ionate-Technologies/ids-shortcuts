"""Shared training code for the supervised torch classifiers (1D-CNN, FT-Transformer).

``TorchClassifier`` implements ``fit`` / ``predict_proba`` / ``save`` / ``load`` once; a
subclass only sets ``DEFAULTS``, builds its network in ``build_network`` and declares
``search_space``. Training follows the MLP (#2) so results are comparable:

- class-weighted cross-entropy, weights ``n / (k * count_c)`` from train labels only
  (``k`` = classes present in train; absent classes get weight 0)
- Adam, shuffled mini-batches from a seeded generator
- early stopping on validation macro-F1 with ``patience``; best weights restored

CPU runs are bit-for-bit deterministic for a fixed seed. CUDA runs may differ slightly
between runs (non-deterministic kernels), so seeds are only compared on the same device.
"""

from __future__ import annotations

from abc import abstractmethod
from copy import deepcopy
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView

TRAINING_DEFAULTS: dict = {
    "lr": 0.003,
    "batch_size": 1024,
    "max_epochs": 50,
    "patience": 5,
}


def balanced_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """``n / (k * count_c)`` for classes present in ``y``; 0 for absent classes."""
    counts = np.bincount(y, minlength=n_classes)
    present = counts > 0
    weights = np.zeros(n_classes, dtype=np.float32)
    weights[present] = len(y) / (present.sum() * counts[present])
    return weights


def _to_tensor(X: pd.DataFrame) -> torch.Tensor:
    return torch.tensor(X.to_numpy(dtype=np.float32), dtype=torch.float32)


@torch.no_grad()
def batched_logits(net: nn.Module, X: torch.Tensor, batch_size: int, device: str) -> torch.Tensor:
    net.eval()
    out = [net(xb.to(device)).cpu() for xb in X.split(batch_size)]
    return torch.cat(out)


class TorchClassifier(BaseModel):
    """Base for supervised torch models. Subclasses define DEFAULTS and build_network."""

    DEFAULTS: ClassVar[dict] = {}

    @property
    def hp(self) -> dict:
        """Resolved hyperparameters: training defaults < model defaults < config params."""
        return {**TRAINING_DEFAULTS, **self.DEFAULTS, **self.params}

    @abstractmethod
    def build_network(self, n_features: int, n_classes: int) -> nn.Module: ...

    def fit(self, train: TrainView) -> FitInfo:
        self._remember(train)
        hp = self.hp
        if hp["max_epochs"] < 1 or hp["patience"] < 1:
            raise ValueError("max_epochs and patience must be positive")

        torch.manual_seed(self.seed)
        X_train, X_val = _to_tensor(train.X_train), _to_tensor(train.X_val)
        y_train = torch.tensor(train.y_train.to_numpy(), dtype=torch.long)
        y_val = train.y_val.to_numpy()
        val_labels = np.unique(y_val)

        weights = balanced_class_weights(train.y_train.to_numpy(), train.n_classes)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=self.device))

        generator = torch.Generator()
        generator.manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=hp["batch_size"],
            shuffle=True,
            generator=generator,
        )

        self.net = self.build_network(X_train.shape[1], train.n_classes).to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=hp["lr"])

        best_score, best_state, best_epoch, stale = -1.0, None, 0, 0
        epochs_run = 0
        for epoch in range(1, hp["max_epochs"] + 1):
            epochs_run = epoch
            self.net.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.net(xb.to(self.device)), yb.to(self.device))
                loss.backward()
                optimizer.step()

            y_pred = batched_logits(self.net, X_val, hp["batch_size"], self.device).argmax(1)
            score = f1_score(
                y_val, y_pred.numpy(), labels=val_labels, average="macro", zero_division=0
            )
            if score > best_score:
                best_score, best_state, best_epoch, stale = (
                    score,
                    deepcopy(self.net.state_dict()),
                    epoch,
                    0,
                )
            else:
                stale += 1
                if stale >= hp["patience"]:
                    break

        self.net.load_state_dict(best_state)
        self.net.eval()
        return FitInfo(
            n_iterations=epochs_run,
            best_val_score=float(best_score),
            extra={"best_epoch": best_epoch, "class_weights": weights.round(4).tolist()},
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.empty((0, self.n_classes_), dtype=np.float32)
        logits = batched_logits(self.net, _to_tensor(X), self.hp["batch_size"], self.device)
        return torch.softmax(logits, dim=1).numpy()

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "params": self.params,
                "seed": self.seed,
                "n_classes": self.n_classes_,
                "class_names": self.class_names_,
                "feature_names": self.feature_names_,
            },
            path / "model.pt",
        )

    @classmethod
    def load(cls, path: Path) -> TorchClassifier:
        ckpt = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True)
        obj = cls(params=ckpt["params"], seed=ckpt["seed"], device="cpu")
        obj.n_classes_ = ckpt["n_classes"]
        obj.class_names_ = ckpt["class_names"]
        obj.feature_names_ = ckpt["feature_names"]
        obj.net = obj.build_network(len(obj.feature_names_), obj.n_classes_)
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.net.eval()
        return obj
