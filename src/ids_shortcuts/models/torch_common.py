"""Shared training code for the supervised torch classifiers (1D-CNN, FT-Transformer).

``TorchClassifier`` implements ``fit`` / ``predict_proba`` / ``save`` / ``load`` once; a
subclass only sets ``DEFAULTS``, builds its network in ``build_network`` and declares
``search_space``. Training follows the MLP (#2) so results are comparable:

- class-weighted cross-entropy, weights ``n / (k * count_c)`` from train labels only
  (``k`` = classes present in train; absent classes get weight 0)
- Adam (subclasses may override ``make_optimizer``), shuffled mini-batches from a seeded generator
- the training set is moved to the device once and batches are sliced from a seeded
  permutation (same order as a shuffled ``DataLoader`` with that generator, without its
  per-row collation cost, which dominated GPU epochs)
- on CUDA, forward passes run under bfloat16 autocast (``amp``, default on); CPU runs stay
  float32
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

from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView

TRAINING_DEFAULTS: dict = {
    "lr": 0.003,
    "batch_size": 1024,
    "max_epochs": 50,
    "patience": 5,
    "amp": True,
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


def _autocast(device: str, enabled: bool):
    """bfloat16 autocast on CUDA when enabled; a no-op context otherwise."""
    on_cuda = str(device).startswith("cuda")
    return torch.autocast(
        device_type="cuda" if on_cuda else "cpu", dtype=torch.bfloat16, enabled=enabled and on_cuda
    )


@torch.no_grad()
def batched_logits(
    net: nn.Module, X: torch.Tensor, batch_size: int, device: str, amp: bool = False
) -> torch.Tensor:
    net.eval()
    with _autocast(device, amp):
        out = [net(xb.to(device)).float().cpu() for xb in X.split(batch_size)]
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

    def make_optimizer(self, net: nn.Module, hp: dict) -> torch.optim.Optimizer:
        """Adam by default; override for a different optimizer (e.g. AdamW)."""
        return torch.optim.Adam(net.parameters(), lr=hp["lr"])

    def fit(self, train: TrainView) -> FitInfo:
        self._remember(train)
        hp = self.hp
        if hp["max_epochs"] < 1 or hp["patience"] < 1:
            raise ValueError("max_epochs and patience must be positive")

        torch.manual_seed(self.seed)
        X_train = _to_tensor(train.X_train).to(self.device)
        y_train = torch.tensor(train.y_train.to_numpy(), dtype=torch.long, device=self.device)
        X_val = _to_tensor(train.X_val)
        y_val = train.y_val.to_numpy()
        val_labels = np.unique(y_val)

        weights = balanced_class_weights(train.y_train.to_numpy(), train.n_classes)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=self.device))

        generator = torch.Generator()
        generator.manual_seed(self.seed)
        n_train, batch_size, amp = len(X_train), int(hp["batch_size"]), bool(hp["amp"])

        self.net = self.build_network(X_train.shape[1], train.n_classes).to(self.device)
        optimizer = self.make_optimizer(self.net, hp)

        best_score, best_state, best_epoch, stale = -1.0, None, 0, 0
        epochs_run = 0
        for epoch in range(1, hp["max_epochs"] + 1):
            epochs_run = epoch
            self.net.train()
            perm = torch.randperm(n_train, generator=generator).to(self.device)
            for idx in perm.split(batch_size):
                optimizer.zero_grad()
                with _autocast(self.device, amp):
                    loss = criterion(self.net(X_train[idx]), y_train[idx])
                loss.backward()
                optimizer.step()

            y_pred = batched_logits(self.net, X_val, batch_size, self.device, amp).argmax(1)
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
        hp = self.hp
        logits = batched_logits(
            self.net, _to_tensor(X), hp["batch_size"], self.device, bool(hp["amp"])
        )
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
