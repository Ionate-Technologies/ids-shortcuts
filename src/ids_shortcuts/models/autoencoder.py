"""Autoencoder anomaly detector trained on benign traffic only (torch).

- ``fit`` keeps only the benign rows of ``X_train`` (``y_train == benign_index``) and trains
  a symmetric MLP autoencoder to reconstruct them (MSE). Attack rows never touch the weights.
- Early stopping uses the reconstruction loss on the **benign validation rows**, so weight
  training stays unsupervised.
- The anomaly score is ``log1p(mean squared reconstruction error)``. It is mapped to
  ``P(attack) = sigmoid(slope * (score - threshold))`` using the **validation** set only:
  the threshold is the score cut that maximises val binary macro-F1, and the slope comes
  from a balanced one-feature logistic fit. If validation has no attack rows, the threshold
  falls back to the 99th percentile of the benign validation scores. Test data is never used.
- ``predict_proba`` returns ``(n, n_classes)``. Binary: ``[P(benign), P(attack)]``.
  Multiclass: ``P(attack)`` is spread uniformly over the non-benign classes, because the
  autoencoder cannot tell attack types apart. Argmax then picks benign or the first attack
  class, so multiclass macro-F1 is not meaningful for this model, and ``gen_configs.py``
  only generates binary configs for it.

Batching and bf16 autocast follow ``models/torch_common.py``.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch import nn

from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView
from ids_shortcuts.models.registry import register
from ids_shortcuts.models.torch_common import TRAINING_DEFAULTS, _autocast, _to_tensor

if TYPE_CHECKING:
    from optuna.trial import Trial


class AutoencoderNetwork(nn.Module):
    def __init__(self, n_features: int, hidden_sizes: list[int], dropout: float):
        super().__init__()
        sizes = [n_features, *hidden_sizes]

        def stack(dims: list[int], last_activation: bool) -> nn.Sequential:
            layers: list[nn.Module] = []
            for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
                layers.append(nn.Linear(a, b))
                if i < len(dims) - 2 or last_activation:
                    layers += [nn.ReLU(), nn.Dropout(dropout)]
            return nn.Sequential(*layers)

        self.encoder = stack(sizes, last_activation=True)
        self.decoder = stack(sizes[::-1], last_activation=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@register("autoencoder")
class AutoencoderModel(BaseModel):
    owner = "Devaansh"

    DEFAULTS: ClassVar[dict] = {"hidden_sizes": [64, 16], "dropout": 0.0, "lr": 1e-3}
    smoke_params: ClassVar[dict] = {"hidden_sizes": [8, 4], "max_epochs": 3, "patience": 2}

    @classmethod
    def search_space(cls, trial: Trial) -> dict:
        width = trial.suggest_categorical("width", [32, 64, 128])
        return {
            "hidden_sizes": [width, trial.suggest_categorical("bottleneck", [4, 8, 16, 32])],
            "dropout": trial.suggest_float("dropout", 0.0, 0.3, step=0.1),
            "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048]),
        }

    @property
    def hp(self) -> dict:
        return {**TRAINING_DEFAULTS, **self.DEFAULTS, **self.params}

    def _build(self, n_features: int) -> AutoencoderNetwork:
        hp = self.hp
        return AutoencoderNetwork(n_features, list(hp["hidden_sizes"]), float(hp["dropout"]))

    @torch.no_grad()
    def _scores(self, X: torch.Tensor) -> np.ndarray:
        """log1p(per-row MSE) in batches."""
        hp = self.hp
        self.net.eval()
        out = []
        with _autocast(self.device, bool(hp["amp"])):
            for xb in X.split(int(hp["batch_size"])):
                xb = xb.to(self.device)
                err = ((self.net(xb).float() - xb) ** 2).mean(dim=1)
                out.append(err.cpu())
        return np.log1p(torch.cat(out).numpy()) if out else np.empty(0, dtype=np.float32)

    def fit(self, train: TrainView) -> FitInfo:
        self._remember(train)
        self.benign_index_ = int(train.benign_index)
        hp = self.hp
        if hp["max_epochs"] < 1 or hp["patience"] < 1:
            raise ValueError("max_epochs and patience must be positive")

        benign_train = train.y_train.to_numpy() == self.benign_index_
        if not benign_train.any():
            raise ValueError("autoencoder needs benign rows in train")
        torch.manual_seed(self.seed)
        X_train = _to_tensor(train.X_train[benign_train]).to(self.device)
        X_val = _to_tensor(train.X_val)
        y_val_attack = (train.y_val.to_numpy() != self.benign_index_).astype(int)
        X_val_benign = X_val[torch.from_numpy(y_val_attack == 0)]

        generator = torch.Generator()
        generator.manual_seed(self.seed)
        n_train, batch_size, amp = len(X_train), int(hp["batch_size"]), bool(hp["amp"])
        self.net = self._build(X_train.shape[1]).to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=hp["lr"])

        best_loss, best_state, best_epoch, stale, epochs_run = np.inf, None, 0, 0, 0
        for epoch in range(1, hp["max_epochs"] + 1):
            epochs_run = epoch
            self.net.train()
            perm = torch.randperm(n_train, generator=generator).to(self.device)
            for idx in perm.split(batch_size):
                optimizer.zero_grad()
                xb = X_train[idx]
                with _autocast(self.device, amp):
                    loss = nn.functional.mse_loss(self.net(xb).float(), xb)
                loss.backward()
                optimizer.step()

            ref = X_val_benign if len(X_val_benign) else X_train[:batch_size].cpu()
            val_loss = float(np.expm1(self._scores(ref)).mean())
            if val_loss < best_loss:
                best_loss, best_state, best_epoch, stale = (
                    val_loss,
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

        # Calibrate score -> P(attack) on validation only.
        val_scores = self._scores(X_val)
        if 0 < y_val_attack.sum() < len(y_val_attack):
            # Threshold: the val score cut that maximises val binary macro-F1.
            # Slope: from a balanced logistic fit (kept positive: higher error = attack).
            cuts = np.unique(np.quantile(val_scores, np.linspace(0.005, 0.995, 199)))
            f1s = [
                f1_score(y_val_attack, (val_scores > c).astype(int), average="macro") for c in cuts
            ]
            threshold = float(cuts[int(np.argmax(f1s))])
            lr = LogisticRegression(class_weight="balanced")
            lr.fit(val_scores.reshape(-1, 1), y_val_attack)
            slope = float(lr.coef_[0, 0])
            if slope <= 0:
                slope = 1.0 / (float(val_scores.std()) or 1.0)
            self.coef_, self.intercept_ = slope, -slope * threshold
            calibration = "val_macro_f1_threshold"
        else:
            benign = val_scores[y_val_attack == 0] if len(val_scores) else np.zeros(1)
            threshold = float(np.quantile(benign, 0.99))
            scale = float(benign.std()) or 1.0
            self.coef_, self.intercept_ = 1.0 / scale, -threshold / scale
            calibration = "benign_p99_on_val"
        return FitInfo(
            n_iterations=epochs_run,
            best_val_score=float(best_loss),
            extra={
                "best_epoch": best_epoch,
                "n_benign_train_rows": int(benign_train.sum()),
                "calibration": calibration,
                "threshold_score": float(-self.intercept_ / self.coef_) if self.coef_ else None,
            },
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n_classes = self.n_classes_
        if len(X) == 0:
            return np.empty((0, n_classes), dtype=np.float32)
        z = self.coef_ * self._scores(_to_tensor(X)) + self.intercept_
        p_attack = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        proba = np.empty((len(X), n_classes), dtype=np.float64)
        proba[:] = (p_attack / (n_classes - 1))[:, None]
        proba[:, self.benign_index_] = 1.0 - p_attack
        return proba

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
                "benign_index": self.benign_index_,
                "coef": self.coef_,
                "intercept": self.intercept_,
            },
            path / "model.pt",
        )

    @classmethod
    def load(cls, path: Path) -> AutoencoderModel:
        ckpt = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True)
        obj = cls(params=ckpt["params"], seed=ckpt["seed"], device="cpu")
        obj.n_classes_ = ckpt["n_classes"]
        obj.class_names_ = ckpt["class_names"]
        obj.feature_names_ = ckpt["feature_names"]
        obj.benign_index_ = ckpt["benign_index"]
        obj.coef_, obj.intercept_ = ckpt["coef"], ckpt["intercept"]
        obj.net = obj._build(len(obj.feature_names_))
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.net.eval()
        return obj
