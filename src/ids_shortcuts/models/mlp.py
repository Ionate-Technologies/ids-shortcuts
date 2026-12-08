"""Multi-layer perceptron (torch, CPU-runnable).
The network uses configurable fully connected hidden layers
with ReLU activations and dropout.

Class imbalance is handled using balanced class weights
computed exclusively from training class frequencies.

Training uses the Adam optimizer and weighted cross-entropy
loss, with early stopping based on validation macro-F1.
The best-performing model weights are restored after training.

Torch and NumPy are seeded for reproducibility.
Training supports both CPU and CUDA devices.

Batched inference uses softmax to return probabilities
for binary and multiclass classification.

Model persistence uses torch.save and torch.load with
the state_dict, hyperparameters, and dataset metadata.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from optuna.trial import Trial

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView
from ids_shortcuts.models.registry import register


class MLPNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_sizes: list[int],
        n_classes: int,
        dropout: float,
    ):
        super().__init__()

        layers = []
        in_features = input_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            in_features = hidden_size

        layers.append(nn.Linear(in_features, n_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@register("mlp")
class MLPModel(BaseModel):
    owner = "Chirag"

    smoke_params: ClassVar[dict] = {
        "max_epochs": 5,
        "patience": 2,
    }

    @classmethod
    def search_space(cls, trial: Trial) -> dict:
        hidden_width = trial.suggest_categorical("hidden_width", [64, 128, 256])

        return {
            "hidden_sizes": [hidden_width, hidden_width // 2],
            "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4, step=0.1),
            # >=512: smaller batches make one CIC-IDS2017 trial take hours on CPU
            "batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048]),
        }

    def fit(self, train: TrainView) -> FitInfo:

        # 1. Remember dataset information
        self._remember(train)

        # 2. Extract hyperparameters
        hidden_sizes = self.params.get("hidden_sizes", [128, 64])
        dropout = self.params.get("dropout", 0.2)
        lr = self.params.get("lr", 0.003)
        batch_size = self.params.get("batch_size", 1024)
        max_epochs = self.params.get("max_epochs", 50)
        patience = self.params.get("patience", 5)

        # 3. Set random seeds
        torch.manual_seed(self.seed)

        # 4. Convert data into tensors
        X_train = torch.tensor(
            train.X_train.to_numpy(),
            dtype=torch.float32,
        )

        y_train = torch.tensor(
            train.y_train.to_numpy(),
            dtype=torch.long,
        )

        X_val = torch.tensor(
            train.X_val.to_numpy(),
            dtype=torch.float32,
        )

        y_val = torch.tensor(
            train.y_val.to_numpy(),
            dtype=torch.long,
        )

        # 5. Calculate balanced class weights
        class_counts = np.bincount(
            train.y_train.to_numpy(),
            minlength=train.n_classes,
        )

        present = class_counts > 0

        class_weights = np.zeros(
            train.n_classes,
            dtype=np.float32,
        )

        class_weights[present] = len(y_train) / (present.sum() * class_counts[present])

        class_weights = torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=self.device,
        )

        # 6. Create training DataLoader
        train_dataset = TensorDataset(X_train, y_train)

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )

        # 7. Initialize neural network
        self.model = MLPNetwork(
            input_dim=X_train.shape[1],
            hidden_sizes=hidden_sizes,
            n_classes=train.n_classes,
            dropout=dropout,
        ).to(self.device)

        # 8. Initialize loss function and optimizer
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
        )

        # 9. Initialize early stopping variables
        best_val_score = -1.0
        best_state = None
        epochs_without_improvement = 0

        if max_epochs < 1 or patience < 1:
            raise ValueError("max_epochs and patience must be positive")

        n_iterations = 0
        # 10. Training loop
        for epoch in range(max_epochs):
            n_iterations = epoch + 1

            self.model.train()

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()

            # 11. Validation
            self.model.eval()

            val_predictions = []

            with torch.no_grad():
                for X_batch in X_val.split(batch_size):
                    logits = self.model(X_batch.to(self.device))
                    predictions = logits.argmax(dim=1)
                    val_predictions.append(predictions.cpu())

            y_pred = torch.cat(val_predictions).numpy()

            val_score = f1_score(
                y_val.numpy(),
                y_pred,
                labels=np.unique(y_val.numpy()),
                average="macro",
                zero_division=0,
            )

            # 12. Early stopping
            if val_score > best_val_score:
                best_val_score = val_score
                best_state = deepcopy(self.model.state_dict())
                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

                if epochs_without_improvement >= patience:
                    break

        # 13. Restore best model
        self.model.load_state_dict(best_state)
        self.model.eval()

        # 14. Return training information
        return FitInfo(
            n_iterations=n_iterations,
            best_val_score=float(best_val_score),
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.model.eval()

        batch_size = self.params.get("batch_size", 1024)

        X_tensor = torch.tensor(
            X.to_numpy(),
            dtype=torch.float32,
        )

        if len(X_tensor) == 0:
            return np.empty((0, self.n_classes_), dtype=np.float32)

        probabilities = []

        with torch.no_grad():
            for X_batch in X_tensor.split(batch_size):
                X_batch = X_batch.to(self.device)

                logits = self.model(X_batch)

                proba = torch.softmax(logits, dim=1)

                probabilities.append(proba.cpu())

        return torch.cat(probabilities, dim=0).numpy()

    def save(self, path: Path) -> None:

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "params": self.params,
                "seed": self.seed,
                "n_classes": self.n_classes_,
                "class_names": self.class_names_,
                "feature_names": self.feature_names_,
            },
            path / "model.pt",
        )

    @classmethod
    def load(cls, path: Path) -> MLPModel:

        checkpoint = torch.load(
            Path(path) / "model.pt",
            map_location="cpu",
            weights_only=True,
        )

        obj = cls(
            params=checkpoint["params"],
            seed=checkpoint["seed"],
            device="cpu",
        )

        obj.n_classes_ = checkpoint["n_classes"]
        obj.class_names_ = checkpoint["class_names"]
        obj.feature_names_ = checkpoint["feature_names"]

        obj.model = MLPNetwork(
            input_dim=len(obj.feature_names_),
            hidden_sizes=obj.params.get("hidden_sizes", [128, 64]),
            n_classes=obj.n_classes_,
            dropout=obj.params.get("dropout", 0.2),
        ).to(obj.device)

        obj.model.load_state_dict(checkpoint["state_dict"])
        obj.model.eval()

        return obj
