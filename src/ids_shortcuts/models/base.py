"""The model interface every model implements.

Models receive **already-preprocessed** data (no identifier columns, already
scaled with train-only statistics) through a ``TrainView``, which has no test
data. They never fit scalers. A model may filter its own training rows (e.g. the
autoencoder trains on benign rows only), but must still return a full
``(n, n_classes)`` probability matrix from ``predict_proba``.
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd


@dataclass
class TrainView:
    X_train: pd.DataFrame
    y_train: pd.Series  # int codes into class_names
    X_val: pd.DataFrame
    y_val: pd.Series
    feature_names: list[str]
    class_names: list[str]
    benign_index: int
    label_mode: str  # "binary" | "multiclass"

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


@dataclass
class FitInfo:
    n_iterations: int | None = None  # boosting rounds / epochs actually run
    best_val_score: float | None = None  # on val, e.g. macro-F1 for early stopping
    extra: dict = field(default_factory=dict)  # anything worth logging (e.g. chosen threshold)


class BaseModel(ABC):
    name: ClassVar[str] = "base"  # set by @register
    is_stub: ClassVar[bool] = False
    owner: ClassVar[str] = ""
    # Tiny, fast params used by tests/test_model_contract.py (e.g. few trees/epochs).
    smoke_params: ClassVar[dict] = {}

    def __init__(self, params: dict | None = None, seed: int = 0, device: str = "cpu"):
        self.params = dict(params or {})
        self.seed = int(seed)
        self.device = device
        self.n_classes_: int | None = None
        self.class_names_: list[str] | None = None
        self.feature_names_: list[str] | None = None

    @abstractmethod
    def fit(self, train: TrainView) -> FitInfo: ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return shape (n, n_classes), rows summing to 1. Binary -> (n, 2), col 1 = attack."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def feature_importance(self) -> pd.Series | None:
        """Optional native importance, indexed by feature name."""
        return None

    def _remember(self, train: TrainView) -> None:
        """Call at the start of fit() to store class/feature info."""
        self.n_classes_ = train.n_classes
        self.class_names_ = list(train.class_names)
        self.feature_names_ = list(train.feature_names)

    # Default persistence: pickle the whole object. Override for torch/xgboost native formats.
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "model.pkl", "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> BaseModel:
        with open(Path(path) / "model.pkl", "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} holds {type(obj).__name__}, not {cls.__name__}")
        return obj


class StubModel(BaseModel):
    """Base for not-yet-implemented models: registered, but every call raises."""

    is_stub: ClassVar[bool] = True
    issue_hint: ClassVar[str] = ""

    def _not_implemented(self):
        raise NotImplementedError(
            f"Model '{self.name}' is a stub. Owner: {self.owner}. {self.issue_hint}".strip()
        )

    def fit(self, train: TrainView) -> FitInfo:
        self._not_implemented()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._not_implemented()
