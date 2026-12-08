"""Trivial baselines. They give a floor for every metric and smoke-test the harness."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView
from ids_shortcuts.models.registry import register


class _PriorModel(BaseModel):
    @classmethod
    def search_space(cls, trial) -> dict:
        """Nothing to tune. Trials still run, so dummies spend the same HPO budget."""
        return {}

    def fit(self, train: TrainView) -> FitInfo:
        self._remember(train)
        counts = np.bincount(train.y_train.to_numpy(), minlength=train.n_classes)
        self.prior_ = counts / counts.sum()
        return FitInfo(extra={"class_prior": self.prior_.round(4).tolist()})


@register("dummy_majority")
class MajorityModel(_PriorModel):
    """Predicts the train class prior for every row (argmax = majority class)."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.prior_, (len(X), 1))


@register("dummy_stratified")
class StratifiedModel(_PriorModel):
    """Samples a one-hot class per row from the train prior. Deterministic per (seed, n)."""

    smoke_params: ClassVar[dict] = {}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        draws = rng.choice(len(self.prior_), size=len(X), p=self.prior_)
        out = np.zeros((len(X), len(self.prior_)))
        out[np.arange(len(X)), draws] = 1.0
        return out
