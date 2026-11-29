"""Train-only preprocessing: inf -> NaN, median imputation, standard scaling.

The ``Preprocessor`` is fitted **once**, on ``X_train`` only, by ``runner.py``.
Models receive already-transformed DataFrames and never get the preprocessor
object, so they can't refit it on val or test. A second ``fit`` raises.

Changing this file needs the other maintainer's explicit OK (CONTRIBUTING.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class PreprocessorAlreadyFitted(RuntimeError):
    pass


class Preprocessor:
    def __init__(self) -> None:
        self._fitted = False
        self.columns_: list[str] = []
        self.categorical_: list[str] = []
        self.categories_: dict[str, dict] = {}
        self.medians_: pd.Series | None = None
        self.means_: pd.Series | None = None
        self.stds_: pd.Series | None = None

    @property
    def fitted(self) -> bool:
        return self._fitted

    def fit(self, X_train: pd.DataFrame) -> Preprocessor:
        if self._fitted:
            raise PreprocessorAlreadyFitted("Preprocessor is fit once, on train only.")
        self.columns_ = list(X_train.columns)
        self.categorical_ = [
            c for c in self.columns_ if not pd.api.types.is_numeric_dtype(X_train[c])
        ]
        for c in self.categorical_:  # ordinal codes learned on train; unknown -> -1
            cats = pd.Index(sorted(X_train[c].dropna().astype(str).unique()))
            self.categories_[c] = {v: i for i, v in enumerate(cats)}
        X = self._encode_and_clean(X_train)
        self.medians_ = X.median()
        X = X.fillna(self.medians_)
        self.means_ = X.mean()
        stds = X.std(ddof=0)
        self.stds_ = stds.where(stds > 0, 1.0)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Preprocessor.transform called before fit")
        if list(X.columns) != self.columns_:
            raise ValueError("column mismatch between fit and transform")
        X = self._encode_and_clean(X).fillna(self.medians_)
        return ((X - self.means_) / self.stds_).astype(np.float32)

    def _encode_and_clean(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.categorical_:
            X[c] = X[c].astype(str).map(self.categories_[c]).fillna(-1)
        X = X.astype(np.float64)
        return X.replace([np.inf, -np.inf], np.nan)


def apply_preprocessing(bundle):
    """Fit on bundle.X_train, transform all three splits. Returns (bundle, preprocessor)."""
    pre = Preprocessor().fit(bundle.X_train)
    bundle.X_train = pre.transform(bundle.X_train)
    bundle.X_val = pre.transform(bundle.X_val)
    bundle.X_test = pre.transform(bundle.X_test)
    return bundle, pre
