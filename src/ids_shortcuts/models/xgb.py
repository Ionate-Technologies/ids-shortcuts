"""XGBoost baseline with balanced training sample weights.

Class imbalance is handled using balanced sample weights,
calculated as n / (k * count_c), where n is the number of
training samples, k is the number of observed training
classes, and count_c is the sample count for class c.
Weights are computed exclusively from training labels.

Training uses a fixed number of boosting rounds
(n_estimators) without early stopping. Validation data
is used only to report macro F1 after training.

A fixed n_jobs=4 is used to provide CPU parallelism
while supporting reproducible experiments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from optuna.trial import Trial

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView
from ids_shortcuts.models.registry import register


@register("xgb")
class XGBoostModel(BaseModel):
    """Handles class imbalance using balanced sample weights."""

    owner = "Chirag"

    smoke_params: ClassVar[dict] = {
        "n_estimators": 20,
        "max_depth": 3,
    }

    @classmethod
    def search_space(cls, trial: Trial) -> dict:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 40, 160, step=40),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }

    def fit(self, train: TrainView) -> FitInfo:

        # 1. Store class and feature information
        self._remember(train)

        # 2. Prepare hyperparameters
        params = dict(self.params)

        params["random_state"] = self.seed
        params["n_jobs"] = 4
        params["device"] = self.device
        params["tree_method"] = "hist"

        # 3. Handle missing training classes
        self.classes_, y_encoded = np.unique(
            train.y_train.to_numpy(),
            return_inverse=True,
        )

        n_classes = len(self.classes_)

        # Handle training data containing only one class
        self.model = None

        if n_classes == 1:
            n_iterations = 0

        else:
            # 4. Set classification objective
            if n_classes == 2:
                params["objective"] = "binary:logistic"
                params.pop("num_class", None)
            else:
                params["objective"] = "multi:softprob"
                params["num_class"] = n_classes

            # 5. Handle class imbalance
            weights = compute_sample_weight(
                class_weight="balanced",
                y=y_encoded,
            )

            # 6. Initialize the model
            self.model = XGBClassifier(**params)

            # 7. Train the model
            self.model.fit(
                train.X_train,
                y_encoded,
                sample_weight=weights,
            )

            # 8. Get actual boosting rounds
            n_iterations = self.model.get_booster().num_boosted_rounds()

        # 9. Calculate validation macro F1
        y_pred = self.predict(train.X_val)

        val_score = f1_score(
            train.y_val,
            y_pred,
            labels=np.unique(train.y_val),
            average="macro",
            zero_division=0,
        )

        # 10. Return training information
        return FitInfo(
            n_iterations=n_iterations,
            best_val_score=float(val_score),
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:

        # Create probability matrix for all expected classes
        probabilities = np.zeros(
            (len(X), self.n_classes_),
            dtype=float,
        )

        if self.model is None:
            probabilities[:, self.classes_[0]] = 1.0
        else:
            probabilities[:, self.classes_] = self.model.predict_proba(X)

        return probabilities

    def feature_importance(self) -> pd.Series:

        if self.model is None:
            return pd.Series(
                0.0,
                index=self.feature_names_,
            )

        importance = self.model.get_booster().get_score(importance_type="gain")

        return pd.Series(
            importance,
            dtype=float,
        ).reindex(
            self.feature_names_,
            fill_value=0.0,
        )
