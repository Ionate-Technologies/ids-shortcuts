"""Permutation importance (#4): how much the test score drops when one feature is shuffled.

Model-agnostic. Each feature column of the preprocessed test matrix is shuffled ``n_repeats``
times (seeded), the model predicts again, and the drop in macro-F1 against the unshuffled
score is the importance. The drop in PR-AUC is reported as well, because macro-F1 at a fixed
argmax threshold can hide changes in ranking (see the temporal results). Nothing is refitted.

Shuffling one feature at a time understates the importance of features that are correlated
with others (the model can read the same signal elsewhere). The counterfactual tests (#6)
cover the joint case for the shortcut candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ids_shortcuts.eval.attribution.base import validate_frame
from ids_shortcuts.eval.metrics import compute_metrics


@dataclass
class PermutationImportance:
    n_repeats: int = 5
    seed: int = 0
    max_rows: int | None = None  # seeded test subsample, for slow models
    features: list[str] | None = None  # default: every feature
    name: str = field(default="permutation", init=False)

    def explain(self, model, bundle) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        X, y = bundle.X_test, bundle.y_test.to_numpy()
        if self.max_rows is not None and len(X) > self.max_rows:
            keep = np.sort(rng.choice(len(X), size=self.max_rows, replace=False))
            X, y = X.iloc[keep], y[keep]
        X = X.reset_index(drop=True)
        base = _score(model, X, y, bundle)

        rows = []
        for f in self.features or list(bundle.feature_names):
            drops_f1, drops_pr = [], []
            original = X[f].to_numpy().copy()
            for _ in range(self.n_repeats):
                X[f] = rng.permutation(original)
                s = _score(model, X, y, bundle)
                drops_f1.append(base["macro_f1"] - s["macro_f1"])
                drops_pr.append(base["pr_auc"] - s["pr_auc"])
            X[f] = original
            rows.append(
                {
                    "feature": f,
                    "importance": float(np.mean(drops_f1)),
                    "method": self.name,
                    "class_name": "__all__",
                    "importance_std": float(np.std(drops_f1)),
                    "pr_auc_drop": float(np.mean(drops_pr)),
                    "pr_auc_drop_std": float(np.std(drops_pr)),
                    "macro_f1_original": base["macro_f1"],
                    "pr_auc_original": base["pr_auc"],
                    "n_repeats": self.n_repeats,
                    "n_rows": len(X),
                }
            )
        return validate_frame(pd.DataFrame(rows), bundle.feature_names)


def _score(model, X, y, bundle) -> dict:
    return compute_metrics(
        y,
        model.predict_proba(X),
        bundle.class_names,
        bundle.benign_index,
        unseen_class_names=bundle.meta.get("classes_unseen_in_train", ()),
    )
