"""Single-feature probes (#5): how well can one feature on its own separate the classes?

For every feature, a depth-limited decision tree is trained on that feature alone (train
split), then scored on the test split with ``eval.metrics.compute_metrics``, so the same
absent-class rules apply as for every results row. ``importance`` is the probe's test
macro-F1. A single feature that scores close to the full model is a red flag: the task can
be solved from one column, which is what a shortcut looks like.

The probe does not use a trained model, so ``explain`` ignores its ``model`` argument. It
depends only on the split (dataset, setup, label mode, seed). The tree uses balanced class
weights, so a feature can't score well by predicting only the majority class.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from ids_shortcuts.eval.attribution.base import validate_frame
from ids_shortcuts.eval.metrics import compute_metrics


@dataclass
class SingleFeatureProbe:
    max_depth: int = 3
    seed: int = 0
    max_train_rows: int | None = None  # seeded train subsample, for speed
    features: list[str] | None = None  # default: every feature
    name: str = field(default="single_feature_probe", init=False)

    def explain(self, model, bundle) -> pd.DataFrame:  # noqa: ARG002 (model unused, see docstring)
        rng = np.random.default_rng(self.seed)
        X_tr, y_tr = bundle.X_train, bundle.y_train.to_numpy()
        if self.max_train_rows is not None and len(X_tr) > self.max_train_rows:
            keep = np.sort(rng.choice(len(X_tr), size=self.max_train_rows, replace=False))
            X_tr, y_tr = X_tr.iloc[keep], y_tr[keep]

        n_classes = len(bundle.class_names)
        rows = []
        for f in self.features or list(bundle.feature_names):
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth, class_weight="balanced", random_state=self.seed
            )
            tree.fit(X_tr[[f]].to_numpy(), y_tr)
            proba = np.zeros((len(bundle.X_test), n_classes))
            proba[:, tree.classes_] = tree.predict_proba(bundle.X_test[[f]].to_numpy())
            m = compute_metrics(
                bundle.y_test.to_numpy(),
                proba,
                bundle.class_names,
                bundle.benign_index,
                unseen_class_names=bundle.meta.get("classes_unseen_in_train", ()),
            )
            rows.append(
                {
                    "feature": f,
                    "importance": m["macro_f1"],
                    "method": self.name,
                    "class_name": "__all__",
                    "pr_auc": m["pr_auc"],
                    "fpr_at_recall": m["fpr_at_recall"],
                    "max_depth": self.max_depth,
                    "n_train_rows": len(X_tr),
                }
            )
        return validate_frame(pd.DataFrame(rows), bundle.feature_names)
