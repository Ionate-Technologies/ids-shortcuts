"""SHAP attribution (#4): mean |SHAP value| per feature, globally and per class.

* **XGBoost**: exact ``shap.TreeExplainer`` on the fitted booster. Values are in log-odds
  (margin) units.
* **Every other model**: ``shap.PermutationExplainer`` over ``predict_proba``, with an
  ``Independent`` masker whose background is ``n_background`` random **train** rows. Values
  are in probability units. It costs about ``2 * n_features + 1`` batched model calls per
  explained row, so on CIC-IDS2017 the test set is subsampled (``max_rows``; the CIC runs use
  500 rows, seeded). That is enough to rank features, but not to compare SHAP magnitudes
  between model families, because the units differ.

Rows: one per (feature, class) with ``class_name`` set to the class, plus one ``__all__`` row
per feature. ``__all__`` is the attack class for binary models and the mean over classes for
multiclass ones, so every class counts equally, like macro-F1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ids_shortcuts.eval.attribution.base import validate_frame


@dataclass
class ShapAttribution:
    max_rows: int | None = 500
    n_background: int = 100
    seed: int = 0
    name: str = field(default="shap", init=False)

    def explain(self, model, bundle) -> pd.DataFrame:
        import shap  # optional extra: uv sync --extra attr

        rng = np.random.default_rng(self.seed)
        X = bundle.X_test
        if self.max_rows is not None and len(X) > self.max_rows:
            X = X.iloc[np.sort(rng.choice(len(X), size=self.max_rows, replace=False))]
        feats = list(bundle.feature_names)
        n_classes = len(bundle.class_names)

        booster = getattr(model, "model", None)
        if booster is not None and type(booster).__name__ == "XGBClassifier":
            values, explainer_name = self._tree(shap, model, booster, X, n_classes)
        else:
            values, explainer_name = self._permutation(shap, model, bundle, X, feats, rng)

        per_class = np.abs(values).mean(axis=0)  # (n_features, n_classes)
        rows = []
        for c, cname in enumerate(bundle.class_names):
            if np.all(np.isnan(per_class[:, c])):
                continue  # class absent from the model (never in train)
            for j, f in enumerate(feats):
                rows.append((f, float(per_class[j, c]), cname))
        if n_classes == 2:
            attack = 1 - bundle.benign_index
            overall = per_class[:, attack]
        else:
            overall = np.nanmean(per_class, axis=1)
        rows += [(f, float(overall[j]), "__all__") for j, f in enumerate(feats)]

        df = pd.DataFrame(rows, columns=["feature", "importance", "class_name"])
        df.insert(2, "method", self.name)
        df["explainer"] = explainer_name
        df["n_rows"] = len(X)
        return validate_frame(df, feats)

    @staticmethod
    def _tree(shap, model, booster, X, n_classes):
        sv = shap.TreeExplainer(booster).shap_values(X)
        sv = np.asarray(sv)
        out = np.full((len(X), X.shape[1], n_classes), np.nan)
        classes = np.asarray(model.classes_)  # encoded index -> class code
        if sv.ndim == 2:  # binary: margin of encoded class 1; class 0 is its negation
            out[:, :, classes[1]] = sv
            out[:, :, classes[0]] = -sv
        else:
            if sv.shape[0] == len(classes) and sv.shape[1] == len(X):  # old list layout
                sv = np.moveaxis(sv, 0, -1)
            out[:, :, classes] = sv
        return out, "tree"

    def _permutation(self, shap, model, bundle, X, feats, rng):
        bg_idx = rng.choice(len(bundle.X_train), size=self.n_background, replace=False)
        background = bundle.X_train.iloc[np.sort(bg_idx)].to_numpy()

        def f(Z):
            return model.predict_proba(pd.DataFrame(Z, columns=feats))

        explainer = shap.PermutationExplainer(
            f, shap.maskers.Independent(background, max_samples=self.n_background), seed=self.seed
        )
        sv = explainer(X.to_numpy(), max_evals=2 * len(feats) + 1, silent=True).values
        return np.asarray(sv), "permutation"
