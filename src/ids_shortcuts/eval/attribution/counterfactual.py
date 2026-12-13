"""Counterfactual shortcut tests (#6): prediction flips when only shortcut features change.

For each suspected shortcut feature, and for all of them together, the test-set values are
replaced and the model is asked again. Nothing is refitted. The model, the preprocessing and
all other features stay exactly as they were, so any change in the predictions comes from
those features alone.

Perturbations (``PERTURBATIONS``). Both draw replacement values from the **train** split,
which is already preprocessed, so no test statistics are used to build them:

``resample_benign``
    Every test row gets the feature value(s) of a random benign train row. This asks: if this
    flow looked benign on the shortcut features only, would the model still flag it?
``swap_class``
    Attack test rows get values from a random benign train row. Benign test rows get values
    from a random attack train row. The label is used to choose the donor class; this is the
    counterfactual being asked, not a fitted quantity.

When several features are perturbed together, they come from the **same** donor row, so their
joint distribution stays realistic. For example, ports and window sizes that occur together
stay together.

Reported per feature set and perturbation, averaged over ``n_repeats`` donor draws:

* ``flip_rate``: share of test rows whose predicted class changes. This is also the
  ``importance``.
* ``attack_to_benign_flip_rate``: among true attacks the model flagged, the share now
  predicted benign.
* ``benign_to_attack_flip_rate``: among true benign rows predicted benign, the share now
  flagged.
* ``macro_f1`` / ``delta_macro_f1`` and ``pr_auc`` / ``delta_pr_auc``, computed with
  ``eval.metrics.compute_metrics`` like every results row.

A high flip rate means the model's decision depends on the artefact. Read
``flip_rate`` and ``attack_to_benign_flip_rate`` together. A model that flags few attacks
(e.g. under ``temporal``) has a small overall flip rate even when nearly every attack it does
catch is caught only through the shortcut; the second column shows that. On the synthetic dataset
the planted shortcut ``Init_Win_bytes_forward`` must flip far more predictions than the noise
feature ``Source Port`` (``tests/test_counterfactual.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ids_shortcuts.data.schema import SHORTCUT_CANDIDATES
from ids_shortcuts.eval.attribution.base import validate_frame
from ids_shortcuts.eval.metrics import UNSEEN, compute_metrics

PERTURBATIONS: tuple[str, ...] = ("resample_benign", "swap_class")
JOINT = "__all_shortcuts__"  # feature label for the row that perturbs every feature at once

RESULT_COLUMNS: tuple[str, ...] = (
    "feature",
    "importance",
    "method",
    "class_name",
    "perturbation",
    "features_perturbed",
    "n_repeats",
    "n_rows",
    "flip_rate",
    "flip_rate_std",
    "attack_to_benign_flip_rate",
    "benign_to_attack_flip_rate",
    "macro_f1_original",
    "macro_f1",
    "delta_macro_f1",
    "pr_auc_original",
    "pr_auc",
    "delta_pr_auc",
)


@dataclass
class CounterfactualShortcutTest:
    """Prediction flip rate when only shortcut features are perturbed.

    ``features``: features to test one by one (default: ``SHORTCUT_CANDIDATES`` that exist in
    the bundle). ``max_rows``: optional seeded subsample of the test set, for slow models.
    """

    features: Sequence[str] | None = None
    perturbations: Sequence[str] = PERTURBATIONS
    n_repeats: int = 3
    seed: int = 0
    max_rows: int | None = None
    include_joint: bool = True
    fixed_recall: float = 0.95
    name: str = field(default="counterfactual", init=False)

    def explain(self, model, bundle) -> pd.DataFrame:
        """Per-feature rows only, validated against the attribution contract."""
        df = self.run(model, bundle)
        return validate_frame(
            df[df["feature"] != JOINT].reset_index(drop=True), bundle.feature_names
        )

    def run(self, model, bundle) -> pd.DataFrame:
        """Per-feature rows, plus one all-features row per perturbation if ``include_joint``."""
        unknown = [p for p in self.perturbations if p not in PERTURBATIONS]
        if unknown:
            raise ValueError(f"unknown perturbations {unknown}; choose from {PERTURBATIONS}")
        features = self.resolve_features(bundle)
        if not features:
            raise ValueError("none of the requested features are in this bundle")

        rng = np.random.default_rng(self.seed)
        X_test, y_test = bundle.X_test, bundle.y_test.to_numpy()
        if self.max_rows is not None and len(X_test) > self.max_rows:
            keep = np.sort(rng.choice(len(X_test), size=self.max_rows, replace=False))
            X_test, y_test = X_test.iloc[keep], y_test[keep]
        X_test = X_test.reset_index(drop=True)

        benign = bundle.benign_index
        is_attack = y_test != benign  # UNSEEN rows count as attacks, as in compute_metrics
        y_train = bundle.y_train.to_numpy()
        donors = {
            "benign": np.flatnonzero(y_train == benign),
            "attack": np.flatnonzero((y_train != benign) & (y_train != UNSEEN)),
        }
        if len(donors["benign"]) == 0:
            raise ValueError("train split has no benign rows to draw replacement values from")

        proba0 = model.predict_proba(X_test)
        pred0 = proba0.argmax(axis=1)
        base = self._metrics(y_test, proba0, bundle)

        sets = [(f, [f]) for f in features]
        if self.include_joint and len(features) > 1:
            sets.append((JOINT, list(features)))

        rows = []
        for label, cols in sets:
            for pert in self.perturbations:
                if pert == "swap_class" and len(donors["attack"]) == 0:
                    continue  # no attack rows in train: swap is undefined
                stats = []
                for _ in range(self.n_repeats):
                    Xp = self._perturb(X_test, cols, pert, is_attack, bundle.X_train, donors, rng)
                    proba = model.predict_proba(Xp)
                    pred = proba.argmax(axis=1)
                    m = self._metrics(y_test, proba, bundle)
                    flagged = is_attack & (pred0 != benign)
                    passed = ~is_attack & (pred0 == benign)
                    stats.append(
                        {
                            "flip_rate": float((pred != pred0).mean()),
                            "attack_to_benign_flip_rate": _mean(pred[flagged] == benign),
                            "benign_to_attack_flip_rate": _mean(pred[passed] != benign),
                            "macro_f1": m["macro_f1"],
                            "pr_auc": m["pr_auc"],
                        }
                    )
                s = pd.DataFrame(stats)
                rows.append(
                    {
                        "feature": label,
                        "importance": float(s["flip_rate"].mean()),
                        "method": f"counterfactual_{pert}",
                        "class_name": "__all__",
                        "perturbation": pert,
                        "features_perturbed": "|".join(cols),
                        "n_repeats": self.n_repeats,
                        "n_rows": len(X_test),
                        "flip_rate": float(s["flip_rate"].mean()),
                        "flip_rate_std": float(s["flip_rate"].std(ddof=0)),
                        "attack_to_benign_flip_rate": float(s["attack_to_benign_flip_rate"].mean()),
                        "benign_to_attack_flip_rate": float(s["benign_to_attack_flip_rate"].mean()),
                        "macro_f1_original": base["macro_f1"],
                        "macro_f1": float(s["macro_f1"].mean()),
                        "delta_macro_f1": float(s["macro_f1"].mean() - base["macro_f1"]),
                        "pr_auc_original": base["pr_auc"],
                        "pr_auc": float(s["pr_auc"].mean()),
                        "delta_pr_auc": float(s["pr_auc"].mean() - base["pr_auc"]),
                    }
                )
        return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))

    def resolve_features(self, bundle) -> list[str]:
        wanted = list(self.features) if self.features is not None else list(SHORTCUT_CANDIDATES)
        missing = [f for f in wanted if f not in bundle.feature_names]
        if self.features is not None and missing:
            raise ValueError(f"features not in bundle: {missing}")
        return [f for f in wanted if f in bundle.feature_names]

    @staticmethod
    def _perturb(X_test, cols, pert, is_attack, X_train, donors, rng) -> pd.DataFrame:
        n = len(X_test)
        if pert == "resample_benign":
            src = rng.choice(donors["benign"], size=n)
        else:  # swap_class: attacks get benign donors, benign rows get attack donors
            src = np.where(
                is_attack,
                rng.choice(donors["benign"], size=n),
                rng.choice(donors["attack"], size=n),
            )
        Xp = X_test.copy()
        Xp[cols] = X_train[cols].to_numpy()[src]
        return Xp

    def _metrics(self, y_true, proba, bundle) -> dict:
        return compute_metrics(
            y_true,
            proba,
            bundle.class_names,
            bundle.benign_index,
            fixed_recall=self.fixed_recall,
            unseen_class_names=bundle.meta.get("classes_unseen_in_train", ()),
        )


def _mean(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else float("nan")
