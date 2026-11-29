"""Attribution protocol: ``explain(model, bundle) -> DataFrame``.

Every attribution method (permutation importance, SHAP, single-feature probes,
counterfactual shortcut tests) returns one tidy DataFrame so results can be
compared and plotted the same way:

=============  ======  ===================================================
column         dtype   meaning
=============  ======  ===================================================
feature        str     feature name (must be in bundle.feature_names)
importance     float   method-specific score; larger = more important
method         str     e.g. "permutation", "shap", "single_feature_probe"
class_name     str     class the score refers to, or "__all__" if global
=============  ======  ===================================================

Extra columns (std, n_repeats, flip_rate, ...) are allowed.

Rules:

* Explain on **test** data (or val, if you document it) from ``bundle``. Never refit
  the preprocessor; the bundle is already preprocessed.
* Seed everything from an explicit ``seed`` argument.
* On the synthetic dataset the planted answer is known:
  ``ids_shortcuts.data.synthetic.PLANTED_SHORTCUT_FEATURES``. A method that works
  should rank ``Init_Win_bytes_forward`` near the top for a model trained on
  the ``random`` or ``temporal`` setup.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

ATTRIBUTION_COLUMNS: tuple[str, ...] = ("feature", "importance", "method", "class_name")


@runtime_checkable
class Attribution(Protocol):
    name: str

    def explain(self, model, bundle) -> pd.DataFrame:  # model: BaseModel, bundle: SplitBundle
        ...


def validate_frame(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Raise if ``df`` doesn't follow the attribution output contract."""
    missing = [c for c in ATTRIBUTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"attribution frame missing columns: {missing}")
    unknown = set(df["feature"]) - set(feature_names)
    if unknown:
        raise ValueError(f"attribution frame has unknown features: {sorted(unknown)}")
    if not pd.api.types.is_numeric_dtype(df["importance"]):
        raise ValueError("importance must be numeric")
    return df


def top_k(df: pd.DataFrame, k: int = 5, class_name: str = "__all__") -> list[str]:
    """Top-k features by importance for one class (helper for shortcut-recovery checks)."""
    sub = df[df["class_name"] == class_name]
    return sub.sort_values("importance", ascending=False)["feature"].head(k).tolist()
