"""Permutation importance + SHAP (#4) and single-feature probes (#5) on the planted shortcut."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from ids_shortcuts.eval.attribution.base import ATTRIBUTION_COLUMNS, top_k
from ids_shortcuts.eval.attribution.permutation import PermutationImportance
from ids_shortcuts.eval.attribution.probes import SingleFeatureProbe
from ids_shortcuts.models import get_model
from ids_shortcuts.models.registry import UNAVAILABLE

PLANTED = "Init_Win_bytes_forward"
needs_xgb = pytest.mark.skipif("xgb" in UNAVAILABLE, reason="xgb extra not installed")
needs_shap = pytest.mark.skipif(
    importlib.util.find_spec("shap") is None, reason="attr extra not installed"
)


class _OneFeatureModel:
    def __init__(self, feature: str):
        self.feature = feature

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = (X[self.feature].to_numpy() > 0).astype(float)
        return np.column_stack([1 - p, p])


@pytest.fixture(scope="module")
def xgb_temporal(raw_small):
    from ids_shortcuts.data.loaders import load_split
    from ids_shortcuts.preprocess import apply_preprocessing

    if "xgb" in UNAVAILABLE:
        pytest.skip("xgb extra not installed")
    b, _ = apply_preprocessing(load_split("synthetic", "temporal", "binary", raw=raw_small.copy()))
    cls = get_model("xgb")
    model = cls(params=cls.smoke_params, seed=0)
    model.fit(b.train_view())
    return model, b


# --- permutation ---------------------------------------------------------------------------


def test_permutation_contract_and_only_used_feature_matters(bundle_factory):
    b = bundle_factory("random", "binary")
    df = PermutationImportance(n_repeats=2, seed=0).explain(_OneFeatureModel(PLANTED), b)
    assert set(ATTRIBUTION_COLUMNS) <= set(df.columns)
    assert len(df) == len(b.feature_names)
    imp = df.set_index("feature")["importance"]
    assert imp[PLANTED] > 0.1
    assert (imp.drop(PLANTED) == 0).all()  # shuffling an unused feature changes nothing


def test_permutation_is_seeded_and_leaves_test_split_alone(bundle_factory):
    b = bundle_factory("random", "binary")
    before = b.X_test.copy()
    m = _OneFeatureModel(PLANTED)
    a = PermutationImportance(n_repeats=2, seed=1, max_rows=300).explain(m, b)
    c = PermutationImportance(n_repeats=2, seed=1, max_rows=300).explain(m, b)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b.X_test, before)


@needs_xgb
def test_permutation_recovers_planted_shortcut(xgb_temporal):
    """Acceptance test from #4."""
    model, b = xgb_temporal
    assert PLANTED in top_k(PermutationImportance(n_repeats=5).explain(model, b), 3)


# --- SHAP ----------------------------------------------------------------------------------


@needs_xgb
@needs_shap
def test_shap_tree_recovers_planted_shortcut(xgb_temporal):
    """Acceptance test from #4 (TreeExplainer path)."""
    from ids_shortcuts.eval.attribution.shap_attr import ShapAttribution

    model, b = xgb_temporal
    df = ShapAttribution().explain(model, b)
    assert (df["explainer"] == "tree").all()
    assert PLANTED in top_k(df, 3)
    assert set(df["class_name"]) == {*b.class_names, "__all__"}


@needs_shap
def test_shap_permutation_path_on_a_generic_model(bundle_factory):
    from ids_shortcuts.eval.attribution.shap_attr import ShapAttribution

    b = bundle_factory("random", "binary")
    df = ShapAttribution(max_rows=40, n_background=20).explain(_OneFeatureModel(PLANTED), b)
    assert (df["explainer"] == "permutation").all()
    assert top_k(df, 1) == [PLANTED]


@needs_xgb
@needs_shap
def test_shap_multiclass_has_a_row_per_class(bundle_factory):
    from ids_shortcuts.eval.attribution.shap_attr import ShapAttribution

    b = bundle_factory("random", "multiclass")
    cls = get_model("xgb")
    model = cls(params=cls.smoke_params, seed=0)
    model.fit(b.train_view())
    df = ShapAttribution(max_rows=100).explain(model, b)
    assert set(df["class_name"]) == {*b.class_names, "__all__"}
    assert (df["importance"] >= 0).all()


# --- probes --------------------------------------------------------------------------------


@pytest.mark.parametrize("setup", ["random", "temporal"])
def test_probe_top_feature_is_planted_shortcut(bundle_factory, setup):
    """Acceptance test from #5: Mon-Wed-trained probes find the planted shortcut first."""
    b = bundle_factory(setup, "binary")
    df = SingleFeatureProbe(max_depth=3, seed=0).explain(None, b)
    assert top_k(df, 1) == [PLANTED]
    assert set(ATTRIBUTION_COLUMNS) <= set(df.columns)


def test_probe_multiclass_respects_metrics_rules(bundle_factory):
    b = bundle_factory("random", "multiclass")
    df = SingleFeatureProbe(max_depth=2, seed=0, max_train_rows=500).explain(None, b)
    assert df["importance"].between(0, 1).all()
    assert len(df) == len(b.feature_names)
