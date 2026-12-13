"""Counterfactual shortcut tests (#6) against the planted shortcut in the synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ids_shortcuts.eval.attribution.base import ATTRIBUTION_COLUMNS
from ids_shortcuts.eval.attribution.counterfactual import (
    JOINT,
    PERTURBATIONS,
    CounterfactualShortcutTest,
)
from ids_shortcuts.models import get_model
from ids_shortcuts.models.registry import UNAVAILABLE

PLANTED, NOISE = "Init_Win_bytes_forward", "Source Port"


class _OneFeatureModel:
    """Predicts attack iff one feature is above 0. Lets the maths be checked by hand."""

    def __init__(self, feature: str):
        self.feature = feature

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = (X[self.feature].to_numpy() > 0).astype(float)
        return np.column_stack([1 - p, p])


def test_output_contract_and_joint_row(bundle_factory):
    b = bundle_factory("random", "binary")
    test = CounterfactualShortcutTest(n_repeats=2, seed=0)
    full = test.run(_OneFeatureModel(PLANTED), b)

    features = [
        f
        for f in ("Source Port", "Destination Port", PLANTED, "Init_Win_bytes_backward")
        if f in b.feature_names
    ]
    assert set(full["feature"]) == {*features, JOINT}
    assert set(full["perturbation"]) == set(PERTURBATIONS)
    assert len(full) == (len(features) + 1) * len(PERTURBATIONS)
    assert full["flip_rate"].between(0, 1).all()

    per_feature = test.explain(_OneFeatureModel(PLANTED), b)
    assert JOINT not in set(per_feature["feature"])
    assert set(ATTRIBUTION_COLUMNS) <= set(per_feature.columns)


def test_only_the_used_feature_flips_predictions(bundle_factory):
    b = bundle_factory("random", "binary")
    df = CounterfactualShortcutTest(features=[PLANTED, NOISE], n_repeats=2).run(
        _OneFeatureModel(PLANTED), b
    )
    rate = df.set_index(["feature", "perturbation"])["flip_rate"]
    assert rate[(NOISE, "resample_benign")] == 0.0
    assert rate[(NOISE, "swap_class")] == 0.0
    assert rate[(PLANTED, "swap_class")] > 0.2


def test_deterministic_given_seed(bundle_factory):
    b = bundle_factory("random", "binary")
    m = _OneFeatureModel(PLANTED)
    a = CounterfactualShortcutTest(seed=3, n_repeats=2, max_rows=200).run(m, b)
    c = CounterfactualShortcutTest(seed=3, n_repeats=2, max_rows=200).run(m, b)
    pd.testing.assert_frame_equal(a, c)
    assert (a["n_rows"] == 200).all()


def test_test_split_is_not_modified(bundle_factory):
    b = bundle_factory("random", "binary")
    before = b.X_test.copy()
    CounterfactualShortcutTest(n_repeats=1).run(_OneFeatureModel(PLANTED), b)
    pd.testing.assert_frame_equal(b.X_test, before)


def test_rejects_unknown_inputs(bundle_factory):
    b = bundle_factory("random", "binary")
    with pytest.raises(ValueError, match="not in bundle"):
        CounterfactualShortcutTest(features=["nope"]).run(_OneFeatureModel(PLANTED), b)
    with pytest.raises(ValueError, match="unknown perturbations"):
        CounterfactualShortcutTest(perturbations=["shuffle"]).run(_OneFeatureModel(PLANTED), b)


@pytest.mark.skipif("xgb" in UNAVAILABLE, reason="xgb extra not installed")
def test_xgb_temporal_flips_on_planted_shortcut_not_noise(bundle_factory):
    """Acceptance test from #6: synthetic temporal/binary XGBoost uses the planted shortcut."""
    b = bundle_factory("temporal", "binary")
    model_cls = get_model("xgb")
    model = model_cls(params=model_cls.smoke_params, seed=0)
    model.fit(b.train_view())

    df = CounterfactualShortcutTest(features=[PLANTED, NOISE], n_repeats=3).run(model, b)
    df = df.set_index(["feature", "perturbation"])
    # On Thu-Fri the model flags few attacks, so the overall flip rate is small but still
    # many times the noise feature's.
    swap = df["flip_rate"]
    assert swap[(PLANTED, "swap_class")] > 5 * swap[(NOISE, "swap_class")]
    # Of the attacks it does flag, most are flagged only because of the shortcut.
    a2b = df["attack_to_benign_flip_rate"]
    for pert in PERTURBATIONS:
        assert a2b[(PLANTED, pert)] > 0.5
        assert a2b[(PLANTED, pert)] > 2 * a2b[(NOISE, pert)]
