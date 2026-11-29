"""Leakage hygiene: identifiers, dedup, train-only scaling, temporal split."""

import numpy as np
import pandas as pd
import pytest

from ids_shortcuts.data.dedup import cross_split_duplicates, drop_duplicates
from ids_shortcuts.data.loaders import UNSEEN, load_split
from ids_shortcuts.data.schema import IDENTIFIER_COLS, META_COLS, SHORTCUT_CANDIDATES
from ids_shortcuts.eval.splits import temporal_split
from ids_shortcuts.preprocess import Preprocessor, PreprocessorAlreadyFitted


@pytest.mark.parametrize("setup", ["random", "temporal", "shortcut_removal"])
def test_identifiers_never_reach_model(bundle_factory, setup):
    b = bundle_factory(setup, "binary")
    tv = b.train_view()
    for X in (tv.X_train, tv.X_val, b.X_test):
        assert not set(IDENTIFIER_COLS) & set(X.columns)
        assert not set(META_COLS) & set(X.columns)
    assert set(b.meta["dropped_identifier_columns"]) == set(IDENTIFIER_COLS)


def test_train_view_has_no_test(bundle_factory):
    tv = bundle_factory().train_view()
    assert not any("test" in f for f in vars(tv))


@pytest.mark.parametrize("setup", ["random", "temporal"])
def test_no_duplicates_across_splits(bundle_factory, setup):
    b = bundle_factory(setup, "multiclass", preprocess=False)
    assert b.meta["dedup"]["duplicates_removed"] > 0
    assert cross_split_duplicates(b.X_train, b.X_val, b.X_test) == 0


def test_dedup_runs_after_identifier_drop(raw_small):
    # Half the planted duplicates have fresh Flow ID/Timestamp; they must still be removed.
    with_ids, _ = drop_duplicates(raw_small)
    without_ids, counts = drop_duplicates(raw_small.drop(columns=list(IDENTIFIER_COLS)))
    assert len(without_ids) < len(with_ids)
    b = load_split("synthetic", "random", raw=raw_small.copy())
    assert b.meta["dedup"]["duplicates_removed"] == counts["duplicates_removed"]


def test_scaler_fit_on_train_only(bundle_factory):
    raw = bundle_factory("random", "binary", preprocess=False)
    pre = Preprocessor().fit(raw.X_train)
    clean = raw.X_train.astype(float).replace([np.inf, -np.inf], np.nan)
    med = clean.median()
    pd.testing.assert_series_equal(pre.medians_, med, check_names=False)
    pd.testing.assert_series_equal(pre.means_, clean.fillna(med).mean(), check_names=False)
    # ...and differs from statistics computed over all splits
    allx = pd.concat([raw.X_train, raw.X_val, raw.X_test]).astype(float)
    allx = allx.replace([np.inf, -np.inf], np.nan)
    assert not np.allclose(pre.means_, allx.fillna(allx.median()).mean())
    with pytest.raises(PreprocessorAlreadyFitted):
        pre.fit(raw.X_val)


def test_transformed_splits_are_finite_and_train_standardised(bundle_factory):
    b = bundle_factory("random", "binary")
    assert np.isfinite(b.X_train.to_numpy()).all()
    assert np.isfinite(b.X_test.to_numpy()).all()
    assert np.allclose(b.X_train.mean().to_numpy(), 0, atol=1e-4)


def test_temporal_has_no_thu_fri_in_train(raw_small):
    b = load_split("synthetic", "temporal", "multiclass", raw=raw_small.copy())
    df, _ = drop_duplicates(raw_small.drop(columns=list(IDENTIFIER_COLS)))
    df = df.reset_index(drop=True)
    plan = temporal_split(df, seed=0)
    assert set(df.iloc[plan.train_idx]["day"]) <= {"Mon", "Tue", "Wed"}
    assert set(df.iloc[plan.test_idx]["day"]) <= {"Thu", "Fri"}
    assert len(plan.train_idx) == b.meta["row_counts"]["train"] + b.meta["row_counts"]["val"]


def test_temporal_records_excluded_classes(bundle_factory):
    b = bundle_factory("temporal", "multiclass")
    assert set(b.meta["classes_unseen_in_train"]) == {"WebAttack", "PortScan", "Bot"}
    assert "BruteForce" in b.meta["classes_absent_from_test"]
    assert (b.y_test == UNSEEN).sum() == b.meta["n_test_unseen_class_rows"] > 0
    assert set(b.y_train.unique()) <= set(range(len(b.class_names)))


def test_temporal_default_label_mode_is_binary(raw_small):
    b = load_split("synthetic", "temporal", None, raw=raw_small.copy())
    assert b.label_mode == "binary" and b.class_names == ["BENIGN", "ATTACK"]


def test_shortcut_removal_same_rows_as_random(bundle_factory):
    r = bundle_factory("random", "multiclass", seed=3, preprocess=False)
    s = bundle_factory("shortcut_removal", "multiclass", seed=3, preprocess=False)
    common = [c for c in r.X_test.columns if c in s.X_test.columns]
    pd.testing.assert_frame_equal(r.X_test[common], s.X_test[common])
    pd.testing.assert_series_equal(r.y_test, s.y_test)
    present = [c for c in SHORTCUT_CANDIDATES if c in r.feature_names]
    assert present and not set(present) & set(s.feature_names)


def test_drop_features_override(bundle_factory):
    s = bundle_factory("shortcut_removal", "binary", drop_features=["Destination Port"])
    assert "Destination Port" not in s.feature_names
    assert "Init_Win_bytes_forward" in s.feature_names


def test_cross_dataset_not_implemented(raw_small):
    with pytest.raises(NotImplementedError, match="docs/data.md"):
        load_split("synthetic", "cross_dataset", raw=raw_small.copy())
