"""Leakage checks on the real CIC-IDS2017 build (skipped when the data isn't present).

The synthetic tests in ``test_leakage.py`` check the mechanisms. These check the
outcome on the data the results come from. Build the data first:
``uv run python scripts/build_cicids2017.py --download``. Takes about a minute.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ids_shortcuts.data.cicids2017 import canonical_path
from ids_shortcuts.data.dedup import cross_split_duplicates
from ids_shortcuts.data.loaders import load_split
from ids_shortcuts.data.schema import IDENTIFIER_COLS, META_COLS, SHORTCUT_CANDIDATES
from ids_shortcuts.preprocess import Preprocessor, PreprocessorAlreadyFitted

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not canonical_path().exists(), reason="CIC-IDS2017 not built"),
]

SETUPS = [("random", "multiclass"), ("temporal", "binary"), ("shortcut_removal", "multiclass")]


@pytest.fixture(scope="module", params=SETUPS, ids=lambda p: f"{p[0]}-{p[1]}")
def bundle(request):
    setup, label_mode = request.param
    return load_split("cicids2017", setup, label_mode, seed=0)


def test_no_identifiers_or_meta_columns(bundle):
    for X in (bundle.X_train, bundle.X_val, bundle.X_test):
        assert not set(IDENTIFIER_COLS) & set(X.columns)
        assert not set(META_COLS) & set(X.columns)
    if bundle.meta["setup"] == "shortcut_removal":
        assert not set(SHORTCUT_CANDIDATES) & set(bundle.X_test.columns)


def test_no_duplicates_across_splits(bundle):
    n = cross_split_duplicates(bundle.X_train, bundle.X_val, bundle.X_test)
    if bundle.meta["setup"] == "shortcut_removal":
        # Dropping 4 columns makes some distinct flows identical. The rows are kept equal to
        # `random` on purpose (docs/data.md#dedup-on-cic-ids2017), so this is > 0 by design.
        assert n > 0
        assert n == bundle.meta["post_drop_cross_split_duplicates"]
    else:
        assert n == 0


def test_temporal_split_is_by_day(bundle):
    if bundle.meta["setup"] != "temporal":
        pytest.skip("temporal only")
    info = bundle.meta["split_info"]
    assert set(info["train_days"]) == {"Mon", "Tue", "Wed"}
    assert set(info["test_days"]) == {"Thu", "Fri"}


def test_scaler_statistics_come_from_train_only(bundle):
    pre = Preprocessor().fit(bundle.X_train)
    clean = bundle.X_train.astype(float).replace([np.inf, -np.inf], np.nan)
    pd.testing.assert_series_equal(pre.medians_, clean.median(), check_names=False)
    with pytest.raises(PreprocessorAlreadyFitted):
        pre.fit(bundle.X_test)
