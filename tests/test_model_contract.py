"""Model conformance test: every registered, implemented model must pass this.

It's parametrized over the registry, so a model is picked up automatically:
once ``models/xgb.py`` stops being a stub, these tests run against it in CI
(the "models" job installs the xgb/torch extras). Stubs are skipped.

Each model is fitted with its ``smoke_params`` (small, fast settings).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ids_shortcuts.models import get_model, list_models
from ids_shortcuts.models.base import BaseModel


def _implemented(name: str) -> bool:
    return not get_model(name).is_stub


PARAMS = [
    pytest.param(
        name,
        marks=pytest.mark.skip(reason=f"stub, owner: {get_model(name).owner}")
        if not _implemented(name)
        else (),
    )
    for name in list_models()
]


def _fit(name: str, bundle, seed: int = 0) -> BaseModel:
    cls = get_model(name)
    model = cls(params=dict(cls.smoke_params), seed=seed, device="cpu")
    info = model.fit(bundle.train_view())
    assert info is not None, "fit() must return a FitInfo"
    return model


@pytest.fixture(scope="module", params=["binary", "multiclass"])
def contract_bundle(request, raw_small):
    from ids_shortcuts.data.loaders import load_split
    from ids_shortcuts.preprocess import apply_preprocessing

    b = load_split("synthetic", "random", request.param, seed=0, raw=raw_small.copy())
    b, _ = apply_preprocessing(b)
    return b


@pytest.mark.parametrize("name", PARAMS)
def test_predict_proba_shape_and_rows_sum_to_one(name, contract_bundle):
    b = contract_bundle
    model = _fit(name, b)
    proba = model.predict_proba(b.X_test)
    assert isinstance(proba, np.ndarray)
    assert proba.shape == (len(b.X_test), len(b.class_names))
    assert np.all(proba >= -1e-7) and np.all(proba <= 1 + 1e-7)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(model.predict(b.X_test), proba.argmax(axis=1))


@pytest.mark.parametrize("name", PARAMS)
def test_deterministic_under_fixed_seed(name, contract_bundle):
    b = contract_bundle
    p1 = _fit(name, b, seed=0).predict_proba(b.X_test)
    p2 = _fit(name, b, seed=0).predict_proba(b.X_test)
    np.testing.assert_allclose(p1, p2, atol=1e-6)


@pytest.mark.parametrize("name", PARAMS)
def test_save_load_roundtrip(name, contract_bundle, tmp_path):
    b = contract_bundle
    model = _fit(name, b)
    before = model.predict_proba(b.X_test)
    model.save(tmp_path / "m")
    loaded = type(model).load(tmp_path / "m")
    np.testing.assert_allclose(loaded.predict_proba(b.X_test), before, atol=1e-6)


@pytest.mark.parametrize("name", PARAMS)
def test_feature_importance_contract(name, contract_bundle):
    b = contract_bundle
    imp = _fit(name, b).feature_importance()
    if imp is not None:
        assert isinstance(imp, pd.Series)
        assert set(imp.index) <= set(b.feature_names)
