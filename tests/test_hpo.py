"""Tests for validation-only hyperparameter optimization."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.datasets import make_classification

from ids_shortcuts.models.base import TrainView


@pytest.fixture
def synthetic_view():
    X, y = make_classification(
        n_samples=100,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )

    columns = [f"feature_{i}" for i in range(6)]
    X = pd.DataFrame(X, columns=columns)
    y = pd.Series(y)

    return TrainView(
        X_train=X.iloc[:70].copy(),
        y_train=y.iloc[:70].copy(),
        X_val=X.iloc[70:85].copy(),
        y_val=y.iloc[70:85].copy(),
        feature_names=columns,
        class_names=["benign", "attack"],
        benign_index=0,
        label_mode="binary",
    )


@pytest.fixture
def hpo_components():
    pytest.importorskip("optuna")
    pytest.importorskip("xgboost")

    from ids_shortcuts.hpo import optimize_hyperparameters
    from ids_shortcuts.models.xgb import XGBoostModel

    return optimize_hyperparameters, XGBoostModel


def tiny_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 8, 16),
        "max_depth": trial.suggest_int("max_depth", 2, 4),
    }


def test_hpo_skips_when_zero_trials(synthetic_view, hpo_components):
    optimize, model_cls = hpo_components

    def forbidden_search(trial):
        raise AssertionError("Search must not run")

    params = {"n_estimators": 10}

    result = optimize(
        model_cls=model_cls,
        search_space=forbidden_search,
        train=synthetic_view,
        base_params=params,
        n_trials=0,
        seed=42,
    )

    assert result == params


def test_hpo_budget_and_reproducibility(synthetic_view, hpo_components, monkeypatch):
    optimize, model_cls = hpo_components

    fit_count = 0
    original_fit = model_cls.fit

    def counted_fit(self, train):
        nonlocal fit_count
        fit_count += 1
        return original_fit(self, train)

    monkeypatch.setattr(model_cls, "fit", counted_fit)

    def run_hpo():
        return optimize(
            model_cls=model_cls,
            search_space=tiny_search_space,
            train=synthetic_view,
            base_params={"learning_rate": 0.1},
            n_trials=2,
            timeout_min=2,
            seed=42,
            device="cpu",
        )

    result1 = run_hpo()
    result2 = run_hpo()

    assert result1 == result2
    assert fit_count == 4
    assert "n_estimators" in result1
    assert "max_depth" in result1


def test_hpo_uses_validation_only(synthetic_view, hpo_components, monkeypatch):
    optimize, model_cls = hpo_components

    original_predict = model_cls.predict_proba
    prediction_count = 0

    def checked_predict(self, X):
        nonlocal prediction_count

        assert X is synthetic_view.X_val
        prediction_count += 1

        return original_predict(self, X)

    monkeypatch.setattr(model_cls, "predict_proba", checked_predict)

    assert not hasattr(synthetic_view, "X_test")
    assert not hasattr(synthetic_view, "y_test")

    optimize(
        model_cls=model_cls,
        search_space=tiny_search_space,
        train=synthetic_view,
        n_trials=2,
        timeout_min=2,
        seed=42,
        device="cpu",
    )

    assert prediction_count > 0


def test_runner_hpo_integration(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    pytest.importorskip("xgboost")

    from ids_shortcuts import hpo
    from ids_shortcuts.config import load_config
    from ids_shortcuts.models.base import TrainView
    from ids_shortcuts.runner import run_experiment

    cfg = load_config("configs/generated/synthetic/xgb_random_binary_seed0.yaml")

    cfg.hpo.n_trials = 2
    cfg.hpo.timeout_min = 2

    original_optimize = hpo.optimize_hyperparameters
    called = False

    def checked_optimize(**kwargs):
        nonlocal called
        called = True

        train = kwargs["train"]

        assert isinstance(train, TrainView)
        assert not hasattr(train, "X_test")
        assert not hasattr(train, "y_test")

        return original_optimize(**kwargs)

    monkeypatch.setattr(hpo, "optimize_hyperparameters", checked_optimize)

    row = run_experiment(
        cfg,
        device="cpu",
        output_dir=tmp_path,
        save_model=False,
    )

    assert called
    assert row["model"] == "xgb"
    assert row["best_params"]
    assert "n_estimators" in row["best_params"]
    assert "macro_f1" in row


def test_hpo_runs_on_model_with_empty_search_space(synthetic_view):
    pytest.importorskip("optuna")
    from ids_shortcuts.hpo import optimize_hyperparameters
    from ids_shortcuts.models.dummy import MajorityModel

    result = optimize_hyperparameters(
        model_cls=MajorityModel,
        search_space=MajorityModel.search_space,
        train=synthetic_view,
        n_trials=2,
        seed=0,
    )
    assert result == {}
