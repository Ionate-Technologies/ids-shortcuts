"""Validation-only hyperparameter optimisation with Optuna.

Every model gets the same budget (``hpo.n_trials`` / ``hpo.timeout_min`` from the config).
Trials fit on ``TrainView`` train rows and are scored by macro-F1 on its validation rows;
the test split is never passed in. Models declare their space in a ``search_space(trial)``
classmethod next to their implementation (see CONTRIBUTING.md).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import optuna
from optuna.trial import TrialState
from sklearn.metrics import f1_score

from ids_shortcuts.models.base import BaseModel, TrainView
from ids_shortcuts.tracking import set_seeds


def optimize_hyperparameters(
    model_cls: type[BaseModel],
    search_space: Callable[[optuna.Trial], dict[str, Any]],
    train: TrainView,
    *,
    base_params: dict[str, Any] | None = None,
    n_trials: int,
    timeout_min: float | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Return ``base_params`` updated with the best trial's values (validation macro-F1).

    ``n_trials == 0`` returns ``base_params`` unchanged without running a study.
    """
    params = dict(base_params or {})

    if n_trials < 0:
        raise ValueError("n_trials must be non-negative")

    if n_trials == 0:
        return params

    if timeout_min is not None and timeout_min <= 0:
        raise ValueError("timeout_min must be positive")

    def objective(trial: optuna.Trial) -> float:
        suggested_params = search_space(trial)
        trial_params = {**params, **suggested_params}
        trial.set_user_attr("resolved_params", trial_params)

        set_seeds(seed)

        model = model_cls(
            params=trial_params,
            seed=seed,
            device=device,
        )

        model.fit(train)
        predictions = model.predict(train.X_val)

        return float(
            f1_score(
                train.y_val.to_numpy(),
                predictions,
                labels=list(range(train.n_classes)),
                average="macro",
                zero_division=0,
            )
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
    )

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=None if timeout_min is None else timeout_min * 60,
        n_jobs=1,
    )

    completed = [trial for trial in study.trials if trial.state == TrialState.COMPLETE]

    if not completed:
        raise RuntimeError("HPO finished without a successful trial")
    if len(completed) < n_trials:
        # timeout hit: this model got fewer trials than the shared budget
        warnings.warn(
            f"HPO completed {len(completed)}/{n_trials} trials before timeout_min={timeout_min}",
            stacklevel=2,
        )

    return dict(study.best_trial.user_attrs["resolved_params"])
