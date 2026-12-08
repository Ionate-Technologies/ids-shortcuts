"""One run, end to end: config -> data -> preprocess -> fit -> evaluate -> log.

``run.py`` at the repo root is a thin CLI over ``run_experiment``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ids_shortcuts.config import RunConfig, dump_config
from ids_shortcuts.data.loaders import load_split
from ids_shortcuts.eval.metrics import compute_metrics
from ids_shortcuts.models import get_model
from ids_shortcuts.preprocess import apply_preprocessing
from ids_shortcuts.results import append_row
from ids_shortcuts.tracking import (
    config_hash,
    device_description,
    git_info,
    resolve_device,
    set_seeds,
    timed,
)


def make_run_id(cfg: RunConfig, chash: str) -> str:
    d = cfg.data
    return f"{cfg.model.name}_{d.dataset}_{d.setup}_{d.label_mode}_s{cfg.seed}_{chash[:8]}"


def run_experiment(
    cfg: RunConfig, device: str = "auto", output_dir: Path | None = None, save_model: bool = True
) -> dict:
    """Run one config. Returns the results row (also appended to <output_dir>/results.csv)."""
    out_root = Path(output_dir or cfg.output_dir)
    chash = config_hash(cfg.hashable_dict())
    run_id = make_run_id(cfg, chash)
    run_dir = out_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seeds(cfg.seed)
    device = resolve_device(device)

    bundle = load_split(
        cfg.data.dataset,
        cfg.data.setup,
        cfg.data.label_mode,
        seed=cfg.seed,
        val_frac=cfg.data.val_frac,
        drop_features=cfg.data.drop_features,
    )
    bundle, _pre = apply_preprocessing(bundle)

    model_cls = get_model(cfg.model.name)
    model_params = dict(cfg.model.params)
    best_params: dict = {}
    if cfg.hpo.n_trials > 0:
        from ids_shortcuts.hpo import optimize_hyperparameters  # optuna is an optional extra

        search_space = getattr(model_cls, "search_space", None)
        if not callable(search_space):
            raise ValueError(f"model {cfg.model.name!r} has no search_space(trial) classmethod")
        # Tuned on train/val only; the test split is never passed in.
        best_params = optimize_hyperparameters(
            model_cls=model_cls,
            search_space=search_space,
            train=bundle.train_view(),
            base_params=model_params,
            n_trials=cfg.hpo.n_trials,
            timeout_min=cfg.hpo.timeout_min,
            seed=cfg.seed,
            device=device,
        )
        model_params = best_params
        set_seeds(cfg.seed)  # final refit starts from the same RNG state as an untuned run

    model = model_cls(params=model_params, seed=cfg.seed, device=device)
    with timed() as t_fit:
        fit_info = model.fit(bundle.train_view())
    with timed() as t_pred:
        proba = model.predict_proba(bundle.X_test)

    metrics = compute_metrics(
        bundle.y_test.to_numpy(),
        proba,
        bundle.class_names,
        bundle.benign_index,
        fixed_recall=cfg.eval.fixed_recall,
        ece_bins=cfg.eval.ece_bins,
        unseen_class_names=bundle.meta["classes_unseen_in_train"],
    )

    sha, dirty = git_info()
    gpu_hours = t_fit["seconds"] / 3600 if device.startswith("cuda") else 0.0
    row = {
        "run_id": run_id,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": cfg.model.name,
        "dataset": cfg.data.dataset,
        "setup": cfg.data.setup,
        "label_mode": cfg.data.label_mode,
        "seed": cfg.seed,
        **{
            k: metrics[k]
            for k in (
                "macro_f1",
                "pr_auc",
                "fpr_at_recall",
                "fixed_recall",
                "ece",
                "accuracy",
                "unseen_class_detection_rate",
                "n_test_unseen_class_rows",
                "per_class_recall",
                "excluded_classes",
            )
        },
        "n_train": len(bundle.X_train),
        "n_val": len(bundle.X_val),
        "n_test": len(bundle.X_test),
        "fit_seconds": round(t_fit["seconds"], 4),
        "predict_seconds": round(t_pred["seconds"], 4),
        "gpu_hours": round(gpu_hours, 6),
        "device": device_description(device),
        "git_sha": sha,
        "git_dirty": dirty,
        "config_hash": chash,
        "best_params": best_params,
    }
    append_row(out_root / "results.csv", row)

    # per-run artefacts
    dump_config(cfg, run_dir / "config.yaml")
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {"row": row, "metrics": metrics, "fit_info": asdict(fit_info), "meta": bundle.meta},
            indent=2,
            default=_json_default,
        )
    )
    preds = pd.DataFrame(proba, columns=[f"proba_{c}" for c in bundle.class_names])
    preds.insert(0, "y_pred", proba.argmax(axis=1))
    preds.insert(0, "y_true_label", bundle.y_test_raw.astype(str).to_numpy())
    preds.insert(0, "y_true", bundle.y_test.to_numpy())
    preds.to_parquet(run_dir / "predictions.parquet", index=False)
    if save_model:
        model.save(run_dir / "model")
    return row


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
