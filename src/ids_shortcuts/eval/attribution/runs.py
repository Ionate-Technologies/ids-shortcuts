"""Rebuild a finished run (split, preprocessing, model) so attribution methods can be applied.

The split is rebuilt and preprocessed exactly as ``runner.py`` does. The model is loaded
from ``<run_dir>/model`` when it was saved; otherwise it is refit from the run's
``config.yaml`` with the same seed, on train/val only. ``macro_f1_check`` is the rebuilt
model's test macro-F1 and ``macro_f1_logged`` the one in ``metrics.json``, so a model that
doesn't match its results row (e.g. a CPU-nondeterministic MLP refit) is visible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ids_shortcuts.config import RunConfig, load_config
from ids_shortcuts.data.loaders import SplitBundle, load_split
from ids_shortcuts.eval.metrics import compute_metrics
from ids_shortcuts.models import get_model
from ids_shortcuts.preprocess import apply_preprocessing
from ids_shortcuts.tracking import set_seeds


@dataclass
class LoadedRun:
    run_dir: Path
    cfg: RunConfig
    bundle: SplitBundle
    model: object | None
    model_source: str  # "loaded" | "refit" | "none"
    macro_f1_logged: float
    macro_f1_check: float


def load_bundle(cfg: RunConfig) -> SplitBundle:
    set_seeds(cfg.seed)
    bundle = load_split(
        cfg.data.dataset,
        cfg.data.setup,
        cfg.data.label_mode,
        seed=cfg.seed,
        val_frac=cfg.data.val_frac,
        drop_features=cfg.data.drop_features,
    )
    bundle, _ = apply_preprocessing(bundle)
    return bundle


def load_run(run_dir: Path, device: str = "cpu", with_model: bool = True) -> LoadedRun:
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    bundle = load_bundle(cfg)
    row = _metrics_row(run_dir)
    logged = float(row.get("macro_f1", float("nan")))
    if not with_model:
        return LoadedRun(run_dir, cfg, bundle, None, "none", logged, float("nan"))

    model_cls = get_model(cfg.model.name)
    if (run_dir / "model").exists():
        model, source = model_cls.load(run_dir / "model"), "loaded"
        move_to_device(model, device)
    else:
        best = row.get("best_params") or {}
        params = dict(best) if isinstance(best, dict) and best else dict(cfg.model.params)
        model = model_cls(params=params, seed=cfg.seed, device=device)
        model.fit(bundle.train_view())
        source = "refit"
    check = compute_metrics(
        bundle.y_test.to_numpy(),
        model.predict_proba(bundle.X_test),
        bundle.class_names,
        bundle.benign_index,
        unseen_class_names=bundle.meta["classes_unseen_in_train"],
    )["macro_f1"]
    return LoadedRun(run_dir, cfg, bundle, model, source, logged, float(check))


def move_to_device(model, device: str) -> None:
    """Torch models load onto CPU; move them to ``device``."""
    net = getattr(model, "net", None)
    if net is not None and device != "cpu":
        model.device = device
        net.to(device)


def _metrics_row(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    return json.loads(path.read_text())["row"] if path.exists() else {}
