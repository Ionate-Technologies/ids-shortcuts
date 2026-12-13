"""Run the counterfactual shortcut test (#6) on finished runs and log one row per test.

uv run python scripts/run_counterfactual.py --runs "results/runs/xgb_synthetic_*"
uv run python scripts/run_counterfactual.py --runs "results/runs/*_cicids2017_*" --max-rows 50000

For each run directory the model is loaded from ``model/`` when it was saved. Otherwise it is
refit from the run's ``config.yaml``, with the same seed and on train/val only. The split is
rebuilt and preprocessed exactly as ``runner.py`` does. Before perturbing anything, the
unperturbed macro-F1 is compared with the one logged in ``metrics.json``
(``macro_f1_logged``), so a model that doesn't match its results row is visible.

Runs whose setup removed every shortcut feature (``shortcut_removal``) are skipped. Rows are
appended to ``--out`` (default ``results/attribution/counterfactual.csv``).
"""

from __future__ import annotations

import glob
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import typer

from ids_shortcuts.config import load_config
from ids_shortcuts.data.loaders import load_split
from ids_shortcuts.eval.attribution.counterfactual import CounterfactualShortcutTest
from ids_shortcuts.eval.metrics import compute_metrics
from ids_shortcuts.models import get_model
from ids_shortcuts.preprocess import apply_preprocessing
from ids_shortcuts.tracking import git_info, resolve_device, set_seeds, timed

app = typer.Typer(add_completion=False)


@app.command()
def main(
    runs: list[str] = typer.Option(None, "--runs", help="Run directories; globs allowed"),
    extra: list[str] = typer.Argument(None, help="More run directories (e.g. a shell glob)"),
    out: Path = typer.Option(Path("results/attribution/counterfactual.csv")),
    max_rows: int | None = typer.Option(None, help="Seeded test-set subsample per run"),
    n_repeats: int = typer.Option(3),
    device: str = typer.Option("auto", help="auto | cpu | cuda, for refits and loaded models"),
    skip_done: bool = typer.Option(True, help="Skip run_ids already in --out"),
) -> None:
    dirs: list[Path] = []
    for r in [*(runs or []), *(extra or [])]:
        dirs.extend(Path(p) for p in sorted(glob.glob(r)) if (Path(p) / "config.yaml").exists())
    if not dirs:
        raise typer.BadParameter("no run directories with a config.yaml matched --runs")
    done = set(pd.read_csv(out)["run_id"]) if skip_done and out.exists() else set()
    sha, dirty = git_info()
    device = resolve_device(device)

    for run_dir in dirs:
        if run_dir.name in done:
            typer.echo(f"{run_dir.name}: already in {out}, skipped")
            continue
        cfg = load_config(run_dir / "config.yaml")
        with timed() as t:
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
            test = CounterfactualShortcutTest(n_repeats=n_repeats, seed=cfg.seed, max_rows=max_rows)
            if not test.resolve_features(bundle):
                typer.echo(f"{run_dir.name}: no shortcut features in this setup, skipped")
                continue

            model_cls = get_model(cfg.model.name)
            if (run_dir / "model").exists():
                model, source = model_cls.load(run_dir / "model"), "loaded"
                _move_to_device(model, device)
            else:
                params = _logged_params(run_dir) or dict(cfg.model.params)
                model = model_cls(params=params, seed=cfg.seed, device=device)
                model.fit(bundle.train_view())
                source = "refit"

            logged = _logged_macro_f1(run_dir)
            check = compute_metrics(
                bundle.y_test.to_numpy(),
                model.predict_proba(bundle.X_test),
                bundle.class_names,
                bundle.benign_index,
                unseen_class_names=bundle.meta["classes_unseen_in_train"],
            )["macro_f1"]
            df = test.run(model, bundle)

        meta = {
            "run_id": run_dir.name,
            "model": cfg.model.name,
            "dataset": cfg.data.dataset,
            "setup": cfg.data.setup,
            "label_mode": cfg.data.label_mode,
            "seed": cfg.seed,
            "model_source": source,
            "macro_f1_logged": logged,
            "seconds": round(t["seconds"], 1),
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": sha,
            "git_dirty": dirty,
        }
        for k, v in reversed(meta.items()):
            df.insert(0, k, v)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, mode="a", header=not out.exists(), index=False)

        joint = df[df["feature"] == "__all_shortcuts__"].set_index("perturbation")["flip_rate"]
        typer.echo(
            f"{run_dir.name} [{source}]: macro_f1 {check:.4f} (logged {logged:.4f}); "
            f"joint flip rate {', '.join(f'{p}={v:.3f}' for p, v in joint.items())}; "
            f"{t['seconds']:.0f}s"
        )


def _move_to_device(model, device: str) -> None:
    """Torch models load onto CPU; move them to ``device`` so --device cuda takes effect."""
    net = getattr(model, "net", None)
    if net is not None and device != "cpu":
        model.device = device
        net.to(device)


def _metrics_row(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    return json.loads(path.read_text())["row"] if path.exists() else {}


def _logged_macro_f1(run_dir: Path) -> float:
    return float(_metrics_row(run_dir).get("macro_f1", float("nan")))


def _logged_params(run_dir: Path) -> dict:
    """Tuned params if the run used HPO (``best_params``), else empty."""
    best = _metrics_row(run_dir).get("best_params") or {}
    return dict(best) if isinstance(best, dict) else {}


if __name__ == "__main__":
    app()
