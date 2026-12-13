"""Run permutation importance, SHAP (#4) or single-feature probes (#5) on finished runs.

uv run python scripts/run_attribution.py --method permutation results/runs/xgb_synthetic_*
uv run python scripts/run_attribution.py --method shap --max-rows 500 results/runs/*_cicids2017_*
uv run python scripts/run_attribution.py --method probe results/runs/xgb_cicids2017_*

Rows are appended to ``results/attribution/<method>.csv`` with the run's metadata and the
current git SHA. Runs already in that file are skipped, so an interrupted batch can be
restarted.

Probes don't use a trained model; they depend only on the split. With ``--method probe``
each (dataset, setup, label mode, seed) is done once, whichever model's run directories are
passed, and the ``model`` column is ``probe``. ``shortcut_removal`` splits are included, which
shows what is left to learn once the shortcut candidates are gone.

The counterfactual tests (#6) have their own script, ``scripts/run_counterfactual.py``.
"""

from __future__ import annotations

import glob
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import typer

from ids_shortcuts.config import load_config
from ids_shortcuts.eval.attribution.permutation import PermutationImportance
from ids_shortcuts.eval.attribution.probes import SingleFeatureProbe
from ids_shortcuts.eval.attribution.runs import load_run
from ids_shortcuts.tracking import git_info, resolve_device, timed

app = typer.Typer(add_completion=False)
METHODS = ("permutation", "shap", "probe")


@app.command()
def main(
    runs: list[str] = typer.Argument(..., help="Run directories; globs allowed"),
    method: str = typer.Option(..., help="permutation | shap | probe"),
    out: Path | None = typer.Option(None, help="Default: results/attribution/<method>.csv"),
    max_rows: int | None = typer.Option(None, help="Test subsample (permutation, shap)"),
    n_repeats: int = typer.Option(5, help="Permutation repeats"),
    n_background: int = typer.Option(100, help="SHAP background rows (from train)"),
    max_depth: int = typer.Option(3, help="Probe tree depth"),
    max_train_rows: int | None = typer.Option(None, help="Probe train subsample"),
    device: str = typer.Option("auto", help="auto | cpu | cuda"),
) -> None:
    if method not in METHODS:
        raise typer.BadParameter(f"--method must be one of {METHODS}")
    out = out or Path("results/attribution") / f"{method}.csv"
    dirs: list[Path] = []
    for r in runs:
        dirs.extend(Path(p) for p in sorted(glob.glob(r)) if (Path(p) / "config.yaml").exists())
    if not dirs:
        raise typer.BadParameter("no run directories with a config.yaml matched")
    done = set(pd.read_csv(out)["run_id"]) if out.exists() else set()
    sha, dirty = git_info()
    device = resolve_device(device)

    for run_dir in dirs:
        cfg = load_config(run_dir / "config.yaml")
        d = cfg.data
        run_id = (
            f"probe_{d.dataset}_{d.setup}_{d.label_mode}_s{cfg.seed}"
            if method == "probe"
            else run_dir.name
        )
        if run_id in done:
            continue
        done.add(run_id)
        with timed() as t:
            run = load_run(run_dir, device=device, with_model=method != "probe")
            if method == "permutation":
                attr = PermutationImportance(n_repeats=n_repeats, seed=cfg.seed, max_rows=max_rows)
            elif method == "shap":
                from ids_shortcuts.eval.attribution.shap_attr import ShapAttribution

                attr = ShapAttribution(
                    max_rows=max_rows or 500, n_background=n_background, seed=cfg.seed
                )
            else:
                attr = SingleFeatureProbe(
                    max_depth=max_depth, seed=cfg.seed, max_train_rows=max_train_rows
                )
            df = attr.explain(run.model, run.bundle)

        meta = {
            "run_id": run_id,
            "model": "probe" if method == "probe" else cfg.model.name,
            "dataset": d.dataset,
            "setup": d.setup,
            "label_mode": d.label_mode,
            "seed": cfg.seed,
            "model_source": run.model_source,
            "macro_f1_logged": run.macro_f1_logged if method != "probe" else float("nan"),
            "macro_f1_check": run.macro_f1_check,
            "seconds": round(t["seconds"], 1),
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": sha,
            "git_dirty": dirty,
        }
        for k, v in reversed(meta.items()):
            df.insert(0, k, v)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, mode="a", header=not out.exists(), index=False)

        top = (
            df[df["class_name"] == "__all__"]
            .sort_values("importance", ascending=False)["feature"]
            .head(3)
            .tolist()
        )
        check = (
            ""
            if method == "probe"
            else (f" macro_f1 {run.macro_f1_check:.4f} (logged {run.macro_f1_logged:.4f});")
        )
        typer.echo(f"{run_id} [{run.model_source}]:{check} top3 {top}; {t['seconds']:.0f}s")


if __name__ == "__main__":
    app()
