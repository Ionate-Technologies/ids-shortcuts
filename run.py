"""Run one or more experiment configs.

uv run python run.py -c configs/generated/synthetic/dummy_majority_random_multiclass_seed0.yaml
uv run python run.py -c "configs/generated/synthetic/dummy_*_seed0.yaml"   # quoted glob
"""

from __future__ import annotations

import glob
from pathlib import Path

import typer

from ids_shortcuts.config import load_config
from ids_shortcuts.runner import run_experiment

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: list[str] = typer.Option(None, "--config", "-c", help="YAML path(s); globs allowed"),
    extra: list[str] = typer.Argument(None, help="More YAML paths (e.g. a shell-expanded glob)"),
    device: str = typer.Option("auto", help="auto | cpu | cuda"),
    output_dir: Path | None = typer.Option(None, help="Override cfg.output_dir"),
    no_save_model: bool = typer.Option(False, help="Skip writing model/ artefacts"),
) -> None:
    paths: list[str] = []
    for c in [*(config or []), *(extra or [])]:
        paths.extend(sorted(glob.glob(c)) if any(ch in c for ch in "*?[") else [c])
    if not paths:
        raise typer.BadParameter("pass at least one config: run.py -c <yaml> [more.yaml ...]")
    for p in paths:
        cfg = load_config(p)
        row = run_experiment(
            cfg, device=device, output_dir=output_dir, save_model=not no_save_model
        )
        typer.echo(
            f"{row['run_id']}: macro_f1={row['macro_f1']:.4f} pr_auc={row['pr_auc']:.4f} "
            f"fit={row['fit_seconds']:.2f}s"
        )


if __name__ == "__main__":
    app()
