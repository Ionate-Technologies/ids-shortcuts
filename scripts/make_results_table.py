"""results.csv -> the headline table: random score vs honest splits, per model.

    uv run python scripts/make_results_table.py                     # macro_f1
    uv run python scripts/make_results_table.py --metric pr_auc

Writes results/tables/gap_<metric>.{md,csv} and prints the markdown.
For each (dataset, label_mode, model), the score is the mean ± std over seeds
(latest row per run config). The gap columns are ``random - <honest setup>``:
bigger means the random-split score was more inflated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[1]
HONEST = ("temporal", "shortcut_removal")
SETUP_ORDER = ("random", "temporal", "shortcut_removal", "cross_dataset")


def build_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric == "accuracy":
        raise typer.BadParameter("accuracy is never a headline metric")
    df = df.sort_values("timestamp").drop_duplicates(
        subset=["model", "dataset", "setup", "label_mode", "seed"], keep="last"
    )
    keys = ["dataset", "label_mode", "model"]
    agg = df.groupby([*keys, "setup"])[metric].agg(["mean", "std", "count"]).reset_index()
    # dropna=False keeps columns that are all-NaN (std with a single seed); then keep only
    # the (dataset, label_mode, model) rows that have any results.
    piv = {
        v: agg.pivot_table(index=keys, columns="setup", values=v, dropna=False)
        for v in ("mean", "std", "count")
    }
    mean = piv["mean"].dropna(how="all")
    std = piv["std"].reindex(index=mean.index, columns=mean.columns)
    n = piv["count"].reindex(index=mean.index, columns=mean.columns)
    setups = [s for s in SETUP_ORDER if s in mean.columns]

    out = pd.DataFrame(index=mean.index)
    for s in setups:
        out[s] = [
            _fmt(m, sd, int(k) if pd.notna(k) else 0)
            for m, sd, k in zip(mean[s], std[s], n[s], strict=True)
        ]
    for s in HONEST:
        if "random" in mean.columns and s in mean.columns:
            out[f"gap_{s}"] = (mean["random"] - mean[s]).round(4)
    return out.reset_index()


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def _fmt(m, sd, k) -> str:
    if pd.isna(m):
        return "–"
    sd_txt = f" ± {sd:.3f}" if pd.notna(sd) and k > 1 else ""
    return f"{m:.3f}{sd_txt} (n={k})"


def main(
    results: Path = typer.Option(ROOT / "results" / "results.csv"),
    metric: str = typer.Option("macro_f1"),
    out_dir: Path = typer.Option(ROOT / "results" / "tables"),
):
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv(results)
    if df.empty:
        typer.echo(f"{results} has no rows yet; run some configs first.")
        raise typer.Exit(0)
    table = build_table(df, metric)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"gap_{metric}.csv", index=False)
    md = f"### {metric}: random vs honest splits (mean ± std over seeds)\n\n" + to_markdown(table)
    (out_dir / f"gap_{metric}.md").write_text(md + "\n", encoding="utf-8")
    typer.echo(md)


if __name__ == "__main__":
    typer.run(main)
