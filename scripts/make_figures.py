"""Committed results -> figures for the write-up (#32). No data access is needed.

    uv run --extra figures python scripts/make_figures.py                       # CIC-IDS2017
    uv run --extra figures python scripts/make_figures.py --dataset synthetic

Writes PNG + SVG files to ``results/figures/``:

* ``gap_<metric>_<dataset>_<label_mode>``: per model, the random-split score against the
  honest splits (mean ± std over seeds), for macro-F1, PR-AUC and FPR at 95% recall.
* ``counterfactual_<dataset>``: flip rates from ``results/attribution/counterfactual.csv``
  (#6): the share of predictions that change when only the shortcut features are swapped.
* ``top_<method>_<dataset>``: the top features per model for every other attribution CSV in
  ``results/attribution/`` that has ``model, feature, importance, method`` columns (#4, #5).
  Shortcut candidates are highlighted.

Output is deterministic: fixed style, no timestamps in the files. Bars use hatching as
well as colour, so they stay readable in greyscale.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import typer  # noqa: E402

from ids_shortcuts.data.schema import SHORTCUT_CANDIDATES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_ORDER = ("xgb", "mlp", "cnn1d", "ft_transformer", "autoencoder")
MODEL_LABEL = {
    "xgb": "XGBoost",
    "mlp": "MLP",
    "cnn1d": "1D-CNN",
    "ft_transformer": "FT-Transformer",
    "autoencoder": "Autoencoder",
}
SETUPS = ("random", "temporal", "shortcut_removal", "cross_dataset")
SETUP_STYLE = {  # colour-blind-safe (Okabe-Ito) + hatch for greyscale
    "random": ("#999999", ""),
    "temporal": ("#0072B2", "//"),
    "shortcut_removal": ("#E69F00", ".."),
    "cross_dataset": ("#009E73", "xx"),
}
METRICS = {
    "macro_f1": ("Macro-F1", "higher is better"),
    "pr_auc": ("PR-AUC", "higher is better"),
    "fpr_at_recall": ("FPR at 95% recall", "lower is better"),
}
DATASET_LABEL = {"cicids2017": "CIC-IDS2017", "synthetic": "Synthetic"}
JOINT = "__all_shortcuts__"

app = typer.Typer(add_completion=False)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.alpha": 0.3,
            "hatch.linewidth": 0.6,
            "svg.hashsalt": "ids-shortcuts",  # stable element ids -> reproducible SVGs
        }
    )


def _save(fig, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.svg"]
    fig.savefig(paths[0], bbox_inches="tight", metadata={"Software": None})
    fig.savefig(paths[1], bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    return paths


def latest_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Same de-duplication as make_results_table.py: latest row per run config."""
    return df.sort_values("timestamp").drop_duplicates(
        subset=["model", "dataset", "setup", "label_mode", "seed"], keep="last"
    )


def gap_figure(df: pd.DataFrame, dataset: str, label_mode: str, metric: str):
    sub = df[(df["dataset"] == dataset) & (df["label_mode"] == label_mode)]
    models = [m for m in MODEL_ORDER if m in set(sub["model"])]
    setups = [s for s in SETUPS if s in set(sub[sub["model"].isin(models)]["setup"])]
    if not models or not setups:
        return None
    agg = sub.groupby(["model", "setup"])[metric].agg(["mean", "std", "count"])

    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 2, 3.6))
    width = 0.8 / len(setups)
    x = np.arange(len(models))
    for i, s in enumerate(setups):
        mean = np.array([agg["mean"].get((m, s), np.nan) for m in models])
        std = np.nan_to_num([agg["std"].get((m, s), np.nan) for m in models])
        # Error bars clipped to the metric's [0, 1] range.
        yerr = np.vstack([np.minimum(std, mean), np.minimum(std, 1 - mean)])
        colour, hatch = SETUP_STYLE[s]
        pos = x + (i - (len(setups) - 1) / 2) * width
        for px, v, up in zip(pos, mean, np.nan_to_num(yerr[1]), strict=True):
            if not np.isnan(v):  # value labels above the error bar; zero bars stay visible
                ax.text(px, v + up + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.bar(
            pos,
            mean,
            width,
            yerr=np.nan_to_num(yerr),
            label=s,
            color=colour,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.5,
            capsize=2,
        )
    floor = sub[(sub["model"] == "dummy_stratified") & (sub["setup"] == "random")][metric]
    if len(floor) and metric != "fpr_at_recall":
        ax.axhline(floor.mean(), color="black", ls="--", lw=0.8, label="stratified dummy")
    name, direction = METRICS[metric]
    n_seeds = int(agg["count"].max())
    ax.set_xticks(x, [MODEL_LABEL.get(m, m) for m in models])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(f"{name} ({direction})")
    ax.set_title(
        f"{DATASET_LABEL.get(dataset, dataset)}, {label_mode}: random vs honest splits "
        f"(mean ± std, {n_seeds} seeds)"
    )
    ax.legend(ncols=len(setups) + 1, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return fig


def counterfactual_figure(cf: pd.DataFrame, dataset: str, perturbation: str = "swap_class"):
    sub = cf[(cf["dataset"] == dataset) & (cf["perturbation"] == perturbation)]
    if sub.empty:
        return None
    sub = sub.assign(
        row=sub["model"].map(lambda m: MODEL_LABEL.get(m, m))
        + " · "
        + sub["setup"]
        + " · "
        + sub["label_mode"]
    )
    order = [
        f"{MODEL_LABEL.get(m, m)} · {s} · {lm}"
        for m in MODEL_ORDER
        for s in SETUPS
        for lm in ("binary", "multiclass")
    ]
    feats = [f for f in (*SHORTCUT_CANDIDATES, JOINT) if f in set(sub["feature"])]
    panels = [
        ("flip_rate", "Share of all test predictions that change"),
        ("attack_to_benign_flip_rate", "Share of detected attacks now called benign"),
    ]
    rows = [r for r in order if r in set(sub["row"])]
    fig, axes = plt.subplots(
        1, 2, figsize=(4 + 1.3 * len(feats) * 2, 0.4 * len(rows) + 2.5), layout="constrained"
    )
    for ax, (col, title) in zip(axes, panels, strict=True):
        grid = sub.pivot_table(index="row", columns="feature", values=col, aggfunc="mean")
        grid = grid.reindex(index=rows, columns=feats)
        im = ax.imshow(grid.to_numpy(), vmin=0, vmax=1, cmap="Greys", aspect="auto")
        for (i, j), v in np.ndenumerate(grid.to_numpy()):
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > 0.55 else "black",
                )
        ax.set_xticks(
            range(len(feats)),
            [f.replace(JOINT, "all four") for f in feats],
            rotation=30,
            ha="right",
        )
        ax.set_yticks(range(len(rows)), rows if ax is axes[0] else [""] * len(rows))
        ax.set_title(title, fontsize=9)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="rate (mean over seeds)")
    fig.suptitle(
        f"{DATASET_LABEL.get(dataset, dataset)}: counterfactual shortcut test "
        f"({perturbation}: only these features change)",
        fontsize=10,
    )
    return fig


def top_attribution_figure(
    attr: pd.DataFrame, dataset: str, method: str, k: int = 10, setup: str = "random"
):
    sub = attr[attr["method"] == method]
    if "dataset" in sub:
        sub = sub[sub["dataset"] == dataset]
    if "class_name" in sub:
        sub = sub[sub["class_name"] == "__all__"]
    if "setup" in sub:
        sub = sub[sub["setup"] == setup]
    if "label_mode" in sub and (sub["label_mode"] == "binary").any():
        sub = sub[sub["label_mode"] == "binary"]
    models = [m for m in MODEL_ORDER if m in set(sub["model"])]
    if not models:
        return None
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.9 * len(models), 0.3 * k + 1.6), layout="constrained"
    )
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models, strict=True):
        top = sub[sub["model"] == m].groupby("feature")["importance"].mean().nlargest(k)[::-1]
        short = [f in SHORTCUT_CANDIDATES for f in top.index]
        ax.barh(
            range(len(top)),
            top.to_numpy(),
            color=["#E69F00" if s else "#999999" for s in short],
            hatch=None,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_yticks(range(len(top)), top.index, fontsize=8)
        ax.set_title(MODEL_LABEL.get(m, m), fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        f"{DATASET_LABEL.get(dataset, dataset)}, {setup} split (binary): top {k} features "
        f"by {method} "
        f"(orange = shortcut candidate)",
        fontsize=10,
    )
    return fig


def probe_figure(attr: pd.DataFrame, dataset: str, k: int = 10):
    """Single-feature probes (#5): how far one feature alone gets, per split (binary)."""
    sub = attr[(attr["method"] == "single_feature_probe") & (attr["class_name"] == "__all__")]
    if "dataset" in sub:
        sub = sub[sub["dataset"] == dataset]
    if "label_mode" in sub and (sub["label_mode"] == "binary").any():
        sub = sub[sub["label_mode"] == "binary"]
    # shortcut_removal drops 4 columns from the random split, so its probes repeat random's
    setups = [s for s in ("random", "temporal") if s in set(sub.get("setup", pd.Series([])))]
    if sub.empty or not setups:
        return None
    fig, axes = plt.subplots(
        1, len(setups), figsize=(5.2 * len(setups), 0.3 * k + 1.6), layout="constrained"
    )
    axes = np.atleast_1d(axes)
    for ax, setup in zip(axes, setups, strict=True):
        part = sub[sub["setup"] == setup] if "setup" in sub else sub
        top = part.groupby("feature")["importance"].mean().nlargest(k)[::-1]
        ax.barh(
            range(len(top)),
            top.to_numpy(),
            color=["#E69F00" if f in SHORTCUT_CANDIDATES else "#999999" for f in top.index],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_yticks(range(len(top)), top.index, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("macro-F1 of a depth-3 tree on this feature alone", fontsize=7)
        ax.set_title(f"{setup} split", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        f"{DATASET_LABEL.get(dataset, dataset)}: single-feature probes, top {k} "
        f"(orange = shortcut candidate)",
        fontsize=10,
    )
    return fig


@app.command()
def main(
    dataset: str = typer.Option("cicids2017"),
    results: Path = typer.Option(ROOT / "results" / "results.csv"),
    attribution_dir: Path = typer.Option(ROOT / "results" / "attribution"),
    out_dir: Path = typer.Option(ROOT / "results" / "figures"),
) -> None:
    _style()
    written: list[Path] = []
    df = latest_rows(pd.read_csv(results))
    for label_mode in ("binary", "multiclass"):
        for metric in METRICS:
            fig = gap_figure(df, dataset, label_mode, metric)
            if fig is not None:
                written += _save(fig, out_dir, f"gap_{metric}_{dataset}_{label_mode}")

    cf_path = attribution_dir / "counterfactual.csv"
    if cf_path.exists():
        fig = counterfactual_figure(pd.read_csv(cf_path), dataset)
        if fig is not None:
            written += _save(fig, out_dir, f"counterfactual_{dataset}")

    needed = {"model", "feature", "importance", "method"}
    for path in sorted(attribution_dir.glob("*.csv")) if attribution_dir.exists() else []:
        if path.name.startswith("counterfactual"):
            continue
        attr = pd.read_csv(path)
        if not needed <= set(attr.columns):
            typer.echo(f"skipped {path.name}: needs columns {sorted(needed)}")
            continue
        for method in sorted(attr["method"].unique()):
            if method == "single_feature_probe":
                fig = probe_figure(attr, dataset)
                if fig is not None:
                    written += _save(fig, out_dir, f"top_{method}_{dataset}")
                continue
            for setup in ("random", "temporal"):
                fig = top_attribution_figure(attr, dataset, method, setup=setup)
                if fig is not None:
                    suffix = "" if setup == "random" else f"_{setup}"
                    written += _save(fig, out_dir, f"top_{method}_{dataset}{suffix}")

    for p in written:
        typer.echo(p.relative_to(out_dir.parent) if out_dir.parent in p.parents else p)
    if not written:
        typer.echo(f"no figures written: no {dataset} rows found")


if __name__ == "__main__":
    app()
