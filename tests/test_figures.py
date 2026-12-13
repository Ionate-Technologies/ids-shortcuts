"""Smoke test for scripts/make_figures.py (#32) on the committed synthetic results."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def figures():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_figures"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_attribution(path: Path) -> None:
    rows = []
    for model in ("xgb", "mlp"):
        for i, f in enumerate(["Init_Win_bytes_forward", "Flow Duration", "Destination Port"]):
            rows.append(
                {
                    "model": model,
                    "dataset": "synthetic",
                    "setup": "random",
                    "feature": f,
                    "importance": 1.0 / (i + 1),
                    "method": "permutation",
                    "class_name": "__all__",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def _fake_probes(path: Path) -> None:
    rows = [
        {
            "model": "probe",
            "dataset": "synthetic",
            "setup": setup,
            "label_mode": "binary",
            "feature": f,
            "importance": imp,
            "method": "single_feature_probe",
            "class_name": "__all__",
        }
        for setup in ("random", "temporal")
        for f, imp in (("Init_Win_bytes_forward", 0.8), ("Flow Duration", 0.5))
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def _fake_counterfactual(path: Path) -> None:
    rows = []
    for model in ("xgb", "mlp"):
        for f in ("Init_Win_bytes_forward", "Source Port", "__all_shortcuts__"):
            for pert in ("resample_benign", "swap_class"):
                rows.append(
                    {
                        "model": model,
                        "dataset": "synthetic",
                        "setup": "random",
                        "label_mode": "binary",
                        "seed": 0,
                        "feature": f,
                        "perturbation": pert,
                        "flip_rate": 0.3 if f != "Source Port" else 0.0,
                        "attack_to_benign_flip_rate": 0.6 if f != "Source Port" else 0.0,
                    }
                )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_make_figures_on_synthetic_results(figures, tmp_path):
    attr = tmp_path / "attribution"
    attr.mkdir()
    _fake_counterfactual(attr / "counterfactual.csv")
    _fake_attribution(attr / "permutation.csv")
    _fake_probes(attr / "probes.csv")
    out = tmp_path / "figures"

    figures.main(
        dataset="synthetic",
        results=ROOT / "results" / "results.csv",
        attribution_dir=attr,
        out_dir=out,
    )
    names = {p.name for p in out.iterdir()}
    for stem in (
        "gap_macro_f1_synthetic_binary",
        "gap_pr_auc_synthetic_multiclass",
        "gap_fpr_at_recall_synthetic_binary",
        "counterfactual_synthetic",
        "top_permutation_synthetic",
        "top_single_feature_probe_synthetic",
    ):
        assert {f"{stem}.png", f"{stem}.svg"} <= names, stem


def test_svg_output_is_deterministic(figures, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        figures.main(
            dataset="synthetic",
            results=ROOT / "results" / "results.csv",
            attribution_dir=tmp_path / "none",
            out_dir=out,
        )
    svg = "gap_macro_f1_synthetic_binary.svg"
    assert (a / svg).read_bytes() == (b / svg).read_bytes()


def test_accuracy_is_not_a_figure_metric(figures):
    assert "accuracy" not in figures.METRICS
