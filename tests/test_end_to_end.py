"""Phase-1 'done when' check: run.py with the dummy model on synthetic data writes a valid row."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ids_shortcuts.config import RunConfig, dump_config
from ids_shortcuts.results import RESULT_COLUMNS, append_row

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("setup", "label_mode"),
    [("random", "multiclass"), ("temporal", "binary"), ("temporal", "multiclass")],
)
def test_run_py_dummy_writes_results_row(tmp_path, setup, label_mode):
    cfg = RunConfig.model_validate(
        {
            "model": {"name": "dummy_majority"},
            "data": {"dataset": "synthetic", "setup": setup, "label_mode": label_mode},
            "seed": 0,
            "output_dir": str(tmp_path),
        }
    )
    cfg_path = tmp_path / "cfg.yaml"
    dump_config(cfg, cfg_path)
    res = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--config", str(cfg_path), "--device", "cpu"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert res.returncode == 0, res.stderr

    df = pd.read_csv(tmp_path / "results.csv")
    assert tuple(df.columns) == RESULT_COLUMNS
    assert len(df) == 1
    row = df.iloc[0]
    assert row["setup"] == setup and row["label_mode"] == label_mode
    assert 0 <= row["macro_f1"] <= 1
    assert row["fit_seconds"] >= 0
    assert len(row["config_hash"]) == 64
    assert row["run_id"].startswith(f"dummy_majority_synthetic_{setup}_{label_mode}_s0_")
    assert isinstance(json.loads(row["per_class_recall"]), dict)

    run_dir = tmp_path / "runs" / row["run_id"]
    for f in ("config.yaml", "metrics.json", "predictions.parquet", "model/model.pkl"):
        assert (run_dir / f).exists(), f
    preds = pd.read_parquet(run_dir / "predictions.parquet")
    assert len(preds) == row["n_test"]
    meta = json.loads((run_dir / "metrics.json").read_text())["meta"]
    if setup == "temporal" and label_mode == "multiclass":
        assert meta["classes_unseen_in_train"]
        assert json.loads(row["excluded_classes"])["unseen_in_train"]


def test_append_row_rejects_unknown_columns(tmp_path):
    with pytest.raises(KeyError):
        append_row(tmp_path / "r.csv", {"run_id": "x", "bogus": 1})


def test_append_row_header_mismatch(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        append_row(p, {"run_id": "x"})


@pytest.mark.parametrize("seeds", [(0, 1), (0,)], ids=["two_seeds", "one_seed"])
def test_results_table_script(tmp_path, seeds):
    # one_seed: every std is NaN; the table must still build (README quickstart case)
    rows = []
    for setup, score in (("random", 0.9), ("temporal", 0.5), ("shortcut_removal", 0.7)):
        for seed in seeds:
            rows.append(
                {
                    "run_id": f"m_{setup}_{seed}",
                    "timestamp": "2026-01-01T00:00:00",
                    "model": "m",
                    "dataset": "synthetic",
                    "setup": setup,
                    "label_mode": "binary",
                    "seed": seed,
                    "macro_f1": score + seed * 0.01,
                }
            )
    for r in rows:
        append_row(tmp_path / "results.csv", r)
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make_results_table.py"),
            "--results",
            str(tmp_path / "results.csv"),
            "--out-dir",
            str(tmp_path / "tables"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert res.returncode == 0, res.stderr
    table = pd.read_csv(tmp_path / "tables" / "gap_macro_f1.csv")
    assert table.loc[0, "gap_temporal"] == pytest.approx(0.4)
    assert table.loc[0, "gap_shortcut_removal"] == pytest.approx(0.2)


def test_git_dirty_ignores_results_dir(tmp_path, monkeypatch):
    import subprocess as sp

    from ids_shortcuts.tracking import git_info

    def git(*args):
        sp.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "results.csv").write_text("a\n")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    monkeypatch.chdir(tmp_path)
    assert git_info()[1] is False
    (tmp_path / "results" / "results.csv").write_text("a\n1\n")  # a run appended a row
    assert git_info()[1] is False
    (tmp_path / "code.py").write_text("x = 2\n")  # real code change
    assert git_info()[1] is True
