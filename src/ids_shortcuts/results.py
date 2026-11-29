"""Results logging: one row per run in results/results.csv, plus per-run artefacts.

Appending is safe for sequential runs (one ``open(..., "a")`` write per row, with
a header check). Don't run several processes against the same CSV at once;
give each its own ``output_dir`` and concatenate afterwards.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

RESULT_COLUMNS: tuple[str, ...] = (
    "run_id",
    "timestamp",
    "model",
    "dataset",
    "setup",
    "label_mode",
    "seed",
    "macro_f1",
    "pr_auc",
    "fpr_at_recall",
    "fixed_recall",
    "ece",
    "accuracy",  # logged, never a headline number
    "unseen_class_detection_rate",
    "n_test_unseen_class_rows",
    "per_class_recall",  # JSON
    "excluded_classes",  # JSON
    "n_train",
    "n_val",
    "n_test",
    "fit_seconds",
    "predict_seconds",
    "gpu_hours",
    "device",
    "git_sha",
    "git_dirty",
    "config_hash",
    "best_params",  # JSON, filled by HPO (issue #3)
)

_JSON_COLS = {"per_class_recall", "excluded_classes", "best_params"}


def _fmt(key: str, value) -> str:
    if key in _JSON_COLS:
        return json.dumps(value if value is not None else {}, sort_keys=True)
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6g}"
    return str(value)


def append_row(csv_path: Path, row: dict) -> None:
    csv_path = Path(csv_path)
    unknown = set(row) - set(RESULT_COLUMNS)
    if unknown:
        raise KeyError(f"unknown result columns: {sorted(unknown)}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    if not new_file:
        with open(csv_path, newline="") as f:
            header = next(csv.reader(f), [])
        if tuple(header) != RESULT_COLUMNS:
            raise ValueError(
                f"{csv_path} header doesn't match RESULT_COLUMNS; migrate it or use a new file"
            )
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(RESULT_COLUMNS)
        w.writerow([_fmt(k, row.get(k)) for k in RESULT_COLUMNS])


def write_header(csv_path: Path) -> None:
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(RESULT_COLUMNS)
