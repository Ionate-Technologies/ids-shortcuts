"""Describe every split of a dataset: sizes, class counts, exclusions, dedup, load time.

    uv run python scripts/report_splits.py --dataset cicids2017 > split_report.md

The output is the "Splits" section of docs/data.md. Re-run it after any change to
the data pipeline and paste the result there.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ids_shortcuts.data.loaders import UNSEEN, load_split  # noqa: E402

COMBOS = (
    ("random", "multiclass"),
    ("random", "binary"),
    ("temporal", "binary"),
    ("temporal", "multiclass"),
    ("shortcut_removal", "multiclass"),
)


def _counts(y: pd.Series, class_names: list[str]) -> dict[str, int]:
    names = {i: n for i, n in enumerate(class_names)} | {UNSEEN: "(unseen)"}
    return {names[int(k)]: int(v) for k, v in y.value_counts().sort_index().items()}


def main(dataset: str = typer.Option("cicids2017"), seed: int = typer.Option(0)):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows, first_meta = [], None
    for setup, mode in COMBOS:
        t = time.perf_counter()
        b = load_split(dataset, setup, mode, seed=seed)
        secs = time.perf_counter() - t
        m = b.meta
        first_meta = first_meta or m
        rows.append(
            {
                "setup": setup,
                "label_mode": mode,
                "n_features": len(b.feature_names),
                "train": m["row_counts"]["train"],
                "val": m["row_counts"]["val"],
                "test": m["row_counts"]["test"],
                "train classes": _counts(b.y_train, b.class_names),
                "test classes": _counts(b.y_test, b.class_names),
                "unseen in train": ", ".join(m["classes_unseen_in_train"]) or "–",
                "absent from test": ", ".join(m["classes_absent_from_test"]) or "–",
                "post-drop cross-split dups": m["post_drop_cross_split_duplicates"],
                "load s": round(secs, 1),
            }
        )

    d = first_meta["dedup"]
    print(f"### Splits on {dataset} (seed {seed})\n")
    ids = ", ".join(first_meta["dropped_identifier_columns"])
    print(
        f"Dedup (before splitting, after dropping {ids}): "
        f"{d['rows_before']:,} → {d['rows_after']:,} rows "
        f"({d['duplicates_removed']:,} exact duplicates removed; "
        f"{d['conflicting_label_rows']:,} rows with identical features but different labels).\n"
    )
    summary = ["setup", "label_mode", "n_features", "train", "val", "test"]
    summary += ["unseen in train", "absent from test", "post-drop cross-split dups", "load s"]
    print("| " + " | ".join(summary) + " |")
    print("|" + "|".join("---" for _ in summary) + "|")
    for r in rows:
        cells = [f"{r[k]:,}" if isinstance(r[k], int) else str(r[k]) for k in summary]
        print("| " + " | ".join(cells) + " |")
    print("\nClass counts per split:\n")
    for r in rows:
        name = f"{r['setup']} / {r['label_mode']}"
        print(f"- **{name}**: train {r['train classes']}; test {r['test classes']}")


if __name__ == "__main__":
    typer.run(main)
