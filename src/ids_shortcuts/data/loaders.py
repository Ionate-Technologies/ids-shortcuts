"""``load_split``: the one entry point from raw dataset to model-ready ``SplitBundle``.

Leakage hygiene is enforced here, so individual models don't have to remember it:

1. identifier columns are dropped at load time,
2. exact duplicate flows are removed *before* splitting (no cross-split copies),
3. validation is carved from train only (stratified, seeded),
4. labels are encoded from the classes seen in **train**. Test rows of classes
   never seen in train get code ``-1`` and are recorded in ``meta``.

Scaling happens later, in ``preprocess.py``, and is fitted on train only.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ids_shortcuts.data import cicids2017, synthetic, unswnb15
from ids_shortcuts.data.dedup import cross_split_duplicates, drop_duplicates
from ids_shortcuts.data.schema import (
    ATTACK_LABEL,
    BENIGN_LABEL,
    IDENTIFIER_COLS,
    LABEL_COL,
    META_COLS,
)
from ids_shortcuts.eval.splits import build_split

LabelMode = Literal["binary", "multiclass"]
UNSEEN = -1  # label code for test rows whose class never appears in train

SYNTHETIC_N = 6000
SYNTHETIC_DATA_SEED = 0  # the dataset is fixed; the run seed only drives splits and models


@dataclass
class SplitBundle:
    X_train: pd.DataFrame
    y_train: pd.Series  # int codes into class_names
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series  # int codes; UNSEEN (-1) for classes absent from train
    feature_names: list[str]
    class_names: list[str]
    label_mode: LabelMode
    benign_label: str = BENIGN_LABEL
    meta: dict = field(default_factory=dict)
    y_test_raw: pd.Series | None = None  # original string labels, for predictions.parquet

    @property
    def benign_index(self) -> int:
        return self.class_names.index(self.benign_label)

    def train_view(self):
        """What a model is allowed to see during fit(): train and val, never test."""
        from ids_shortcuts.models.base import TrainView

        return TrainView(
            X_train=self.X_train,
            y_train=self.y_train,
            X_val=self.X_val,
            y_val=self.y_val,
            feature_names=list(self.feature_names),
            class_names=list(self.class_names),
            benign_index=self.benign_index,
            label_mode=self.label_mode,
        )


def load_raw(dataset: str, synthetic_n: int = SYNTHETIC_N) -> pd.DataFrame:
    if dataset == "synthetic":
        return synthetic.generate(n=synthetic_n, seed=SYNTHETIC_DATA_SEED)
    if dataset == "cicids2017":
        return cicids2017.load_canonical()
    if dataset == "unswnb15":
        return unswnb15.load_canonical()
    raise ValueError(f"unknown dataset {dataset!r}")


def identifier_free_deduped(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    """Steps 1-2 of load_split: drop identifier columns, then exact duplicates."""
    dropped_ids = [c for c in IDENTIFIER_COLS if c in df.columns]
    df = df.drop(columns=dropped_ids).reset_index(drop=True)
    df, dedup_counts = drop_duplicates(df)
    return df.reset_index(drop=True), dropped_ids, dedup_counts


# Real datasets whose identifier-free, deduped frame is cached next to the canonical
# parquet (dedup of ~2M rows takes ~30 s). The cache is keyed on the canonical
# parquet's sha256 from manifest.json, so rebuilding the dataset invalidates it.
CACHED_DATASETS = {"cicids2017": cicids2017}


def _identifier_free_deduped_cached(dataset: str) -> tuple[pd.DataFrame, list[str], dict]:
    mod = CACHED_DATASETS[dataset]
    src = mod.canonical_path()
    manifest = src.with_name("manifest.json")
    source_sha = json.loads(manifest.read_text())["sha256"] if manifest.exists() else None
    cache = src.with_name("canonical.dedup.parquet")
    info_path = src.with_name("canonical.dedup.json")
    if source_sha and cache.exists() and info_path.exists():
        info = json.loads(info_path.read_text())
        if info.get("source_sha256") == source_sha:
            return pd.read_parquet(cache), info["dropped_identifier_columns"], info["dedup"]
    df, dropped_ids, counts = identifier_free_deduped(mod.load_canonical())
    if source_sha:
        df.to_parquet(cache, index=False)
        info_path.write_text(
            json.dumps(
                {
                    "source_sha256": source_sha,
                    "dropped_identifier_columns": dropped_ids,
                    "dedup": counts,
                },
                indent=2,
            )
        )
    return df, dropped_ids, counts


def default_label_mode(setup: str) -> LabelMode:
    # Under `temporal`, several attack classes exist only in test, so binary is the honest default.
    return "binary" if setup == "temporal" else "multiclass"


def _to_task_labels(raw: pd.Series, label_mode: LabelMode) -> pd.Series:
    if label_mode == "binary":
        return raw.where(raw == BENIGN_LABEL, ATTACK_LABEL)
    return raw


def load_split(
    dataset: str,
    setup: str,
    label_mode: LabelMode | None = None,
    seed: int = 0,
    val_frac: float = 0.1,
    drop_features: Sequence[str] | None = None,
    *,
    raw: pd.DataFrame | None = None,
    synthetic_n: int = SYNTHETIC_N,
) -> SplitBundle:
    """Build a leakage-safe SplitBundle. Pass ``raw`` to skip loading (useful in tests)."""
    label_mode = label_mode or default_label_mode(setup)
    if raw is None and dataset in CACHED_DATASETS:
        # Steps 1-2 are deterministic per dataset build, so they're cached on disk.
        df, dropped_ids, dedup_counts = _identifier_free_deduped_cached(dataset)
    else:
        df = load_raw(dataset, synthetic_n) if raw is None else raw
        df, dropped_ids, dedup_counts = identifier_free_deduped(df)

    # 3. split
    plan = build_split(setup, df, seed, drop_features)
    feature_cols = [c for c in df.columns if c not in META_COLS and c not in plan.drop_columns]
    train_df = df.iloc[plan.train_idx]
    test_df = df.iloc[plan.test_idx]

    # 4. labels
    y_tr_raw = _to_task_labels(train_df[LABEL_COL], label_mode)
    y_te_raw = _to_task_labels(test_df[LABEL_COL], label_mode)
    if label_mode == "binary":
        class_names = [BENIGN_LABEL, ATTACK_LABEL]
    else:
        class_names = sorted(y_tr_raw.unique().tolist())
        if BENIGN_LABEL in class_names:  # keep benign at index 0 by convention
            class_names.remove(BENIGN_LABEL)
            class_names.insert(0, BENIGN_LABEL)
    code = {c: i for i, c in enumerate(class_names)}
    y_tr = y_tr_raw.map(code).astype(int)
    y_te = y_te_raw.map(code).fillna(UNSEEN).astype(int)

    train_classes, test_classes = set(y_tr_raw.unique()), set(y_te_raw.unique())
    unseen_in_train = sorted(test_classes - train_classes)
    absent_from_test = sorted(train_classes - test_classes)

    # 5. validation from train only
    X_tr_full = train_df[feature_cols].reset_index(drop=True)
    y_tr = y_tr.reset_index(drop=True)
    strat = y_tr if y_tr.value_counts().min() >= 2 else None
    tr_pos, va_pos = train_test_split(
        np.arange(len(y_tr)), test_size=val_frac, random_state=seed, stratify=strat
    )
    X_train = X_tr_full.iloc[np.sort(tr_pos)].reset_index(drop=True)
    y_train = y_tr.iloc[np.sort(tr_pos)].reset_index(drop=True)
    X_val = X_tr_full.iloc[np.sort(va_pos)].reset_index(drop=True)
    y_val = y_tr.iloc[np.sort(va_pos)].reset_index(drop=True)
    X_test = test_df[feature_cols].reset_index(drop=True)
    y_test = y_te.reset_index(drop=True)

    meta = {
        "dataset": dataset,
        "setup": setup,
        "label_mode": label_mode,
        "seed": seed,
        "dropped_identifier_columns": dropped_ids,
        "dropped_feature_columns": list(plan.drop_columns),
        "classes_unseen_in_train": unseen_in_train,
        "classes_absent_from_test": absent_from_test,
        "n_test_unseen_class_rows": int((y_test == UNSEEN).sum()),
        "row_counts": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "dedup": dedup_counts,
        # Non-zero only for shortcut_removal: dropping columns can make rows collide.
        "post_drop_cross_split_duplicates": cross_split_duplicates(X_train, X_val, X_test)
        if plan.drop_columns
        else 0,
        "split_info": plan.info,
    }
    return SplitBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_cols,
        class_names=class_names,
        label_mode=label_mode,
        meta=meta,
        y_test_raw=y_te_raw.reset_index(drop=True),
    )
