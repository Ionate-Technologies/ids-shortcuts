"""Train/test split builders for the four experimental setups.

Every builder takes a DataFrame in the canonical schema (see data/schema.py),
which is already identifier-free and de-duplicated, and returns a ``SplitPlan``:
row positions for train and test plus any extra columns to drop. The same code
serves the synthetic data, CIC-IDS2017 and UNSW-NB15.

Changing this file needs the other maintainer's explicit OK (CONTRIBUTING.md).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ids_shortcuts.data.schema import (
    DAY_COL,
    LABEL_COL,
    SHORTCUT_CANDIDATES,
    TEMPORAL_TEST_DAYS,
    TEMPORAL_TRAIN_DAYS,
)

SETUPS: tuple[str, ...] = ("random", "temporal", "shortcut_removal", "cross_dataset")
TEST_FRAC = 0.2


@dataclass
class SplitPlan:
    train_idx: np.ndarray  # positional indices into the input frame
    test_idx: np.ndarray
    drop_columns: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def _stratify_or_none(y: pd.Series) -> pd.Series | None:
    counts = y.value_counts()
    return y if len(counts) > 1 and counts.min() >= 2 else None


def random_split(df: pd.DataFrame, seed: int, test_frac: float = TEST_FRAC) -> SplitPlan:
    """Shuffle all flows, then a stratified 80/20 split."""
    pos = np.arange(len(df))
    y = df[LABEL_COL].reset_index(drop=True)
    tr, te = train_test_split(
        pos, test_size=test_frac, random_state=seed, stratify=_stratify_or_none(y)
    )
    return SplitPlan(np.sort(tr), np.sort(te), info={"test_frac": test_frac})


def temporal_split(
    df: pd.DataFrame,
    seed: int,
    train_days: Sequence[str] = TEMPORAL_TRAIN_DAYS,
    test_days: Sequence[str] = TEMPORAL_TEST_DAYS,
) -> SplitPlan:
    """Train on Mon-Wed, test on Thu-Fri. The seed is unused: the split is fixed by day."""
    del seed
    day = df[DAY_COL].to_numpy()
    tr = np.flatnonzero(np.isin(day, list(train_days)))
    te = np.flatnonzero(np.isin(day, list(test_days)))
    return SplitPlan(tr, te, info={"train_days": list(train_days), "test_days": list(test_days)})


def shortcut_removal_split(
    df: pd.DataFrame, seed: int, drop_features: Sequence[str] | None = None
) -> SplitPlan:
    """Same rows as ``random_split`` (same seed), minus the suspected artefact features."""
    plan = random_split(df, seed)
    wanted = list(drop_features) if drop_features is not None else list(SHORTCUT_CANDIDATES)
    plan.drop_columns = [c for c in wanted if c in df.columns]
    plan.info["shortcut_features_requested"] = wanted
    return plan


def cross_dataset_split(df: pd.DataFrame, seed: int) -> SplitPlan:
    raise NotImplementedError(
        "cross_dataset is a phase-5 stretch goal: it needs a shared CIC-IDS2017/UNSW-NB15 "
        "feature set. See docs/data.md#cross-dataset-feature-mapping. TODO(devaansh)."
    )


def build_split(
    setup: str, df: pd.DataFrame, seed: int, drop_features: Sequence[str] | None = None
) -> SplitPlan:
    if setup == "random":
        plan = random_split(df, seed)
    elif setup == "temporal":
        plan = temporal_split(df, seed)
    elif setup == "shortcut_removal":
        return shortcut_removal_split(df, seed, drop_features)
    elif setup == "cross_dataset":
        return cross_dataset_split(df, seed)
    else:
        raise ValueError(f"unknown setup {setup!r}; expected one of {SETUPS}")
    if drop_features:
        plan.drop_columns = [c for c in drop_features if c in df.columns]
    return plan
