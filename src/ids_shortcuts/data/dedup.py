"""Cross-split de-duplication.

CIC-IDS2017 has many byte-identical flows. If a copy lands in train and another
in test, the test score measures memorisation. We remove exact duplicates on
(features + label) **before** splitting, and keep the first occurrence, so no
duplicate can appear in two splits.

This must run *after* identifier columns are dropped. Otherwise two copies
that differ only in Flow ID or Timestamp would survive.
"""

from __future__ import annotations

import pandas as pd

from ids_shortcuts.data.schema import DAY_COL, LABEL_COL


def _key_columns(df: pd.DataFrame) -> list[str]:
    # The day is bookkeeping, not part of the flow: identical flows on two days
    # are still duplicates.
    return [c for c in df.columns if c != DAY_COL]


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate flows. Return (deduped_df, counts for SplitBundle.meta)."""
    keys = _key_columns(df)
    dup_mask = df.duplicated(subset=keys, keep="first")
    out = df.loc[~dup_mask]
    feats = [c for c in keys if c != LABEL_COL]
    # Same features, different label: reported only, because it's a labelling-noise signal.
    conflicting = int(out.duplicated(subset=feats, keep=False).sum()) if feats else 0
    counts = {
        "rows_before": int(len(df)),
        "duplicates_removed": int(dup_mask.sum()),
        "rows_after": int(len(out)),
        "conflicting_label_rows": conflicting,
    }
    return out, counts


def cross_split_duplicates(*frames: pd.DataFrame) -> int:
    """Number of rows that appear (exactly, on the given columns) in more than one frame."""
    seen: dict[int, int] = {}
    for i, f in enumerate(frames):
        for h in set(pd.util.hash_pandas_object(f, index=False).tolist()):
            seen.setdefault(h, 0)
            seen[h] |= 1 << i
    return sum(1 for mask in seen.values() if mask & (mask - 1))
