"""UNSW-NB15: loader for the cross-dataset stretch goal (phase 5).

STATUS: STUB. Owner: Devaansh. TODO(devaansh).

UNSW-NB15 features are produced by Argus/Bro-IDS, not CICFlowMeter, so most
columns don't map 1:1 onto CIC-IDS2017 names. The ``cross_dataset`` setup needs
a documented shared feature set first (docs/data.md#cross-dataset-feature-mapping).
UNSW-NB15 also has no Mon-Fri structure; a ``day`` column must be synthesised or
the temporal setup marked as not applicable.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def data_dir() -> Path:
    return Path(os.environ.get("IDS_DATA_DIR", "./data_cache")) / "unswnb15"


def load_canonical() -> pd.DataFrame:
    raise NotImplementedError(
        "UNSW-NB15 loader is a phase-5 stretch goal (TODO(devaansh)). See docs/data.md."
    )
