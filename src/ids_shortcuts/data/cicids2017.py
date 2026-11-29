"""CIC-IDS2017: download, clean and normalise into the canonical schema.

STATUS: STUB. Owner: Devaansh. TODO(devaansh), tracked in the "CIC-IDS2017
download + cleaning" issue. See docs/data.md for the manual download step.

Input: the 8 per-day CSVs, placed by hand under ``$IDS_DATA_DIR/cicids2017/raw/``.
Two variants exist:

* ``MachineLearningCVE``: ~78 features + Label. **No** Flow ID / IPs / Timestamp.
* ``TrafficLabelling``: the same plus Flow ID, Source/Destination IP, Source Port
  and Timestamp. Prefer this one: the identifier-drop logic and the Source Port
  shortcut candidate only make sense when those columns exist.

Output: ``$IDS_DATA_DIR/cicids2017/canonical.parquet`` (canonical schema, see
data/schema.py) plus ``manifest.json`` with per-file and per-class row counts
and the parquet's sha256.

Known quirks. **Verify each one against the actual files; don't assume:**

1. Column names have leading spaces (e.g. " Destination Port"). Strip them.
2. ``Fwd Header Length`` appears twice (the second is often loaded as
   "Fwd Header Length.1"). Check that they're identical, then keep one.
3. ``Flow Bytes/s`` and ``Flow Packets/s`` contain inf and NaN
   (zero-duration flows). Keep them as inf/NaN here: ``preprocess.py`` imputes
   with *train* statistics. Don't impute with global stats in this module.
4. The web-attack labels contain a mangled dash character
   ("Web Attack � Brute Force" or similar, depending on encoding).
   Normalise to "Web Attack - Brute Force" etc. (``normalize_label``).
5. There are documented labelling and flow-extraction errors in the original
   release (e.g. Engelen et al., 2021, "Troubleshooting an intrusion detection
   dataset: the CICIDS2017 case study"). A corrected re-release exists.
   TODO(devaansh): DECISION NEEDED: original vs corrected re-release. Record
   the choice and its reasoning in docs/data.md before building splits.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

from ids_shortcuts.data.schema import DAY_COL, DAYS

# TODO(devaansh): verify these exact names (casing and spelling are inconsistent in the release).
EXPECTED_FILES: tuple[str, ...] = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)

_DAY_PREFIX = {
    "monday": "Mon",
    "tuesday": "Tue",
    "wednesday": "Wed",
    "thursday": "Thu",
    "friday": "Fri",
}


def data_dir() -> Path:
    return Path(os.environ.get("IDS_DATA_DIR", "./data_cache")) / "cicids2017"


def raw_dir() -> Path:
    return data_dir() / "raw"


def canonical_path() -> Path:
    return data_dir() / "canonical.parquet"


def day_from_filename(name: str) -> str:
    """'Wednesday-workingHours.pcap_ISCX.csv' -> 'Wed'."""
    first = Path(name).name.split("-")[0].lower()
    if first not in _DAY_PREFIX:
        raise ValueError(f"cannot derive capture day from filename {name!r}")
    day = _DAY_PREFIX[first]
    assert day in DAYS
    return day


def normalize_label(label: str) -> str:
    """Normalise raw label strings (whitespace and the mangled web-attack dash)."""
    label = label.strip()
    # TODO(devaansh): confirm which byte sequences actually occur in the files.
    return re.sub(r"^Web Attack\s*\S+\s*", "Web Attack - ", label)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names.

    TODO(devaansh): handle the duplicated Fwd Header Length column.
    """
    return df.rename(columns=lambda c: c.strip())


def read_raw_file(path: Path) -> pd.DataFrame:
    """Read one per-day CSV and add the ``day`` column. TODO(devaansh): dtypes, encoding."""
    raise NotImplementedError("TODO(devaansh): read_raw_file; see module docstring")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the quirk fixes above and return the canonical schema. TODO(devaansh)."""
    raise NotImplementedError("TODO(devaansh): clean; see module docstring")


def build_canonical() -> Path:
    """raw CSVs -> canonical.parquet + manifest.json. TODO(devaansh)."""
    missing = [f for f in EXPECTED_FILES if not (raw_dir() / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw CIC-IDS2017 files in {raw_dir()}: {missing}. "
            "See docs/data.md#cic-ids2017-manual-download."
        )
    raise NotImplementedError("TODO(devaansh): build_canonical")


def write_manifest(parquet_path: Path, df: pd.DataFrame, extra: dict | None = None) -> Path:
    """Write manifest.json next to the parquet: row counts, class counts, sha256."""
    manifest = {
        "file": parquet_path.name,
        "sha256": sha256_file(parquet_path),
        "n_rows": int(len(df)),
        "rows_per_day": df[DAY_COL].value_counts().sort_index().to_dict() if DAY_COL in df else {},
        "rows_per_label": df["Label"].value_counts().to_dict() if "Label" in df else {},
        **(extra or {}),
    }
    out = parquet_path.with_name("manifest.json")
    out.write_text(json.dumps(manifest, indent=2, default=int))
    return out


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_canonical() -> pd.DataFrame:
    path = canonical_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The CIC-IDS2017 pipeline is not built yet "
            "(TODO(devaansh)); use dataset: synthetic for now."
        )
    return pd.read_parquet(path)
