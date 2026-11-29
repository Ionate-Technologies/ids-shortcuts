"""CIC-IDS2017: download, clean and normalise into the canonical schema.

Owner: Devaansh. Decision (issue #7): we use the **corrected re-release** by
Liu, Engelen, Lynar, Essam and Joosen (IEEE CNS 2022) as ``cicids2017``. The
original UNB release (Sharafaldin et al., ICISSP 2018) has documented
flow-construction and labelling errors (Engelen et al., 2021; Liu et al., 2022;
Lanvin et al., 2022). The original-release loader is kept, untested on real
files, for a later comparison row. Full reasoning: docs/data.md#decision-which-release.

Build:  ``uv run python scripts/build_cicids2017.py --download``
Input:  ``$IDS_DATA_DIR/cicids2017/raw/{monday..friday}.csv``
Output: ``$IDS_DATA_DIR/cicids2017/canonical.parquet`` + ``manifest.json``

Cleaning steps, each verified against the real files (see docs/data.md):

1. Strip whitespace from column names. The original release has leading spaces;
   the corrected one doesn't.
2. Rename to the canonical (original CIC-IDS2017) feature names, e.g.
   ``FWD Init Win Bytes`` -> ``Init_Win_bytes_forward``, so the synthetic data and
   both releases share one schema.
3. Drop the duplicated ``Fwd Header Length.1`` (original release only), but only
   after checking it equals ``Fwd Header Length``.
4. Drop leaky bookkeeping columns: ``id`` (row index, ordered by capture time)
   and ``Attempted Category`` (labelling metadata).
5. Labels: normalise the original release's mangled web-attack dash; relabel
   ``"<X> - Attempted"`` flows as BENIGN (the corrected release's authors'
   recommendation); map to attack families (``schema.CICIDS2017_LABEL_FAMILY``).
   The fine-grained label is kept in ``label_raw``.
6. Keep inf/NaN in ``Flow Bytes/s`` / ``Flow Packets/s`` as they are:
   ``preprocess.py`` imputes with *train* statistics. Floats go to float32.
7. Add ``day`` from the file name.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ids_shortcuts.data.schema import (
    BENIGN_LABEL,
    CICIDS2017_LABEL_FAMILY,
    DAY_COL,
    DAYS,
    LABEL_COL,
    LABEL_RAW_COL,
)

# Corrected release (CNS2022). Verified 2026-11-29: 328 MB zip, 5 CSVs, 2,099,976 rows.
CORRECTED_URL = (
    "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip"
)
CORRECTED_ZIP_SHA256 = "97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883"
EXPECTED_FILES: tuple[str, ...] = (
    "monday.csv",
    "tuesday.csv",
    "wednesday.csv",
    "thursday.csv",
    "friday.csv",
)

# Original UNB release (TrafficLabelling / MachineLearningCVE). Not used yet; the
# UNB server was offline on 2026-11-29. TODO(devaansh): verify names once downloaded.
ORIGINAL_FILES: tuple[str, ...] = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)

# Corrected-release column -> canonical (original CIC-IDS2017) name.
# Columns not listed keep their name (most are identical in both releases).
# Extra corrected-release features (Fwd/Bwd RST Flags, ICMP Code/Type,
# Total TCP Flow Time) are kept as features.
RENAME: dict[str, str] = {
    "Src IP": "Source IP",
    "Src Port": "Source Port",
    "Dst IP": "Destination IP",
    "Dst Port": "Destination Port",
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Total Length of Fwd Packets",
    "Total Length of Bwd Packet": "Total Length of Bwd Packets",
    "Packet Length Min": "Min Packet Length",
    "Packet Length Max": "Max Packet Length",
    "CWR Flag Count": "CWE Flag Count",  # the original release's (mis)spelling
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
    "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
    "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}

LEAKY_COLUMNS: tuple[str, ...] = ("id", "Attempted Category")
ATTEMPTED_SUFFIX = re.compile(r"\s*-\s*Attempted$")
INT_COLUMNS: tuple[str, ...] = ("Source Port", "Destination Port", "Protocol")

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
    """'Wednesday-workingHours.pcap_ISCX.csv' or 'wednesday.csv' -> 'Wed'."""
    m = re.match(r"[A-Za-z]+", Path(name).name)
    first = m.group(0).lower() if m else ""
    if first not in _DAY_PREFIX:
        raise ValueError(f"cannot derive capture day from filename {name!r}")
    day = _DAY_PREFIX[first]
    assert day in DAYS
    return day


def normalize_label(label: str) -> str:
    """Whitespace and the original release's mangled web-attack dash.

    Original release: 'Web Attack \\ufffd Brute Force' (or similar bytes) becomes
    'Web Attack - Brute Force'. Corrected-release labels pass through unchanged.
    """
    label = re.sub(r"\s+", " ", str(label).strip())
    return re.sub(r"^Web Attack\s*[^\w\s]+\s*", "Web Attack - ", label)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip names, drop the duplicated Fwd Header Length (if identical), rename to canonical."""
    df = df.rename(columns=lambda c: str(c).strip())
    dup = "Fwd Header Length.1"
    if dup in df.columns:
        if not df[dup].equals(df["Fwd Header Length"]):
            raise ValueError("'Fwd Header Length.1' differs from 'Fwd Header Length'; inspect it")
        df = df.drop(columns=[dup])
    return df.rename(columns=RENAME)


def read_raw_file(path: Path) -> pd.DataFrame:
    """Read one per-day CSV and add the ``day`` column."""
    df = pd.read_csv(path, engine="pyarrow", encoding_errors="replace")
    df[DAY_COL] = day_from_filename(Path(path).name)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Raw (one or more days concatenated) -> canonical schema."""
    df = normalize_columns(df)
    df = df.drop(columns=[c for c in LEAKY_COLUMNS if c in df.columns])

    raw = df[LABEL_COL].map(normalize_label)
    attempted = raw.str.contains(ATTEMPTED_SUFFIX)
    base = raw.str.replace(ATTEMPTED_SUFFIX, "", regex=True)
    unknown = sorted(set(base.unique()) - set(CICIDS2017_LABEL_FAMILY))
    if unknown:
        raise ValueError(f"unmapped CIC-IDS2017 labels: {unknown}; add them to schema.py")
    family = base.map(CICIDS2017_LABEL_FAMILY).where(~attempted, BENIGN_LABEL)
    df[LABEL_RAW_COL] = raw.astype("category")
    df[LABEL_COL] = family.astype(str)

    for c in df.columns:
        if c in INT_COLUMNS:
            df[c] = df[c].astype(np.int32)
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
        elif pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].astype(np.int64)
    return df.reset_index(drop=True)


def build_canonical(raw: Path | None = None, out: Path | None = None) -> Path:
    """raw CSVs -> canonical.parquet + manifest.json."""
    raw = Path(raw or raw_dir())
    out = Path(out or canonical_path())
    missing = [f for f in EXPECTED_FILES if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw CIC-IDS2017 files in {raw}: {missing}. "
            "Run scripts/build_cicids2017.py --download, or see docs/data.md."
        )
    frames, per_file = [], {}
    for f in EXPECTED_FILES:
        part = read_raw_file(raw / f)
        per_file[f] = int(len(part))
        frames.append(part)
    df = clean(pd.concat(frames, ignore_index=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    write_manifest(
        out,
        df,
        extra={
            "source": "CICIDS2017 corrected release (Liu et al., CNS 2022)",
            "source_url": CORRECTED_URL,
            "rows_per_file": per_file,
            "rows_per_label_raw": df[LABEL_RAW_COL].value_counts().to_dict(),
            "attempted_relabelled_benign": int(
                df[LABEL_RAW_COL].astype(str).str.contains(ATTEMPTED_SUFFIX).sum()
            ),
            "n_columns": int(df.shape[1]),
        },
    )
    return out


def write_manifest(parquet_path: Path, df: pd.DataFrame, extra: dict | None = None) -> Path:
    """Write manifest.json next to the parquet: row counts, class counts, sha256."""
    by_day = df[DAY_COL].value_counts().sort_index().to_dict() if DAY_COL in df else {}
    manifest = {
        "file": parquet_path.name,
        "sha256": sha256_file(parquet_path),
        "n_rows": int(len(df)),
        "rows_per_day": by_day,
        "rows_per_label": df[LABEL_COL].value_counts().to_dict() if LABEL_COL in df else {},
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
            f"{path} not found. Build it with: uv run python scripts/build_cicids2017.py --download"
        )
    return pd.read_parquet(path)
