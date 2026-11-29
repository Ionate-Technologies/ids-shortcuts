"""CIC-IDS2017 cleaning on tiny hand-made CSVs (no real data in git)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ids_shortcuts.data import cicids2017 as cic
from ids_shortcuts.data.loaders import load_split
from ids_shortcuts.data.schema import IDENTIFIER_COLS, LABEL_COL, LABEL_RAW_COL

# Corrected-release header subset (real names, same order as the files).
CORRECTED_COLS = [
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "FWD Init Win Bytes",
    "Bwd Init Win Bytes",
    "Fwd Seg Size Min",
    "Label",
    "Attempted Category",
]


def _corrected_frame(labels: list[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(labels)
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "Flow ID": [f"f{i}" for i in range(n)],
            "Src IP": "192.168.10.5",
            "Src Port": rng.integers(1024, 65535, n),
            "Dst IP": "192.168.10.50",
            "Dst Port": rng.choice([80, 443, 21], n),
            "Protocol": 6,
            "Timestamp": "2017-07-04 12:00:00.000000",
            "Flow Duration": rng.integers(0, 10_000, n),
            "Total Fwd Packet": rng.integers(1, 20, n),
            "Total Bwd packets": rng.integers(0, 20, n),
            "Flow Bytes/s": rng.random(n) * 1e5,
            "Flow Packets/s": rng.random(n) * 1e3,
            "FWD Init Win Bytes": rng.choice([29200, 8192], n),
            "Bwd Init Win Bytes": rng.choice([0, 65535], n),
            "Fwd Seg Size Min": 20,
            "Label": labels,
            "Attempted Category": [0 if "Attempted" in lbl else -1 for lbl in labels],
        }
    )[CORRECTED_COLS]


DAY_LABELS = {
    "monday.csv": ["BENIGN"] * 30,
    "tuesday.csv": ["BENIGN"] * 20 + ["FTP-Patator"] * 8 + ["SSH-Patator - Attempted"] * 2,
    "wednesday.csv": ["BENIGN"] * 20 + ["DoS Hulk"] * 6 + ["Heartbleed"] * 4,
    "thursday.csv": ["BENIGN"] * 20 + ["Web Attack - XSS"] * 5 + ["Infiltration - Portscan"] * 5,
    "friday.csv": ["BENIGN"] * 20 + ["Portscan"] * 5 + ["DDoS"] * 3 + ["Botnet"] * 2,
}


@pytest.fixture
def fake_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("IDS_DATA_DIR", str(tmp_path))
    raw = tmp_path / "cicids2017" / "raw"
    raw.mkdir(parents=True)
    for i, (f, labels) in enumerate(DAY_LABELS.items()):
        df = _corrected_frame(labels, seed=i)
        df.loc[0, "Flow Bytes/s"] = np.inf  # the zero-duration quirk
        if f == "monday.csv":  # one exact duplicate flow, with a different id/Flow ID
            dup = df.iloc[[1]].copy()
            dup["id"], dup["Flow ID"] = 999, "dup"
            df = pd.concat([df, dup], ignore_index=True)
        df.to_csv(raw / f, index=False)
    return tmp_path


def test_day_from_filename():
    assert cic.day_from_filename("wednesday.csv") == "Wed"
    assert cic.day_from_filename("Wednesday-workingHours.pcap_ISCX.csv") == "Wed"
    assert cic.day_from_filename("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv") == "Thu"
    with pytest.raises(ValueError):
        cic.day_from_filename("README.csv")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Web Attack � Brute Force", "Web Attack - Brute Force"),
        ("Web Attack \u0096 XSS", "Web Attack - XSS"),
        ("Web Attack - SQL Injection", "Web Attack - SQL Injection"),
        ("  BENIGN ", "BENIGN"),
        ("DoS Hulk - Attempted", "DoS Hulk - Attempted"),
    ],
)
def test_normalize_label(raw, expected):
    assert cic.normalize_label(raw) == expected


def test_normalize_columns_original_quirks():
    df = pd.DataFrame(
        {
            " Destination Port": [80],
            " Fwd Header Length": [20],
            " Fwd Header Length.1": [20],
            " Label": ["BENIGN"],
        }
    )
    out = cic.normalize_columns(df)
    assert list(out.columns) == ["Destination Port", "Fwd Header Length", "Label"]
    df[" Fwd Header Length.1"] = [40]
    with pytest.raises(ValueError, match="differs"):
        cic.normalize_columns(df)


def test_clean_corrected_release():
    raw = _corrected_frame(["BENIGN", "DoS Hulk - Attempted", "Portscan", "Heartbleed"])
    raw["day"] = "Wed"
    out = cic.clean(raw)
    assert "id" not in out and "Attempted Category" not in out
    for new in ("Source IP", "Destination Port", "Init_Win_bytes_forward", "min_seg_size_forward"):
        assert new in out.columns
    assert out[LABEL_COL].tolist() == ["BENIGN", "BENIGN", "PortScan", "DoS"]
    assert out[LABEL_RAW_COL].astype(str).tolist()[1] == "DoS Hulk - Attempted"
    assert out["Flow Bytes/s"].dtype == np.float32
    assert out["Destination Port"].dtype == np.int32


def test_clean_rejects_unknown_labels():
    raw = _corrected_frame(["BENIGN", "Martian Attack"])
    raw["day"] = "Mon"
    with pytest.raises(ValueError, match="unmapped"):
        cic.clean(raw)


def test_build_canonical_and_manifest(fake_data_dir):
    out = cic.build_canonical()
    df = pd.read_parquet(out)
    manifest = json.loads(out.with_name("manifest.json").read_text())
    assert manifest["sha256"] == cic.sha256_file(out)
    assert manifest["n_rows"] == len(df) == sum(len(v) for v in DAY_LABELS.values()) + 1
    assert manifest["rows_per_day"]["Mon"] == 31
    assert manifest["attempted_relabelled_benign"] == 2
    assert set(df["day"]) == {"Mon", "Tue", "Wed", "Thu", "Fri"}
    assert np.isinf(df["Flow Bytes/s"]).sum() == 5  # kept for train-only imputation


def test_build_canonical_missing_files(tmp_path, monkeypatch):
    monkeypatch.setenv("IDS_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="build_cicids2017"):
        cic.build_canonical()


def test_load_split_on_fake_cicids2017_uses_cache(fake_data_dir):
    cic.build_canonical()
    b = load_split("cicids2017", "temporal", "binary", seed=0, val_frac=0.2)
    assert not set(IDENTIFIER_COLS) & set(b.feature_names)
    assert LABEL_RAW_COL not in b.feature_names
    assert b.meta["dedup"]["duplicates_removed"] == 1
    cache = fake_data_dir / "cicids2017" / "canonical.dedup.parquet"
    assert cache.exists()
    b2 = load_split("cicids2017", "temporal", "binary", seed=0, val_frac=0.2)
    pd.testing.assert_frame_equal(b.X_test, b2.X_test)
    assert b2.meta["dedup"] == b.meta["dedup"]

    # Rebuilding the canonical parquet invalidates the cache
    info = fake_data_dir / "cicids2017" / "canonical.dedup.json"
    stale = json.loads(info.read_text())
    stale["source_sha256"] = "0" * 64
    stale["dedup"]["duplicates_removed"] = 12345
    info.write_text(json.dumps(stale))
    b3 = load_split("cicids2017", "temporal", "binary", seed=0, val_frac=0.2)
    assert b3.meta["dedup"]["duplicates_removed"] == 1
