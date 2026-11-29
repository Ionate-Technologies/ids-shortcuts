"""Canonical schema shared by every dataset (synthetic, CIC-IDS2017, UNSW-NB15).

Every loader must return a DataFrame in this schema:

* feature columns, named with the CIC-IDS2017 names (leading spaces stripped),
* ``LABEL_COL``: the raw class string, with benign rows equal to ``BENIGN_LABEL``,
* ``DAY_COL``: the capture day, one of ``DAYS`` (used by the temporal split),
* optionally, identifier columns (``IDENTIFIER_COLS``). The harness drops these at
  load time, so they never reach a model.

Splits, dedup and preprocessing only rely on the names defined here.
"""

from __future__ import annotations

LABEL_COL = "Label"
DAY_COL = "day"
BENIGN_LABEL = "BENIGN"
ATTACK_LABEL = "ATTACK"  # class name used for the attack class in binary mode

DAYS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri")
TEMPORAL_TRAIN_DAYS: tuple[str, ...] = ("Mon", "Tue", "Wed")
TEMPORAL_TEST_DAYS: tuple[str, ...] = ("Thu", "Fri")

# Columns that identify a flow or its endpoints/time. They are dropped at load time.
# They're kept in the raw frame only so the drop logic can be tested.
IDENTIFIER_COLS: tuple[str, ...] = (
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
)

# Non-feature bookkeeping columns. They're needed for splitting, then removed from X.
META_COLS: tuple[str, ...] = (LABEL_COL, DAY_COL)

# Features suspected to be capture artefacts, not attack behaviour.
# IPs and timestamps are already removed as identifiers; ports and TCP
# window/TTL-like fields are what remain. The ``shortcut_removal`` setup drops
# these, and ``DataCfg.drop_features`` can override the list per run.
# TODO(devaansh): extend with literature findings (docs/related_work.md).
SHORTCUT_CANDIDATES: tuple[str, ...] = (
    "Source Port",
    "Destination Port",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
)

# Raw CIC-IDS2017 label -> coarse attack family (used if we collapse classes).
# The web-attack labels contain a mangled dash in the raw CSVs; normalise it
# before looking labels up here (see data/cicids2017.py::normalize_label).
# TODO(devaansh): verify the exact raw strings against the downloaded files.
CICIDS2017_LABEL_FAMILY: dict[str, str] = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "Heartbleed": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Infiltration": "Infiltration",
    "Bot": "Bot",
}


def feature_columns(columns) -> list[str]:
    """Columns that are model features: not identifiers and not meta."""
    excluded = set(IDENTIFIER_COLS) | set(META_COLS)
    return [c for c in columns if c not in excluded]
