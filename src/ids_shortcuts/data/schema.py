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
LABEL_RAW_COL = "label_raw"  # fine-grained source label, kept for analysis, never a feature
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
META_COLS: tuple[str, ...] = (LABEL_COL, LABEL_RAW_COL, DAY_COL)

# Features suspected to be capture artefacts, not attack behaviour.
# IPs and timestamps are already removed as identifiers; ports and TCP
# window/TTL-like fields are what remain. The ``shortcut_removal`` setup drops
# these, and ``DataCfg.drop_features`` can override the list per run.
# Reviewed against the literature (docs/related_work.md, "How this changes our design"):
# add features only with evidence from the single-feature probes (#5) or a cited source.
# Suspects: min_seg_size_forward, Protocol, ICMP Code/Type, Total TCP Flow Time.
SHORTCUT_CANDIDATES: tuple[str, ...] = (
    "Source Port",
    "Destination Port",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
)

# Raw CIC-IDS2017 label -> attack family (the canonical ``Label``).
# Covers both the original release (after normalize_label) and the corrected
# CNS2022 release. Unknown labels make cicids2017.clean() fail loudly.
# Decisions (see docs/data.md#label-mapping):
# * Heartbleed (11 flows) is folded into DoS: too small to be its own class.
# * "Infiltration - Portscan" (corrected release, Thu) stays Infiltration: it's
#   part of the infiltration campaign, run from the compromised host.
# * "- Attempted" flows are relabelled BENIGN before this lookup (authors' advice).
CICIDS2017_LABEL_FAMILY: dict[str, str] = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "Heartbleed": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "Portscan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Web Attack - SQL Injection": "WebAttack",
    "Infiltration": "Infiltration",
    "Infiltration - Portscan": "Infiltration",
    "Bot": "Bot",
    "Botnet": "Bot",
}


def feature_columns(columns) -> list[str]:
    """Columns that are model features: not identifiers and not meta."""
    excluded = set(IDENTIFIER_COLS) | set(META_COLS)
    return [c for c in columns if c not in excluded]
