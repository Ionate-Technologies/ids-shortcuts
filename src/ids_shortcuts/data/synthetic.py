"""Seeded, CIC-IDS2017-shaped synthetic dataset.

It lets the harness, models and attribution code run end to end before the real
data pipeline exists, and it has a **known planted shortcut** that attribution
methods can be checked against. The full ground truth is in docs/data.md
("Synthetic dataset: planted ground truth"). In short:

* ``Init_Win_bytes_forward`` == 29200 for ~97% of attack rows on Mon-Wed, but
  only ~25% on Thu-Fri (benign: ~3% on every day). This is the main artefact.
* ``Destination Port`` == 8080 for DoS on Mon-Wed and == 80 on Thu-Fri
  (benign uses 8080 ~1% of the time). This is a class-specific artefact.
* Weaker, *consistent* signal, expressed by only ~60% of attack rows
  (``REAL_SIGNAL_RATE``): attacks have lower ``Flow IAT Mean``, more
  ``SYN Flag Count``, plus class-specific shifts (``REAL_SIGNAL_FEATURES``).
* Some classes appear only on Thu/Fri (WebAttack, PortScan, Bot), which mirrors
  the CIC-IDS2017 temporal-split problem.
* ~2% duplicated flows (half exact copies, half with fresh identifiers), so
  dedup is exercised and has to run *after* identifiers are dropped.
* Identifier columns (Flow ID, Source IP, Destination IP, Timestamp) are present
  and leak the label (attacks come from one IP), so dropping them is tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ids_shortcuts.data.schema import BENIGN_LABEL, DAY_COL, DAYS, LABEL_COL

ATTACKS: tuple[str, ...] = ("DoS", "BruteForce", "WebAttack", "PortScan", "Bot")

# Class mix per capture day. Mon is benign-only, like CIC-IDS2017.
CLASS_MIX_BY_DAY: dict[str, dict[str, float]] = {
    "Mon": {BENIGN_LABEL: 1.0},
    "Tue": {BENIGN_LABEL: 0.85, "BruteForce": 0.15},
    "Wed": {BENIGN_LABEL: 0.70, "DoS": 0.30},
    "Thu": {BENIGN_LABEL: 0.85, "WebAttack": 0.07, "DoS": 0.08},
    "Fri": {BENIGN_LABEL: 0.65, "PortScan": 0.18, "Bot": 0.05, "DoS": 0.12},
}

SHORTCUT_WINDOW_VALUE = 29200
SHORTCUT_P_ATTACK_EARLY = 0.97  # Mon-Wed attack rows with window == 29200
SHORTCUT_P_ATTACK_LATE = 0.25  # Thu-Fri attack rows with window == 29200
SHORTCUT_P_BENIGN = 0.03  # benign rows with window == 29200, any day
REAL_SIGNAL_RATE = 0.6  # share of attack rows that express the (weak) real signal

# The planted ground truth, for attribution checks.
PLANTED_SHORTCUT_FEATURES: tuple[str, ...] = ("Init_Win_bytes_forward", "Destination Port")
REAL_SIGNAL_FEATURES: tuple[str, ...] = (
    "Flow IAT Mean",
    "SYN Flag Count",
    "Fwd Packet Length Mean",
    "Total Fwd Packets",
    "Fwd PSH Flags",
    "Idle Mean",
)
NOISE_FEATURES: tuple[str, ...] = ("Source Port",)

FEATURES: tuple[str, ...] = (
    "Source Port",
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "Fwd PSH Flags",
    "SYN Flag Count",
    "ACK Flag Count",
    "Average Packet Size",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "Active Mean",
    "Idle Mean",
)

_DAY_DATE = {d: f"2017-07-0{i + 3}" for i, d in enumerate(DAYS)}
_BENIGN_PORTS = np.array([80, 443, 53, 22, 21, 8080, 123, 137, 3389, 445])
_BENIGN_PORT_P = np.array([0.30, 0.36, 0.15, 0.04, 0.02, 0.01, 0.04, 0.03, 0.02, 0.03])
_BENIGN_WINDOWS = np.array([8192, 65535, 64240, 251, 2053, -1])


def generate(n: int = 6000, seed: int = 0, dup_rate: float = 0.02) -> pd.DataFrame:
    """Return a synthetic dataset in the canonical schema (with identifier columns)."""
    rng = np.random.default_rng(seed)

    day = rng.choice(np.array(DAYS), size=n)
    label = np.empty(n, dtype=object)
    for d, mix in CLASS_MIX_BY_DAY.items():
        m = day == d
        classes = np.array(list(mix.keys()), dtype=object)
        label[m] = rng.choice(classes, size=int(m.sum()), p=np.array(list(mix.values())))

    is_attack = label != BENIGN_LABEL
    early = np.isin(day, ["Mon", "Tue", "Wed"])

    def lognorm(mu, sigma):
        return rng.lognormal(mu, sigma, size=n)

    # --- base (benign-like) behaviour --------------------------------------
    duration = lognorm(11.0, 2.0)
    fwd_pkts = 1 + rng.poisson(8, size=n)
    bwd_pkts = rng.poisson(7, size=n)
    fwd_len_mean = lognorm(5.0, 0.8)
    bwd_len_mean = lognorm(5.5, 1.0)
    iat_log_shift = np.zeros(n)
    syn_p = np.full(n, 0.05)
    psh_p = np.full(n, 0.30)
    idle_mean = lognorm(10.0, 2.0)

    # --- weak, consistent "real" signal ------------------------------------
    # Only REAL_SIGNAL_RATE of attack rows express it, on every day.
    expr = is_attack & (rng.random(n) < REAL_SIGNAL_RATE)
    iat_log_shift[expr] -= 0.3
    syn_p[expr] = 0.12
    m = (label == "DoS") & expr
    bwd_pkts[m] = rng.poisson(5, size=int(m.sum()))
    m = (label == "BruteForce") & expr
    fwd_len_mean[m] *= np.exp(-0.3)
    m = (label == "WebAttack") & expr
    fwd_len_mean[m] *= np.exp(0.3)
    psh_p[m] = 0.50
    m = (label == "PortScan") & expr
    fwd_pkts[m] = 1 + rng.poisson(5, size=int(m.sum()))
    syn_p[m] = 0.30
    duration[m] = duration[m] * np.exp(-0.4)
    m = (label == "Bot") & expr
    idle_mean[m] *= np.exp(0.6)

    # Zero-duration flows -> inf rates, like the CIC "Flow Bytes/s" quirk.
    duration[rng.random(n) < 0.01] = 0.0

    tot_fwd = fwd_pkts * fwd_len_mean * rng.lognormal(0, 0.1, size=n)
    tot_bwd = bwd_pkts * bwd_len_mean * rng.lognormal(0, 0.1, size=n)
    pkts = fwd_pkts + bwd_pkts
    with np.errstate(divide="ignore", invalid="ignore"):
        secs = duration / 1e6
        flow_bytes_s = (tot_fwd + tot_bwd) / secs
        flow_pkts_s = pkts / secs
    flow_bytes_s[rng.random(n) < 0.005] = np.nan
    iat_mean = (duration / np.maximum(pkts - 1, 1)) * np.exp(iat_log_shift)
    iat_std = iat_mean * rng.gamma(2.0, 0.5, size=n)

    # --- planted shortcuts -------------------------------------------------
    p_win = np.where(
        is_attack,
        np.where(early, SHORTCUT_P_ATTACK_EARLY, SHORTCUT_P_ATTACK_LATE),
        SHORTCUT_P_BENIGN,
    )
    win_fwd = np.where(
        rng.random(n) < p_win,
        SHORTCUT_WINDOW_VALUE,
        rng.choice(_BENIGN_WINDOWS, size=n),
    )
    dst_port = rng.choice(_BENIGN_PORTS, size=n, p=_BENIGN_PORT_P)
    dos = label == "DoS"
    dst_port[dos & early] = 8080
    dst_port[dos & ~early] = 80
    bf = label == "BruteForce"
    dst_port[bf] = rng.choice([21, 22], size=int(bf.sum()))

    df = pd.DataFrame(
        {
            "Source Port": rng.integers(1024, 65536, size=n),
            "Destination Port": dst_port,
            "Flow Duration": duration.round(0),
            "Total Fwd Packets": fwd_pkts,
            "Total Backward Packets": bwd_pkts,
            "Total Length of Fwd Packets": tot_fwd.round(1),
            "Total Length of Bwd Packets": tot_bwd.round(1),
            "Fwd Packet Length Mean": fwd_len_mean.round(3),
            "Bwd Packet Length Mean": bwd_len_mean.round(3),
            "Flow Bytes/s": flow_bytes_s,
            "Flow Packets/s": flow_pkts_s,
            "Flow IAT Mean": iat_mean.round(3),
            "Flow IAT Std": iat_std.round(3),
            "Fwd IAT Mean": (iat_mean * rng.lognormal(0, 0.3, size=n)).round(3),
            "Bwd IAT Mean": (iat_mean * rng.lognormal(0, 0.3, size=n)).round(3),
            "Fwd PSH Flags": (rng.random(n) < psh_p).astype(int),
            "SYN Flag Count": (rng.random(n) < syn_p).astype(int),
            "ACK Flag Count": (rng.random(n) < 0.6).astype(int),
            "Average Packet Size": ((tot_fwd + tot_bwd) / np.maximum(pkts, 1)).round(3),
            "Init_Win_bytes_forward": win_fwd,
            "Init_Win_bytes_backward": rng.choice(_BENIGN_WINDOWS, size=n),
            "Active Mean": lognorm(8.0, 1.5).round(1),
            "Idle Mean": idle_mean.round(1),
        }
    )
    df = df[list(FEATURES)]

    # --- identifiers (leaky on purpose: attacks come from one host) --------
    src_ip = np.where(
        is_attack,
        "172.16.0.1",
        np.char.add("192.168.10.", rng.integers(2, 255, size=n).astype(str)),
    )
    dst_ip = np.char.add("10.0.0.", rng.integers(2, 255, size=n).astype(str))
    seconds = rng.integers(9 * 3600, 17 * 3600, size=n)
    ts = pd.to_datetime(pd.Series(day).map(_DAY_DATE)) + pd.to_timedelta(seconds, unit="s")
    df.insert(0, "Flow ID", _flow_ids(src_ip, dst_ip, df["Source Port"], df["Destination Port"]))
    df.insert(1, "Source IP", src_ip)
    df.insert(2, "Destination IP", dst_ip)
    df.insert(3, "Timestamp", ts.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy())
    df[DAY_COL] = day
    df[LABEL_COL] = label

    # --- duplicates ---------------------------------------------------------
    n_dup = int(round(dup_rate * n))
    if n_dup:
        src = rng.choice(n, size=n_dup, replace=False)
        dups = df.iloc[src].copy()
        fresh = np.arange(n_dup) % 2 == 1  # half get fresh identifiers
        dups.loc[dups.index[fresh], "Flow ID"] = [f"dup-{i}" for i in range(int(fresh.sum()))]
        dups.loc[dups.index[fresh], "Timestamp"] = "2017-07-08 00:00:00"
        df = pd.concat([df, dups], ignore_index=True)
        df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    return df


def _flow_ids(src_ip, dst_ip, sport, dport) -> np.ndarray:
    return np.array(
        [f"{s}-{d}-{sp}-{dp}-6" for s, d, sp, dp in zip(src_ip, dst_ip, sport, dport, strict=True)]
    )
