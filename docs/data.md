# Data notes

All datasets are loaded into one **canonical schema** ([`src/ids_shortcuts/data/schema.py`](../src/ids_shortcuts/data/schema.py)):
CIC-IDS2017 feature names (leading spaces stripped), a `Label` column (benign = `BENIGN`),
a `day` column (`Mon`…`Fri`), and optionally identifier columns, which the harness drops.

Data lives outside git under `$IDS_DATA_DIR` (default `./data_cache/`, gitignored).
**Never commit raw or processed data.** The pre-commit hook blocks files > 1 MB.

---

## Synthetic dataset: planted ground truth

Generator: [`src/ids_shortcuts/data/synthetic.py`](../src/ids_shortcuts/data/synthetic.py)
(`generate(n=6000, seed=0)`). The harness always uses dataset seed 0, so the run
seed changes splits and models, not the data.

**Class mix by day** (Mon is benign-only, like CIC-IDS2017):

| Day | BENIGN | BruteForce | DoS | WebAttack | PortScan | Bot |
|---|---|---|---|---|---|---|
| Mon | 100% | | | | | |
| Tue | 85% | 15% | | | | |
| Wed | 70% | | 30% | | | |
| Thu | 85% | | 8% | 7% | | |
| Fri | 65% | | 12% | | 18% | 5% |

→ WebAttack, PortScan and Bot exist **only on Thu/Fri** (absent from `temporal` train);
BruteForce exists only on Tue (absent from `temporal` test).

**Planted shortcuts (artefacts). These are the "right answer" for attribution:**

| Feature | Mon–Wed | Thu–Fri | Benign (any day) |
|---|---|---|---|
| `Init_Win_bytes_forward` == 29200 | 97% of attack rows | 25% of attack rows | 3% |
| `Destination Port` | DoS always 8080 | DoS always 80 | 8080 in ~1% |

**Real (weak, consistent) signal.** Only ~60% of attack rows express it (`REAL_SIGNAL_RATE`), on every day:
lower `Flow IAT Mean`, higher `SYN Flag Count` rate; plus per-class shifts:
DoS fewer `Total Backward Packets`; BruteForce smaller / WebAttack larger
`Fwd Packet Length Mean`; WebAttack more `Fwd PSH Flags`; PortScan fewer
`Total Fwd Packets`, shorter `Flow Duration`, more SYN; Bot larger `Idle Mean`.
BruteForce uses destination ports 21/22.

**Noise.** `Source Port` is uniform random (a shortcut *candidate* that carries no signal).

**Other quirks reproduced.** ~1% zero-duration flows → `inf` in `Flow Bytes/s` and
`Flow Packets/s`; ~0.5% `NaN` in `Flow Bytes/s`; ~2% duplicated flows (half exact copies,
half with fresh Flow ID/Timestamp, so dedup must run after identifier removal);
identifier columns leak the label (all attacks come from `172.16.0.1`).

**Reference numbers** (sklearn `HistGradientBoostingClassifier`, seed 0, binary).
These are a sanity check only, not results:

| Setup | macro-F1 | PR-AUC | FPR@95% recall |
|---|---|---|---|
| random | 0.80 | 0.77 | 0.71 |
| shortcut_removal | 0.67 | 0.62 | 0.84 |
| temporal | 0.44 | 0.34 | 0.92 |

Expected attribution behaviour: on `temporal` (Mon–Wed train), `Init_Win_bytes_forward`
and `Destination Port` should dominate. A method that doesn't surface them is broken.

---

## CIC-IDS2017

Status: **stub**, owner Devaansh. See [#7](https://github.com/Ionate-Technologies/ids-shortcuts/issues/7) and
[`src/ids_shortcuts/data/cicids2017.py`](../src/ids_shortcuts/data/cicids2017.py).

### CIC-IDS2017 manual download
1. Get the dataset from the Canadian Institute for Cybersecurity (University of New Brunswick).
   TODO(devaansh): add the verified official download URL and the date accessed.
2. Prefer the **TrafficLabelling** CSVs (they include Flow ID, IPs, ports, Timestamp).
   The **MachineLearningCVE** variant lacks IPs and timestamps.
3. Put the 8 per-day CSVs in `$IDS_DATA_DIR/cicids2017/raw/`
   (expected names in `cicids2017.EXPECTED_FILES`; verify them).
4. Build: `uv run python -c "from ids_shortcuts.data.cicids2017 import build_canonical; build_canonical()"`
   (TODO(devaansh): implement; writes `canonical.parquet` + `manifest.json`).

### Known quirks: verify each one, don't assume
- [ ] Leading spaces in column names.
- [ ] Duplicated `Fwd Header Length` column.
- [ ] `inf` / `NaN` in `Flow Bytes/s` and `Flow Packets/s`. Leave them as is; `preprocess.py` imputes with *train* medians.
- [ ] Odd characters in web-attack label strings (mangled dash).
- [ ] Documented labelling and flow-extraction errors in the original release
      (e.g. Engelen et al., 2021, *Troubleshooting an intrusion detection dataset: the CICIDS2017 case study*).
      **TODO(devaansh): decide original vs corrected re-release, and record the decision and reasoning here.**
- [ ] Exact-duplicate rate and conflicting-label rows (reported in `SplitBundle.meta["dedup"]`).

### Licence / citation
TODO(devaansh): confirm the terms of use and the required citation from the official source ([#9](https://github.com/Ionate-Technologies/ids-shortcuts/issues/9)).
Record here whether a private derived Kaggle Dataset is allowed.

---

## UNSW-NB15
Status: stub (phase 5). TODO(devaansh): source URL, licence, size.
Features come from Argus/Bro-IDS, not CICFlowMeter, so the column sets differ.

### Cross-dataset feature mapping
TODO (phase 5): table mapping CIC-IDS2017 columns ↔ UNSW-NB15 columns with
semantics/unit notes. `cross_dataset` raises `NotImplementedError` until this exists.
