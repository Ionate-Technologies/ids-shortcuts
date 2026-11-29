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

Status: **built**, owner Devaansh ([#7](https://github.com/Ionate-Technologies/ids-shortcuts/issues/7)).
Code: [`src/ids_shortcuts/data/cicids2017.py`](../src/ids_shortcuts/data/cicids2017.py),
[`scripts/build_cicids2017.py`](../scripts/build_cicids2017.py).

### Decision: which release
We use the **corrected re-release** by Liu, Engelen, Lynar, Essam & Joosen
(*Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018*,
IEEE CNS 2022) as `dataset: cicids2017`. Decided 2026-11-29.

Why:
- The original release (Sharafaldin et al., ICISSP 2018) has documented flow-construction
  and labelling errors (Engelen et al., 2021, report >20% of traces reconstructed or relabelled;
  Liu et al., 2022; Lanvin et al., 2022). A shortcut study on mislabelled data would mix
  "the model learned an artefact" with "the label was wrong".
- The corrected release keeps identifiers (Flow ID, IPs, ports, Timestamp), so our
  identifier-drop and port-shortcut logic applies, and it publishes its labelling logic.
- The official UNB download server was offline for maintenance on 2026-11-29.

Follow-up: add the original release as `cicids2017_original` for a comparison row
("how much of the published >99% is label noise vs shortcut?"). The loader
(`ORIGINAL_FILES`, the quirk handling in `normalize_columns` / `normalize_label`) is in place
but untested on the real files. TODO(devaansh) once UNB is back online.

### CIC-IDS2017 manual download
Automated:
```bash
uv run python scripts/build_cicids2017.py --download
```
This downloads `CICIDS2017_improved.zip` from
<https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip>
(documentation: <https://intrusion-detection.distrinet-research.be/CNS2022/>), checks its
sha256 (`97fdb91d…48883`, 343,549,013 bytes, last modified 2023-04-27), extracts the 5 per-day
CSVs to `$IDS_DATA_DIR/cicids2017/raw/` and builds `canonical.parquet` + `manifest.json` (~25 s).
Manual: download the zip yourself, unzip into `raw/`, and run the script without `--download`.

| File | Rows | Day |
|---|---|---|
| monday.csv | 371,624 | Mon |
| tuesday.csv | 322,078 | Tue |
| wednesday.csv | 496,641 | Wed |
| thursday.csv | 362,076 | Thu |
| friday.csv | 547,557 | Fri |
| **total** | **2,099,976** | 91 columns, 1.15 GB CSV → 315 MB parquet |

### Quirks: verified against the files (2026-11-29)
| Quirk (from the original release) | In the corrected release? | Handling |
|---|---|---|
| Leading spaces in column names | **No** | `normalize_columns` strips anyway (needed for the original) |
| Duplicated `Fwd Header Length` (`.1`) | **No** | dropped only after an equality check (original only) |
| `inf` in `Flow Bytes/s` / `Flow Packets/s` | **Yes**, 5 rows each (Mon 3, Wed 1, Thu 1); no NaN anywhere | kept; `preprocess.py` imputes with train medians |
| Odd characters in web-attack labels | **No** (`Web Attack - XSS` etc.) | `normalize_label` fixes the original's mangled dash |
| Labelling / flow-extraction errors | Fixed by the re-release | n/a |
| *New:* `<X> - Attempted` labels (flows with no malicious payload) | 11,979 flows (Tue 39, Wed 5,876, Thu 1,997, Fri 4,067) | relabelled **BENIGN**, as the authors recommend; raw label kept in `label_raw` |
| *New:* `id` column (row index in capture order) and `Attempted Category` | leak the label | dropped in `clean()` |
| *New:* different column names (`Src IP`, `FWD Init Win Bytes`, …) | — | renamed to the original CIC names (`cicids2017.RENAME`) |
| *New:* extra features `Fwd/Bwd RST Flags`, `ICMP Code/Type`, `Total TCP Flow Time` | — | kept as features (84 features after identifier drop) |

### Label mapping
Canonical `Label` = attack family (`schema.CICIDS2017_LABEL_FAMILY`); `label_raw` keeps the source label.

| Family | Source labels (corrected release) | Flows | Days |
|---|---|---|---|
| BENIGN | BENIGN + all `- Attempted` | 1,594,545 | all |
| DoS | DoS Hulk, GoldenEye, Slowloris, Slowhttptest, Heartbleed (11) | 171,645 | Wed |
| PortScan | Portscan | 159,066 | Fri |
| DDoS | DDoS | 95,144 | Fri |
| Infiltration | Infiltration (36), Infiltration - Portscan (71,767) | 71,803 | Thu |
| BruteForce | FTP-Patator, SSH-Patator | 6,933 | Tue |
| Bot | Botnet | 736 | Fri |
| WebAttack | Web Attack - Brute Force / XSS / SQL Injection | 104 | Thu |

Choices to revisit if needed: Heartbleed (11 flows) folded into DoS; "Infiltration - Portscan"
kept with Infiltration (it's the campaign's internal scan from the compromised host), not PortScan.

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
