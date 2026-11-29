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

### Splits on CIC-IDS2017 (seed 0)

Dedup (before splitting, after dropping Flow ID, Source IP, Destination IP, Timestamp): 2,099,976 → 2,084,372 rows (15,604 exact duplicates removed; 0 rows with identical features but different labels).

| setup | label_mode | n_features | train | val | test | unseen in train | absent from test | post-drop cross-split dups | load s |
|---|---|---|---|---|---|---|---|---|---|
| random | multiclass | 84 | 1,500,747 | 166,750 | 416,875 | – | – | 0 | 11.9 |
| random | binary | 84 | 1,500,747 | 166,750 | 416,875 | – | – | 0 | 8.4 |
| temporal | binary | 84 | 1,065,616 | 118,402 | 900,354 | – | – | 0 | 4.0 |
| temporal | multiclass | 84 | 1,065,616 | 118,402 | 900,354 | Bot, DDoS, Infiltration, PortScan, WebAttack | BruteForce, DoS | 0 | 4.1 |
| shortcut_removal | multiclass | 80 | 1,500,747 | 166,750 | 416,875 | – | – | 34,315 | 17.2 |

Class counts per split:

- **random / multiclass**: train {'BENIGN': 1139108, 'Bot': 530, 'BruteForce': 4991, 'DDoS': 68504, 'DoS': 123584, 'Infiltration': 49433, 'PortScan': 114522, 'WebAttack': 75}; test {'BENIGN': 316419, 'Bot': 147, 'BruteForce': 1387, 'DDoS': 19029, 'DoS': 34329, 'Infiltration': 13731, 'PortScan': 31812, 'WebAttack': 21}
- **random / binary**: train {'BENIGN': 1139108, 'ATTACK': 361639}; test {'BENIGN': 316419, 'ATTACK': 100456}
- **temporal / binary**: train {'BENIGN': 904896, 'ATTACK': 160720}; test {'BENIGN': 576655, 'ATTACK': 323699}
- **temporal / multiclass**: train {'BENIGN': 904896, 'BruteForce': 6240, 'DoS': 154480}; test {'(unseen)': 323699, 'BENIGN': 576655}
- **shortcut_removal / multiclass**: train {'BENIGN': 1139108, 'Bot': 530, 'BruteForce': 4991, 'DDoS': 68504, 'DoS': 123584, 'Infiltration': 49433, 'PortScan': 114522, 'WebAttack': 75}; test {'BENIGN': 316419, 'Bot': 147, 'BruteForce': 1387, 'DDoS': 19029, 'DoS': 34329, 'Infiltration': 13731, 'PortScan': 31812, 'WebAttack': 21}

Generated by `uv run python scripts/report_splits.py --dataset cicids2017` ([#8](https://github.com/Ionate-Technologies/ids-shortcuts/issues/8)).
Load times are with the dedup cache warm (first load ~50 s). Peak memory for a full
`load_split` + preprocessing is ~2.3 GB RSS, so the data fits on a laptop or a Kaggle notebook.

#### Temporal split on CIC-IDS2017
- **Binary is the only meaningful temporal mode.** Train (Mon–Wed) contains BruteForce (Tue)
  and DoS (Wed); test (Thu–Fri) contains Infiltration, WebAttack (Thu) and PortScan, DDoS,
  Bot (Fri). **No attack family appears on both sides.** In multiclass mode the only class
  shared by train and test is BENIGN, so macro-F1 is meaningless. `gen_configs.py` therefore
  skips `cicids2017 / temporal / multiclass`.
- Temporal binary asks: *does "attack vs benign" learned from brute-force and DoS transfer to
  completely different attack types two days later?* That's a harder question than "same
  attacks, later time". Say so explicitly in the write-up.
- Attack share: 15% of train vs 36% of test, so PR-AUC baselines differ between setups.
  Compare models within a setup and look at gaps, not raw PR-AUC across setups.

#### Dedup on CIC-IDS2017
- 15,604 exact duplicates (0.7%) are removed **with Source Port in the key**. Source Port is a
  shortcut candidate, not an identifier, so it stays. Flows that differ *only* in their ephemeral
  source port (~187k in a rough per-day count) are therefore kept as distinct rows.
- **`shortcut_removal` re-creates 34,315 cross-split duplicates** once ports and window sizes
  are dropped (rows identical on the remaining 80 features land in both train and test).
  We keep the row split identical to `random` (the design rule), so this setup is mildly
  optimistic. The count is logged per run in `meta.post_drop_cross_split_duplicates`.
  **Decision (2026-11-29): keep the same rows as `random`, no re-dedup.** The colliding test rows
  are exact copies of training rows, so they can only *inflate* the `shortcut_removal` score.
  The measured `random − shortcut_removal` gap is therefore a **lower bound** on reliance on the
  dropped features: if a gap shows up, it's real. Re-deduping would change the test rows and break
  the "only the features differ" comparison. Report the collision count alongside the gap.
- 0 rows with identical features but different labels.

#### Shortcut candidates, checked against the real columns
All four `SHORTCUT_CANDIDATES` exist after renaming: `Source Port`, `Destination Port`,
`Init_Win_bytes_forward`, `Init_Win_bytes_backward` (corrected-release `FWD/Bwd Init Win Bytes`).
Other suspects to test with the single-feature probes ([#5](https://github.com/Ionate-Technologies/ids-shortcuts/issues/5))
before adding them: `min_seg_size_forward` (TCP header length), `Protocol`, `ICMP Code/Type`,
`Total TCP Flow Time`. See [related_work.md](related_work.md).

### Licence / citation

Checked 2026-11-29 against the official pages ([#9](https://github.com/Ionate-Technologies/ids-shortcuts/issues/9)).
This is our reading of the terms, not legal advice.

| Dataset | Terms as published | What we must do | What we must not do |
|---|---|---|---|
| CIC-IDS2017, original ([UNB page](https://www.unb.ca/cic/datasets/ids-2017.html)) | "publicly available for researchers"; users "should cite" Sharafaldin et al. (ICISSP 2018). No explicit licence or redistribution clause. | Cite [S18] | Re-host or redistribute the files (no licence grants it) |
| CIC-IDS2017, corrected ([DistriNet CNS2022 page](https://intrusion-detection.distrinet-research.be/CNS2022/)) | Public download; asks users to cite their papers. No explicit licence. | Cite Liu et al. 2022 [L22] and Engelen et al. 2021 [E21], **and** [S18] (it's derived from the UNB captures) | Re-host the files |
| UNSW-NB15 ([UNSW page](https://research.unsw.edu.au/projects/unsw-nb15-dataset)) | "Free use … for academic research purposes is hereby granted in perpetuity. Use for commercial purposes should be agreed by the authors." Cite the listed papers. | Cite the papers listed on the page | Use it commercially without the authors' agreement |

Consequences for this repo:
- **No dataset files in git, ever** (already enforced). The public repo will ship code plus
  the download script, which fetches from the original host and verifies the sha256.
- **Kaggle:** we don't upload a copy. Notebooks download the corrected zip themselves
  (`scripts/build_cicids2017.py --download`), which is the same as downloading it locally.
- **UNSW-NB15 use: decided (2026-11-29).** Ionate Technologies runs this study as **academic
  research, released open source**, which is the use UNSW-NB15's terms grant. No commercial use
  of the dataset is planned; if that ever changes, get the authors' agreement first.
  CIC-IDS2017 states no commercial restriction, only "for researchers".

Sizes (corrected CIC-IDS2017): zip 328 MB → 5 CSVs 1.15 GB → canonical parquet 315 MB
(+ 268 MB dedup cache, built on first load). 2,099,976 flows × 91 raw columns → 84 features. Peak RAM for one run's
data loading + preprocessing is ~2.3 GB. Fits a laptop and a Kaggle notebook (disk and RAM).

Required citations for the write-up: [S18], [E21], [L22] (and the UNSW-NB15 papers if phase 5 ships);
see [related_work.md](related_work.md).

---

## UNSW-NB15
Status: stub (phase 5). Source: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>.
Licence: free for academic research, commercial use by agreement (see the table above).
TODO(devaansh): download link and size, once phase 5 starts.
Features come from Argus/Bro-IDS, not CICFlowMeter, so the column sets differ.

### Cross-dataset feature mapping
TODO (phase 5): table mapping CIC-IDS2017 columns ↔ UNSW-NB15 columns with
semantics/unit notes. `cross_dataset` raises `NotImplementedError` until this exists.
