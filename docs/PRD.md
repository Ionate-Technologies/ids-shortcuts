# PRD: `ids-shortcuts`

> **Do intrusion-detection models learn attacks, or dataset shortcuts?**
> A reproducible case study on CIC-IDS2017 (UNSW-NB15 as a stretch goal).

| | |
|---|---|
| **Owners** | Devaansh Pathak ([@DevaanshPathak](https://github.com/DevaanshPathak)), Chirag Kalra ([@ChiragKalra14](https://github.com/ChiragKalra14)) |
| **Org** | Ionate Technologies |
| **Status** | Done: phases 1–4 and 6 complete; phase 5 (cross-dataset stretch) dropped. Results: [docs/writeup.md](writeup.md) |
| **Tracking** | [GitHub issues](https://github.com/Ionate-Technologies/ids-shortcuts/issues) · [Milestones](https://github.com/Ionate-Technologies/ids-shortcuts/milestones) |
| **Timeline** | **2026-12-01 → 2026-12-19** (see [§5.0](#50-timeline)) |

**How to use this document:** each requirement below is a checkbox. Tick it (in a PR)
when the linked issue's acceptance criteria are met and the PR is merged. Every
checkbox links the issue that tracks it and the file(s) where the work happens.
New to the repo? Read [§8 Where things live](#8-where-things-live) first, then
[CONTRIBUTING.md](../CONTRIBUTING.md).

---

## 1. Problem

Papers often report >99% accuracy on CIC-IDS2017. Two things are known about that dataset:

1. **Artefact features.** Fields such as ports, TCP initial window sizes / TTL-like
   values, IPs and timestamps can separate attack traffic because of *how the capture
   was staged*, not because of attack behaviour.
2. **Easy splits.** Random 80/20 splits put near-identical flows from the same attack
   session in both train and test, and dedup is often skipped.

So a high random-split score may measure shortcut learning, not detection ability.

## 2. Hypothesis and headline result

**H1:** For every model family, the score on a *random* split is substantially higher
than on *honest* splits (temporal, shortcut-removed), and the gap is explained by a
small set of artefact features.

**Headline result:** for each model, the **drop from the `random` score to each honest
split** (macro-F1, plus PR-AUC and FPR at 95% recall), mean ± std over 3 seeds,
produced by [`scripts/make_results_table.py`](../scripts/make_results_table.py).
Attribution (phase 4) then shows *which* features the models leaned on.

## 3. Goals and non-goals

**Goals**
- A harness where every model gets **identical data, preprocessing, HPO budget and seeds**.
- Leakage hygiene **enforced by the harness**, not left to each model.
- Four experimental setups and five model families, 3 seeds each.
- Attribution evidence that ties the score gap to specific features.
- Fully reproducible: configs in git, every result row traceable to a commit + config hash.

**Non-goals (for now)**
- New SOTA detectors. Real-time / streaming deployment. Packet-level (pcap) models.
- Experiment-tracking services, Hydra, Docker.

## 4. Study design

### 4.1 Datasets
| Dataset | Role | Status |
|---|---|---|
| Synthetic (CIC-shaped, planted shortcut) | Unblocks development; ground truth for attribution | ✅ [`data/synthetic.py`](../src/ids_shortcuts/data/synthetic.py), documented in [`docs/data.md`](data.md#synthetic-dataset-planted-ground-truth) |
| CIC-IDS2017, corrected re-release (Liu et al., CNS 2022): 5 weekdays, 2.1M flows, 84 features, 8 families | Main study | ✅ [`data/cicids2017.py`](../src/ids_shortcuts/data/cicids2017.py), `scripts/build_cicids2017.py` |
| UNSW-NB15 | Cross-dataset (stretch) | ⏳ stub: [`data/unswnb15.py`](../src/ids_shortcuts/data/unswnb15.py) |

### 4.2 Setups (splits)
| Setup | Train | Test | Purpose |
|---|---|---|---|
| `random` | 80% of shuffled flows (stratified) | 20% | The "usual" number, our upper reference |
| `temporal` | Mon–Wed | Thu–Fri | Generalisation to later days / unseen attack types |
| `shortcut_removal` | same rows as `random` | same rows as `random` | Drop suspected artefact features (`SHORTCUT_CANDIDATES`) |
| `cross_dataset` | dataset A | dataset B (shared features) | Transfer (phase 5 stretch) |

Implemented in [`eval/splits.py`](../src/ids_shortcuts/eval/splits.py).

### 4.3 Models
| Model | Owner | Issue | File |
|---|---|---|---|
| Dummy majority / stratified | Devaansh | – | [`models/dummy.py`](../src/ids_shortcuts/models/dummy.py) ✅ |
| XGBoost (baseline) | Chirag | [#1](https://github.com/Ionate-Technologies/ids-shortcuts/issues/1) | [`models/xgb.py`](../src/ids_shortcuts/models/xgb.py) |
| MLP | Chirag | [#2](https://github.com/Ionate-Technologies/ids-shortcuts/issues/2) | [`models/mlp.py`](../src/ids_shortcuts/models/mlp.py) |
| 1D-CNN | Devaansh | [#10](https://github.com/Ionate-Technologies/ids-shortcuts/issues/10) | [`models/cnn1d.py`](../src/ids_shortcuts/models/cnn1d.py) |
| FT-Transformer | Devaansh | [#11](https://github.com/Ionate-Technologies/ids-shortcuts/issues/11) | [`models/ft_transformer.py`](../src/ids_shortcuts/models/ft_transformer.py) |
| Autoencoder (benign-only) | Devaansh | [#12](https://github.com/Ionate-Technologies/ids-shortcuts/issues/12) | [`models/autoencoder.py`](../src/ids_shortcuts/models/autoencoder.py) |

### 4.4 Rules (apply to every model)
- Same preprocessed features, same HPO budget (`hpo.n_trials`, `hpo.timeout_min`), **3 seeds** (0, 1, 2).
- Metrics: **macro-F1**, per-class recall, **PR-AUC**, **FPR at fixed recall** (0.95), **ECE** (15 bins), training compute (wall-clock seconds; GPU-hours where applicable).
- **Accuracy is logged but never a headline number.**

### 4.5 Leakage hygiene (enforced in [`data/loaders.py`](../src/ids_shortcuts/data/loaders.py) / [`preprocess.py`](../src/ids_shortcuts/preprocess.py))
- Identifier columns (Flow ID, Source/Destination IP, Timestamp) dropped at load time.
- Exact duplicate flows removed **before** splitting → no copy can be in two splits.
- Validation carved from train only (stratified, seeded).
- Imputation + scaling fit on train only; models never see the preprocessor.

### 4.6 Label mode
Under `temporal`, several CIC-IDS2017 attack classes appear only on Thu–Fri (web
attacks, infiltration, botnet, PortScan, DDoS). So every config carries
`label_mode: binary | multiclass`, and `binary` is the default for `temporal`.
In multiclass mode, test rows of classes unseen in train are coded `-1`. Per-class
recall and macro-F1 use only classes present in both train and test, and the
exclusions are logged (`excluded_classes`). Detection metrics (PR-AUC, FPR@recall)
use all test rows. Details: [`eval/metrics.py`](../src/ids_shortcuts/eval/metrics.py).

## 5. Requirements by phase

Legend: ✅ = done on `main`. Each unchecked box has an owner and an issue.

### 5.0 Timeline

Start **Mon 1 Dec 2026**, finish **Sat 19 Dec 2026**. The phases overlap on purpose:
Chirag's model and attribution work runs on synthetic data, so it doesn't wait for
the real-data pipeline.

| Phase | Window | Target | Critical path |
|---|---|---|---|
| 1 Foundations | Dec 1 – Dec 4 | **Dec 4** | CIC-IDS2017 canonical parquet (#7) unblocks real runs |
| 2 Baselines | Dec 1 – Dec 8 | **Dec 8** | XGBoost (#1) on synthetic by Dec 3, on CIC by Dec 8 |
| 3 Deep models | Dec 5 – Dec 12 | **Dec 12** | Kaggle GPU runs for MLP/CNN/FT-T/AE |
| 4 Attribution & analysis | Dec 3 – Dec 15 | **Dec 15** | Validated on synthetic first (#4 by ~Dec 9) |
| 5 Cross-dataset (stretch) | Dec 13 – Dec 16 | Dec 16 | Dropped if phase 3/4 slip |
| 6 Ship | Dec 16 – Dec 19 | **Dec 19** | Final README, write-up, figures |

### Phase 1: Foundations ([milestone](https://github.com/Ionate-Technologies/ids-shortcuts/milestone/1))
Harness (done in the scaffold):
- [x] `SplitBundle` / `TrainView` / `BaseModel` / `RunConfig` contracts (`data/loaders.py`, `models/base.py`, `config.py`)
- [x] Synthetic CIC-shaped dataset with planted shortcut, Thu/Fri-only classes and duplicates (`data/synthetic.py`)
- [x] Identifier drop, pre-split dedup, train-only val carve, train-only scaling (`data/loaders.py`, `data/dedup.py`, `preprocess.py`)
- [x] `random` / `temporal` / `shortcut_removal` splits; `cross_dataset` stub (`eval/splits.py`)
- [x] Metrics incl. absent-class handling, hand-checked tests (`eval/metrics.py`)
- [x] Registry + dummy baselines + stubs with owners + model conformance test (`models/`, `tests/test_model_contract.py`)
- [x] `run.py` end to end → `results/results.csv` + `results/runs/<run_id>/` (`runner.py`)
- [x] Config generator and gap-table script (`scripts/`)
- [x] CI: lint, format, tests; separate job with xgb + torch extras (`.github/workflows/ci.yml`)

Real data (Devaansh):
- [x] CIC-IDS2017 download + cleaning → canonical parquet + manifest. [#7](https://github.com/Ionate-Technologies/ids-shortcuts/issues/7) · `data/cicids2017.py`
- [x] Decide: original release vs corrected re-release → **corrected (CNS2022)**, see `docs/data.md`. [#7](https://github.com/Ionate-Technologies/ids-shortcuts/issues/7)
- [x] Real splits + dedup on CIC-IDS2017; dummy baselines on all cicids2017 configs (`results/tables/`). [#8](https://github.com/Ionate-Technologies/ids-shortcuts/issues/8)
- [x] Dataset licence, citation and size confirmed (`docs/data.md#licence--citation`). [#9](https://github.com/Ionate-Technologies/ids-shortcuts/issues/9) · `docs/data.md`
- [x] Literature pass on known CIC-IDS2017 / UNSW-NB15 flaws (both; first pass done, keep appending). [#13](https://github.com/Ionate-Technologies/ids-shortcuts/issues/13) · `docs/related_work.md`

**Done when:** `run.py` produces dummy-baseline rows for synthetic *and* cicids2017 in every setup. ✅ cicids2017 rows in `results/results.csv` (temporal is binary-only on CIC; see docs/data.md).

### Phase 2: Baselines ([milestone](https://github.com/Ionate-Technologies/ids-shortcuts/milestone/2))
- [x] **XGBoost** passes the conformance test; runs all setups × label modes; imbalance handling documented. [#1](https://github.com/Ionate-Technologies/ids-shortcuts/issues/1) · `models/xgb.py` (Chirag)
- [x] **MLP** (torch, CPU-runnable): early stopping on val macro-F1, class weighting. [#2](https://github.com/Ionate-Technologies/ids-shortcuts/issues/2) · `models/mlp.py` (Chirag)
- [x] **HPO wrapper** (Optuna): same `n_trials` for every model, val only, best params in the results row. [#3](https://github.com/Ionate-Technologies/ids-shortcuts/issues/3) · `hpo.py` (Chirag)
- [x] XGBoost + MLP results on synthetic and CIC-IDS2017, 3 seeds, in `results/results.csv`

**Done when:** the gap table has XGBoost + MLP rows for all three setups on CIC-IDS2017.

### Phase 3: Deep models ([milestone](https://github.com/Ionate-Technologies/ids-shortcuts/milestone/3))
- [x] **1D-CNN**. [#10](https://github.com/Ionate-Technologies/ids-shortcuts/issues/10) · `models/cnn1d.py` (Devaansh, Chirag assisting)
- [x] **FT-Transformer**. [#11](https://github.com/Ionate-Technologies/ids-shortcuts/issues/11) · `models/ft_transformer.py` (Devaansh, Chirag assisting)
- [x] **Autoencoder**, benign-only, threshold chosen on val. [#12](https://github.com/Ionate-Technologies/ids-shortcuts/issues/12) · `models/autoencoder.py` (Devaansh, Chirag assisting)
- [ ] Deep-model runs on Kaggle 2×T4 with GPU-hours logged (`scripts/kaggle/README.md`)

### Phase 4: Attribution & analysis ([milestone](https://github.com/Ionate-Technologies/ids-shortcuts/milestone/4))
- [x] **Permutation importance + SHAP**: must recover the planted shortcut on synthetic data. [#4](https://github.com/Ionate-Technologies/ids-shortcuts/issues/4) · `eval/attribution/permutation.py`, `shap_attr.py` (Devaansh)
- [x] **Single-feature probes**: depth-limited tree per feature, per-feature macro-F1. [#5](https://github.com/Ionate-Technologies/ids-shortcuts/issues/5) · `eval/attribution/probes.py` (Devaansh)
- [x] **Counterfactual shortcut tests**: flip rate when only shortcut features change. [#6](https://github.com/Ionate-Technologies/ids-shortcuts/issues/6) · `eval/attribution/counterfactual.py` (Devaansh)
- [x] Figures in `results/figures/` for the gap table and top attributions per model (#32)

### Phase 5: Cross-dataset (stretch) ([milestone](https://github.com/Ionate-Technologies/ids-shortcuts/milestone/5))
**Dropped** (2026-12-14) to finish on time; listed as a limitation in the write-up. The
`cross_dataset` split remains a stub.
- [ ] UNSW-NB15 loader (`data/unswnb15.py`)
- [ ] Shared CIC-IDS2017 ↔ UNSW-NB15 feature mapping (`docs/data.md#cross-dataset-feature-mapping`)
- [ ] `cross_dataset` split implemented and added to `gen_configs.py`

### Phase 6: Ship ([milestone](https://github.com/Ionate-Technologies/ids-shortcuts/milestone/6))
- [x] Final README ([#36](https://github.com/Ionate-Technologies/ids-shortcuts/issues/36))
- [x] Write-up + figures, CC-BY-4.0 ([#37](https://github.com/Ionate-Technologies/ids-shortcuts/issues/37)) · [docs/writeup.md](writeup.md)
- [x] Reproduction guide: from raw download to every number in the write-up ([#38](https://github.com/Ionate-Technologies/ids-shortcuts/issues/38)) · [docs/reproduce.md](reproduce.md)
- [ ] Make the repository public

## 6. Acceptance criteria for the whole study
- [x] Every number in the write-up traces to a `results.csv` row (git SHA + config hash) or a `results/attribution/` row (git SHA + run_id)
- [x] All models ran with the same HPO budget (0 trials: defaults for every model) and 3 seeds
- [x] Leakage tests pass on the real data (no cross-split duplicates, no identifiers, train-only scaling) · `tests/test_real_data.py` (skipped in CI, which has no data)
- [x] Attribution methods validated on the synthetic planted shortcut before being applied to CIC-IDS2017

## 7. Risks and open decisions
| Item | Owner | Status |
|---|---|---|
| Original vs corrected CIC-IDS2017 release | Devaansh | **Decided**: corrected (CNS2022); original as a later comparison row ([#7](https://github.com/Ionate-Technologies/ids-shortcuts/issues/7)) |
| Dataset licences (no re-hosting; UNSW-NB15 is academic-only) | Devaansh | **Resolved**: no copies anywhere, Kaggle downloads from source. UNSW-NB15 OK: the study is open-source academic research ([#9](https://github.com/Ionate-Technologies/ids-shortcuts/issues/9)) |
| Full CIC-IDS2017 (~2.8M flows) may be slow for SHAP / FT-Transformer | Both | Subsample for attribution; document it |
| Multiclass `temporal` compares different class sets than `random` | Both | Report binary as the headline for temporal; log exclusions |
| `shortcut_removal` re-creates 34,315 cross-split duplicates on CIC-IDS2017 | Devaansh | **Decided**: keep the rows identical to `random`; the gap is a lower bound (`docs/data.md#dedup-on-cic-ids2017`) |
| Contribution model | Devaansh | Fork PRs; a maintainer reviews and merges |

## 8. Where things live
| I want to… | Go to |
|---|---|
| Set up and run the smoke test | [CONTRIBUTING.md](../CONTRIBUTING.md#setup-3-commands) |
| Add a model | [CONTRIBUTING.md → Adding a model](../CONTRIBUTING.md#adding-a-model), [`models/base.py`](../src/ids_shortcuts/models/base.py) |
| Understand the data contract | [`data/loaders.py`](../src/ids_shortcuts/data/loaders.py) (`SplitBundle`), [`data/schema.py`](../src/ids_shortcuts/data/schema.py) |
| See the planted shortcut ground truth | [`docs/data.md`](data.md#synthetic-dataset-planted-ground-truth) |
| Write attribution code | [`eval/attribution/README.md`](../src/ids_shortcuts/eval/attribution/README.md) |
| Change run settings | [`configs/_base.yaml`](../configs/_base.yaml) → `uv run python scripts/gen_configs.py` |
| See results | [`results/results.csv`](../results/results.csv), `uv run python scripts/make_results_table.py` |
| Run on Kaggle GPUs | [`scripts/kaggle/README.md`](../scripts/kaggle/README.md) |
| The study design in one page | [`docs/brief.md`](brief.md) |
