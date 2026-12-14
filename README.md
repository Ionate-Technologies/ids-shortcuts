# ids-shortcuts

> **Do intrusion-detection models learn attacks, or dataset shortcuts?**

[![CI](https://github.com/Ionate-Technologies/ids-shortcuts/actions/workflows/ci.yml/badge.svg)](https://github.com/Ionate-Technologies/ids-shortcuts/actions/workflows/ci.yml)

Models trained on CIC-IDS2017 routinely report near-perfect scores. This repository
tests how much of that survives an honest evaluation.
- **Models:** XGBoost, MLP, 1D-CNN, FT-Transformer and a benign-only autoencoder.
- **Data:** the corrected CIC-IDS2017 release.
- **Pipeline:** the same leakage-safe pipeline for every model, with 3 seeds and three splits.

Attribution methods (permutation importance, SHAP, single-feature probes, counterfactual
feature swaps) then show which features carry the score. Each method is first checked
against a synthetic dataset with a planted shortcut.

**Read the write-up: [docs/writeup.md](docs/writeup.md).**

## Results in one table

Binary macro-F1, mean ± std over 3 seeds
([full table](results/tables/gap_macro_f1.md)):

| Model | `random` | `temporal` (train Mon–Wed, test Thu–Fri) | `shortcut_removal` |
|---|---|---|---|
| XGBoost | 1.000 ± 0.000 | 0.481 ± 0.069 | 1.000 ± 0.000 |
| MLP | 1.000 ± 0.000 | 0.648 ± 0.001 | 1.000 ± 0.000 |
| 1D-CNN | 1.000 ± 0.000 | 0.596 ± 0.016 | 1.000 ± 0.000 |
| FT-Transformer | 1.000 ± 0.000 | 0.642 ± 0.004 | 1.000 ± 0.000 |
| Autoencoder (benign-only) | 0.894 ± 0.006 | 0.956 ± 0.002 | 0.869 ± 0.014 |
| Dummy (stratified) | 0.500 ± 0.001 | 0.472 ± 0.000 | 0.500 ± 0.001 |

![Random vs honest splits, binary macro-F1](results/figures/gap_macro_f1_cicids2017_binary.png)

- **The random split hides a 0.35–0.52 macro-F1 drop.** Every supervised model is
  perfect on it. On later days, XGBoost falls to the level of a stratified dummy.
- **Removing suspected artefact features doesn't change the random-split score.**
  The split, not the feature set, is what makes the number optimistic.
- **On Thu–Fri, XGBoost is a shortcut detector.** Swapping only four features
  (ports and initial TCP window sizes) to benign values turns 88% of the attacks it
  catches into "benign". Almost all of that comes from `Init_Win_bytes_backward`.
- **The benign-only autoencoder is the one model that does better on the honest split.**
- **Attribution:** on the random split no single feature is needed: ten features each
  reach 0.91–0.93 macro-F1 on their own. On Thu–Fri, a depth-3 tree on `RST Flag Count`
  alone (0.90) beats every trained model.

## Reproduce

```bash
uv sync --extra dev --extra xgb --extra torch --extra attr --extra figures
uv run pytest                                          # synthetic data, CPU
uv run python scripts/build_cicids2017.py --download   # fetches the corrected release, sha256-checked
```

Then follow **[docs/reproduce.md](docs/reproduce.md)**, which goes from the raw
download to every number and figure. Every row of
[`results/results.csv`](results/results.csv) records the commit, config hash and device
that produced it.

To try the harness without the real data (under a minute on CPU):

```bash
uv run python run.py -c "configs/generated/synthetic/xgb_*_seed0.yaml" --output-dir results/local
uv run python scripts/make_results_table.py --results results/local/results.csv --out-dir results/local/tables
```

## Setups

| Setup | Train | Test | What it tests |
|---|---|---|---|
| `random` | 80% of flows, stratified | 20% | the usual (optimistic) number |
| `temporal` | Mon–Wed | Thu–Fri | later traffic, including attack types not seen in training (binary) |
| `shortcut_removal` | same rows as `random` | same rows as `random` | without `Source Port`, `Destination Port`, `Init_Win_bytes_forward/backward` |

**Leakage controls, enforced by the harness and its tests:**
- identifiers are dropped;
- exact duplicates are removed before splitting;
- validation data comes from train;
- scalers are fit on train only;
- nothing is fit on test data.

**Metrics:** macro-F1, PR-AUC, FPR at 95% recall and ECE. Accuracy is logged but never headlined.

## Repository map

```
src/ids_shortcuts/
  data/         CIC-IDS2017 build, synthetic dataset (planted shortcut), dedup, load_split
  eval/         splits, metrics, attribution/ (permutation, SHAP, probes, counterfactual)
  models/       BaseModel + xgb, mlp, cnn1d, ft_transformer, autoencoder, dummy baselines
  runner.py     one run end to end -> results/results.csv + results/runs/<run_id>/
configs/        _base.yaml + generated/<dataset>/<model>_<setup>_<label_mode>_seed<k>.yaml
scripts/        build_cicids2017, gen_configs, make_results_table, run_attribution,
                run_counterfactual, make_figures
results/        results.csv, tables/, attribution/, figures/
docs/           writeup, reproduce, data notes, related work, design (PRD, brief)
```

Contributing and adding a model: [CONTRIBUTING.md](CONTRIBUTING.md). Design and
decisions log: [docs/PRD.md](docs/PRD.md).

## Licences and citation

- **Code:** [Apache-2.0](LICENSE).
- **Write-up, docs and figures** (`docs/`, `results/figures/`): [CC-BY-4.0](LICENSE-docs).
- **Datasets are not redistributed here.** CIC-IDS2017 (corrected release: Liu et al.
  2022 and Engelen et al. 2021, derived from Sharafaldin et al. 2018) is subject to its
  own terms. The build script downloads it from the original host. See
  [docs/data.md](docs/data.md#licence--citation) for the terms and the citations you owe.
- To cite this work, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository").

## Authors

Devaansh Pathak · Chirag Kalra (Ionate Technologies)
