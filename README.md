# ids-shortcuts

> **Do intrusion-detection models learn attacks, or dataset shortcuts?**

[![CI](https://github.com/Ionate-Technologies/ids-shortcuts/actions/workflows/ci.yml/badge.svg)](https://github.com/Ionate-Technologies/ids-shortcuts/actions/workflows/ci.yml)

Models trained on CIC-IDS2017 routinely report near-perfect scores. This repo tests
how much of that comes from **shortcuts**: capture artefacts (ports, TCP window/TTL-like
fields, IPs, timestamps) and random splits that leak near-duplicate flows. Every
model gets the same leakage-safe data, the same HPO budget and 3 seeds. We measure the
**drop from the `random` split score to honest splits**, then use attribution to show
which features explain it.

> 🚧 **Work in progress.** This README is the working "start here" page. The final
> README (with results and figures) will be written in Phase 6.

## Start here

| If you want to… | Read |
|---|---|
| Understand the goals, design and what's left (checkbox tracker) | **[docs/PRD.md](docs/PRD.md)** |
| Set up, branch, open a PR, add a model | [CONTRIBUTING.md](CONTRIBUTING.md) |
| See the study design on one page | [docs/brief.md](docs/brief.md) |
| Know the data quirks and the synthetic planted shortcut | [docs/data.md](docs/data.md) |
| Pick up work | [Issues](https://github.com/Ionate-Technologies/ids-shortcuts/issues) · [Milestones](https://github.com/Ionate-Technologies/ids-shortcuts/milestones) · [Linear](https://linear.app/ionatetechnologies/project/ids-shortcuts-project-03051b37039a) |

## Setups

| Setup | Train | Test | What it tests |
|---|---|---|---|
| `random` | 80% shuffled flows | 20% | The usual (optimistic) number |
| `temporal` | Mon–Wed | Thu–Fri | Later days, unseen attack types |
| `shortcut_removal` | same rows as `random` | same rows as `random` | Without suspected artefact features |
| `cross_dataset` | CIC-IDS2017 | UNSW-NB15 (shared features) | Transfer *(stretch)* |

## Quickstart (synthetic data, CPU, ~2 min)

```bash
uv sync --extra dev
uv run pytest
uv run python run.py -c "configs/generated/synthetic/dummy_majority_*_seed0.yaml" --output-dir results/local
uv run python scripts/make_results_table.py --results results/local/results.csv --out-dir results/local/tables
```

The synthetic dataset mimics CIC-IDS2017's shape and has a **planted shortcut**
(`Init_Win_bytes_forward`, plus `Destination Port` for DoS), so models and attribution
can be checked against a known answer before the real data pipeline lands.

## Repository map

```
src/ids_shortcuts/
  data/         schema, synthetic generator, dedup, load_split -> SplitBundle, dataset loaders
  eval/         splits (4 setups), metrics (absent-class aware), attribution/ (phase 4)
  models/       BaseModel, registry, dummy baselines, model stubs (xgb, mlp, cnn1d, ft_transformer, autoencoder)
  config.py     RunConfig (pydantic, strict)      preprocess.py  train-only scaling
  runner.py     one run end to end                results.py     results.csv logging
configs/        _base.yaml + generated/<dataset>/<model>_<setup>_<label_mode>_seed<k>.yaml
scripts/        gen_configs.py, make_results_table.py, kaggle/
results/        results.csv (committed), runs/ (gitignored), figures/
tests/          leakage, metrics, config, end-to-end, model conformance
docs/           PRD, brief, data notes, related work
```

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 Foundations | Harness on synthetic data · CIC-IDS2017 pipeline | 🟡 harness ✅, real data ⏳ |
| 2 Baselines | XGBoost, MLP, HPO | ⏳ |
| 3 Deep models | 1D-CNN, FT-Transformer, autoencoder | ⏳ |
| 4 Attribution | Permutation/SHAP, probes, counterfactuals | ⏳ |
| 5 Cross-dataset | UNSW-NB15 *(stretch)* | ⏳ |
| 6 Ship | Write-up, final README, public release | ⏳ |

## Licences

- **Code:** [Apache-2.0](LICENSE).
- **Write-up, docs and figures** (`docs/`, `results/figures/`): [CC-BY-4.0](LICENSE-docs).
- **Datasets are not redistributed here.** CIC-IDS2017 (corrected release, Liu et al. 2022,
  derived from Sharafaldin et al. 2018) and UNSW-NB15 (academic use) are subject to their own
  terms. `scripts/build_cicids2017.py --download` fetches from the original host. See
  [docs/data.md](docs/data.md#licence--citation) for the terms and required citations.

## Authors

Devaansh Pathak · Chirag Kalra (Ionate Technologies)
