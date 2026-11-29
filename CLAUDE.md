# CLAUDE.md

Guidance for AI coding assistants working in this repo. Humans: start with
[README.md](README.md), [docs/PRD.md](docs/PRD.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Project
`ids-shortcuts` is a reproducible case study testing whether intrusion-detection models
(XGBoost, MLP, 1D-CNN, FT-Transformer, autoencoder) learn real attack patterns or
dataset shortcuts in CIC-IDS2017. The headline result is the drop from the `random`
split score to honest splits (`temporal`, `shortcut_removal`).

## Commands
```bash
uv sync --extra dev                    # + --extra xgb --extra torch --extra attr --extra hpo
uv run pytest                          # all synthetic, CPU
uv run ruff check . && uv run ruff format --check .
uv run python scripts/gen_configs.py   # regenerate configs/generated/ (commit the result)
uv run python run.py --config configs/generated/synthetic/dummy_majority_random_multiclass_seed0.yaml
uv run python scripts/make_results_table.py
```

## Contracts (short form)
- `load_split(dataset, setup, label_mode, seed) -> SplitBundle` (`data/loaders.py`): X/y for
  train/val/test, `feature_names`, `class_names` (train classes, benign first),
  `label_mode`, `meta`. Test rows of classes unseen in train have `y == -1`.
- `BaseModel` (`models/base.py`): `fit(TrainView) -> FitInfo`, `predict_proba(X) -> (n, n_classes)`,
  `predict`, `feature_importance`, `save`/`load`. Register with `@register("name")`.
  Models get preprocessed data only and never see test data in `fit`.
- `RunConfig` (`config.py`): `model`, `data`, `seed`, `hpo`, `eval`, `output_dir`; unknown keys rejected.
- `run.py` → one row in `results/results.csv` + `results/runs/<run_id>/`.
- New models must pass `tests/test_model_contract.py` (automatic once not a stub).

## Hard rules
- Never commit raw or processed data (`data_cache/`, `*.parquet`, CSV captures).
- Never fit anything on test data (scalers, thresholds, early stopping, HPO).
- Never use accuracy as the headline metric.
- Keep models to the `BaseModel` interface.
- Don't change `preprocess.py`, `eval/splits.py`, `data/dedup.py` without explicit maintainer OK.
- Don't invent dataset URLs; leave `TODO(devaansh)` instead.
