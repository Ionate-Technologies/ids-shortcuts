# Reproducing the results

This guide goes from an empty machine to every number and figure in the
[write-up](writeup.md). Each step lists the command and what it writes. Everything
except the deep-model training runs on a laptop CPU.

Every row of [`results/results.csv`](../results/results.csv) records the `git_sha` of the
commit that produced it, `git_dirty` (always `False` for committed rows), the
`config_hash` of its config and the `device`. To reproduce one row exactly, check out
its `git_sha` and run its config from `configs/generated/`.

## 1. Environment

Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). The lock file pins every dependency.

```bash
git clone https://github.com/Ionate-Technologies/ids-shortcuts.git
cd ids-shortcuts
uv sync --extra dev --extra xgb --extra torch --extra attr --extra figures --locked
uv run pytest            # synthetic data only, a few minutes on CPU
```

Once the data is built (step 2), the same command also runs the leakage checks on the
real splits in `tests/test_real_data.py`: no identifiers, no cross-split duplicates,
days split as intended, scaling fit on train only.

For a CUDA build of torch (GPU runs), reinstall it from the PyTorch index and call
`.venv/bin/python` directly, because `uv run` would put the CPU build back:

```bash
uv pip install -p .venv --reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

## 2. Data

The dataset is **not** in this repository (see [docs/data.md](data.md#licence--citation)
for its terms and the citations you owe). The build script downloads the corrected
CIC-IDS2017 release (Engelen et al. / Liu et al. 2022) from its original host, cleans it
and writes a canonical parquet plus a manifest:

```bash
uv run python scripts/build_cicids2017.py --download
# -> data_cache/cicids2017/{cicids2017.parquet, manifest.json}
```

The manifest's `sha256` must be
`5dcd83bbe685caf3a7c09e118cb11c1636b5beaf31b48d4924bee06223c556ca`. If it differs, the
download or the cleaning changed, and the numbers below will not match.
`uv run python scripts/report_splits.py` prints the split sizes and class counts.

## 3. Training runs → `results/results.csv`

One config per (model, dataset, setup, label mode, seed) lives in `configs/generated/`.
They are generated from `configs/_base.yaml`; `uv run python scripts/gen_configs.py --check`
confirms they are current.

```bash
# CPU: dummy baselines, XGBoost, MLP (logged fit time: XGBoost 0.3 h, MLP 2.8 h for 15 runs each)
uv run python run.py -c "configs/generated/cicids2017/dummy_*.yaml"
uv run python run.py -c "configs/generated/cicids2017/xgb_*.yaml"
uv run python run.py -c "configs/generated/cicids2017/mlp_*.yaml"

# GPU: 1D-CNN, FT-Transformer, autoencoder (3.8 GPU-hours in total on one L4/A10G)
.venv/bin/python run.py --device cuda -c "configs/generated/cicids2017/cnn1d_*.yaml"
.venv/bin/python run.py --device cuda -c "configs/generated/cicids2017/ft_transformer_*.yaml"
.venv/bin/python run.py --device cuda -c "configs/generated/cicids2017/autoencoder_*.yaml"
```

Each run appends one row to `results/results.csv` and writes `results/runs/<run_id>/`
(config, metrics, the fitted preprocessor and, for the deep models, the model). Use
`--output-dir results/local` to keep your rows apart from the committed ones.

The committed training rows came from these commits (all with `git_dirty = False`):

| Model | Commit | Device |
|---|---|---|
| dummy baselines | `03e3b85` | CPU |
| XGBoost | `585581b` | CPU |
| MLP | `b6ebabb` | CPU |
| 1D-CNN, FT-Transformer | `0c12f72` | NVIDIA L4 |
| Autoencoder | `881563a` | NVIDIA A10G |

[`scripts/kaggle/README.md`](../scripts/kaggle/README.md) shows how to run the GPU configs
in a free Kaggle notebook. We used AWS `g6.2xlarge`/`g5.2xlarge` instances instead;
the commands are the same.

## 4. Gap tables

```bash
uv run python scripts/make_results_table.py --metric macro_f1
uv run python scripts/make_results_table.py --metric pr_auc
uv run python scripts/make_results_table.py --metric fpr_at_recall
# -> results/tables/gap_<metric>.{csv,md}
```

Each table gives mean ± std over the 3 seeds, per model and setup, and the gap from
`random` to each honest split.

## 5. Attribution → `results/attribution/`

These read the finished runs in `results/runs/`. Saved deep models are loaded;
XGBoost and MLP are refit from their config and seed (both scripts print the refit
model's macro-F1 next to the logged one).

```bash
M="xgb mlp cnn1d ft_transformer autoencoder"
# Counterfactual shortcut tests (#6): every CIC run of the five models, all seeds
uv run python scripts/run_counterfactual.py --max-rows 50000 --n-repeats 3 \
  $(for m in $M; do ls -d results/runs/${m}_cicids2017_*; done)
# Single-feature probes (#5): one per split and seed, no model needed
uv run python scripts/run_attribution.py --method probe "results/runs/xgb_cicids2017_*"
# Permutation importance (#4): seed-0 run of each model and split
uv run python scripts/run_attribution.py --method permutation --max-rows 50000 --n-repeats 3 \
  $(for m in $M; do ls -d results/runs/${m}_cicids2017_*_s0_*; done)
# SHAP (#4): TreeExplainer on 2,000 rows for XGBoost; permutation explainer on 500 rows
# for the rest (we ran these on a GPU with --device cuda)
uv run python scripts/run_attribution.py --method shap --max-rows 2000 "results/runs/xgb_cicids2017_*_s0_*"
uv run python scripts/run_attribution.py --method shap --max-rows 500 \
  $(for m in mlp cnn1d ft_transformer autoencoder; do ls -d results/runs/${m}_cicids2017_*_s0_*; done)
```

The committed attribution rows came from `def67e6` and `c945af2` (counterfactual) and `6322b85`
(probes, permutation, SHAP). Rows carry `run_id`, `git_sha` and `git_dirty`, so each attribution number points back
to both the attribution code and the training run.

## 6. Figures → `results/figures/`

```bash
uv run python scripts/make_figures.py
```

PNG and SVG for: the random-vs-honest gap per metric and label mode, the
counterfactual heatmaps, the top features by permutation importance and SHAP, and the
single-feature probes. SVG output is byte-for-byte deterministic.

## Known differences

- **MLP refits are not bit-reproducible.** The MLPs were not saved, and refitting one
  from its config and seed does not give the logged model back. On CPU the difference
  can be large (seed 0 multiclass: 0.947 vs 0.847 logged); the GPU refits used for
  attribution landed within 0.018. The `results.csv` rows are the logged runs; the
  attribution rows report both scores (`macro_f1_check`, `macro_f1_logged`).
- **GPU runs use bf16 autocast.** Expect differences in the third decimal across GPU
  models. The saved 1D-CNN, FT-Transformer and autoencoder models in `results/runs/`
  (not committed; step 3 rebuilds them) reproduce their logged scores to within 1e-5
  when reloaded.
- **HPO.** The committed runs use each model's default hyper-parameters
  (`hpo.n_trials: 0` in `configs/_base.yaml`), the same budget (none) for every model.
  The Optuna wrapper (`hpo.py`) is there to raise it.
