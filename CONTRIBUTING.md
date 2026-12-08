# Contributing

Two maintainers: **Devaansh** ([@DevaanshPathak](https://github.com/DevaanshPathak)) and
**Chirag** ([@ChiragKalra14](https://github.com/ChiragKalra14)).
What we're building and why: [docs/PRD.md](docs/PRD.md).

## Setup (3 commands)

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for you).

```bash
git clone https://github.com/<you>/ids-shortcuts.git && cd ids-shortcuts   # your fork, see below
uv sync --extra dev            # add: --extra xgb / --extra torch / --extra attr / --extra hpo
uv run pytest                  # ~1 min, all synthetic, CPU only
```

Then install the git hooks once: `uv run pre-commit install`.

Smoke test (the phase-1 "done when" check):
```bash
uv run python run.py -c configs/generated/synthetic/dummy_majority_temporal_binary_seed0.yaml --output-dir results/local
uv run python scripts/make_results_table.py --results results/local/results.csv --out-dir results/local/tables
```

## How we work

- **Fork-based PRs.** Chirag has read access: fork `Ionate-Technologies/ids-shortcuts`,
  push branches to your fork, and open PRs against `main`. Only Devaansh merges.
  Keep your fork in sync with `git remote add upstream https://github.com/Ionate-Technologies/ids-shortcuts.git`,
  then `git fetch upstream && git rebase upstream/main`.
- **Branch naming:** `<name>/<short-topic>`, e.g. `chirag/xgb-baseline`, `devaansh/cic-cleaning`.
- **One PR per issue.** Put `Closes #N` in the PR description. Every issue has a Linear twin (ION-*); GitHub is where code discussion happens.
- **The other person reviews.** No self-merges. CI must be green.
- **CI on fork PRs is triggered by a maintainer.** CI doesn't start by itself on a fork PR.
  Once Devaansh has looked at the diff, he comments **`/ok-to-test`** (alias `/retest`) on the
  PR. That runs the full CI (lint, tests, model contract with xgb + torch) on exactly the
  commit he saw, and posts an `ok-to-test` status plus a ✅/❌ comment. **Every new push
  needs a new `/ok-to-test`**: if the PR moved after the comment, the run refuses to test it.
  Run `uv run pytest` locally before asking. How it works: `.github/workflows/ok-to-test.yml`.
- **Protected files.** No PR may change `src/ids_shortcuts/preprocess.py`,
  `src/ids_shortcuts/eval/splits.py` or `src/ids_shortcuts/data/dedup.py` without the
  other maintainer's explicit OK in the PR thread. They define what "leakage-free" means.
- **Tick the PRD.** When your PR completes a requirement in `docs/PRD.md`, tick its checkbox in the same PR.
- Commit messages: `feat(models): ...`, `fix(eval): ...`, `docs: ...`, `test: ...`, `chore: ...`.

## Adding a model

1. Open the stub, e.g. [`src/ids_shortcuts/models/xgb.py`](src/ids_shortcuts/models/xgb.py),
   and replace `StubModel` with `BaseModel`:

   ```python
   from typing import ClassVar
   import numpy as np, pandas as pd
   from ids_shortcuts.models.base import BaseModel, FitInfo, TrainView
   from ids_shortcuts.models.registry import register

   @register("xgb")
   class XGBoostModel(BaseModel):
       owner = "Chirag"
       smoke_params: ClassVar[dict] = {"n_estimators": 20, "max_depth": 3}   # used by the conformance test

       def fit(self, train: TrainView) -> FitInfo:
           self._remember(train)                       # stores class/feature names
           ...                                          # use train.X_train / y_train / X_val / y_val only
           return FitInfo(n_iterations=..., best_val_score=...)

       def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
           ...                                          # shape (n, train.n_classes), rows sum to 1
   ```

   Rules: data arrives **already preprocessed** (no identifiers, already scaled). Never fit
   scalers, never look at test data, seed everything from `self.seed`, respect `self.device`.
   Optional: `feature_importance()` → `pd.Series` indexed by feature name, plus custom `save`/`load`.

2. **Conformance test.** `uv run pytest tests/test_model_contract.py -v`. Your model is
   picked up automatically once it's no longer a stub: shape, rows sum to 1, determinism,
   save/load, for binary *and* multiclass.
3. **Configs.** Add default params to `MODEL_PARAMS` in
   [`scripts/gen_configs.py`](scripts/gen_configs.py), run `uv run python scripts/gen_configs.py`,
   and commit the regenerated `configs/generated/` (CI checks they're fresh).
4. **Run synthetic configs** and paste the table into the PR:
   ```bash
   uv run python run.py -c "configs/generated/synthetic/xgb_*.yaml" --output-dir results/local
   uv run python scripts/make_results_table.py --results results/local/results.csv --out-dir results/local/tables
   ```
5. Optional dependencies (xgboost, torch, …) can be imported at module top level. If the
   extra isn't installed, the registry records the module as unavailable instead of crashing.
   The CI `models` job installs every extra and fails if any model module can't import.


## Hyperparameter Optimization (HPO)

HPO uses Optuna to select model hyperparameters based on
validation macro-F1.

### Adding HPO support to a model

Each model defines a `search_space(trial)` classmethod
alongside its implementation.

Example:

```python
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optuna.trial import Trial

@classmethod
def search_space(cls, trial: Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 40, 160, step=40
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 3, 8
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.3, log=True
        ),
    }
```

### Rules

- Each model owns its search space.
- The shared HPO module handles optimization.
- The objective is validation macro-F1 only.
- Test data must never be used during HPO.
- All models use the same configured trial and time budget.
- A seeded Optuna sampler supports reproducibility.
- The runner refits the model with the selected parameters.
- Selected parameters are recorded in `best_params`.
- `n_trials: 0` disables HPO.

### Running HPO

Install dependencies:

```bash
uv sync --extra hpo --extra xgb
```

Configure the HPO section:

```yaml
hpo:
  n_trials: 2
  metric: macro_f1
  timeout_min: 2
```

Generated configs ship with `n_trials: 0` (HPO off). To try HPO, copy a generated config
outside `configs/generated/` (for example to `results/local/`, which is gitignored), set
`hpo.n_trials`, and run it:

```bash
uv run python run.py -c results/local/xgb_hpo_smoke.yaml --output-dir results/local
```

The tuned values land in the `best_params` column of the results row. If `timeout_min` runs
out before `n_trials` finish, the runner warns, because that model got a smaller budget.
Models with nothing to tune (the dummies) return `{}` from `search_space`.

## Adding an attribution method

See [`src/ids_shortcuts/eval/attribution/README.md`](src/ids_shortcuts/eval/attribution/README.md).
Validate on the synthetic planted shortcut ([docs/data.md](docs/data.md#synthetic-dataset-planted-ground-truth)) before using real data.

## Results

- `results/results.csv` is committed. Only append rows from **clean commits** (`git_dirty=False`) that you intend to keep.
- `results/runs/` is gitignored (predictions, models, metrics.json).
- For scratch work use `--output-dir results/local` (gitignored).

## Hard rules

- Never commit raw or processed data.
- Never fit anything on test data.
- Never use accuracy as the headline metric.
- Keep models to the `BaseModel` interface.
