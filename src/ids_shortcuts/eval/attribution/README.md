# `eval/attribution/`

The phase-4 attribution methods. Owner: Devaansh (#4, #5, #6).

| Issue | Module to add | What it returns |
|---|---|---|
| #4 Permutation importance + SHAP | `permutation.py`, `shap_attr.py` (done) | permutation: macro-F1 (and PR-AUC) drop when one test column is shuffled. SHAP: mean \|SHAP\| per feature, overall and per class (`TreeExplainer` for XGBoost, `PermutationExplainer` with a train background otherwise) |
| #5 Single-feature probes | `probes.py` (done) | test macro-F1 of a depth-3 tree trained on each feature alone; needs no model |
| #6 Counterfactual shortcut tests | `counterfactual.py` (done) | prediction flip rate when only shortcut features are perturbed. Run it with `scripts/run_counterfactual.py` |

Run #4 and #5 on finished runs with `scripts/run_attribution.py --method permutation|shap|probe <run dirs>`.
It rebuilds each run with [`runs.py`](runs.py) (loads `<run>/model`, or refits from the run's config),
checks the rebuilt model's macro-F1 against the logged one, and appends to
`results/attribution/<method>.csv`. `scripts/make_figures.py` turns those files into figures.

## Contract

Implement the `Attribution` protocol in [`base.py`](base.py):

```python
class PermutationImportance:
    name = "permutation"

    def __init__(self, n_repeats: int = 5, seed: int = 0): ...
    def explain(
        self, model, bundle
    ) -> pd.DataFrame:  # columns: feature, importance, method, class_name
        ...
```

Then validate the output with `validate_frame(df, bundle.feature_names)`.

## The known answer (synthetic data)

The synthetic dataset has a planted shortcut (see [`docs/data.md`](../../../../docs/data.md#synthetic-dataset-planted-ground-truth)):

- `Init_Win_bytes_forward == 29200` marks ~97% of attacks on Mon–Wed, but only ~25% on Thu–Fri.
- `Destination Port == 8080` marks DoS on Mon–Wed only.

**Acceptance test for #4:** train XGBoost on `synthetic / temporal / binary`. Then
`top_k(perm_df, k=3)` must contain `"Init_Win_bytes_forward"`. This is in
`tests/test_attribution.py`, along with SHAP and probe checks.

`shap` is in the `attr` extra: `uv sync --extra attr`.
