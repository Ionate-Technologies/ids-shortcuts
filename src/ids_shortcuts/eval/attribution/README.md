# `eval/attribution/`

The phase-4 attribution methods. Owners: Chirag (#4, #5), Devaansh (#6).

| Issue | Module to add | What it returns |
|---|---|---|
| #4 Permutation importance + SHAP | `permutation.py`, `shap_attr.py` | importance per feature (global; SHAP also per class) |
| #5 Single-feature probes | `probes.py` | macro-F1 of a depth-limited tree trained on each feature alone |
| #6 Counterfactual shortcut tests | `counterfactual.py` (done) | prediction flip rate when only shortcut features are perturbed. Run it with `scripts/run_counterfactual.py` |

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
`top_k(perm_df, k=3)` must contain `"Init_Win_bytes_forward"`. Put this in
`tests/test_attribution.py`.

`shap` is in the `attr` extra: `uv sync --extra attr`.
