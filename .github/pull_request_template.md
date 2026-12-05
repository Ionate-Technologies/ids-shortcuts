## What & why

<!-- One or two sentences. What does this PR change, and why? -->

Closes #<!-- issue number -->

## How tested

<!-- Fork PRs: CI runs when a maintainer comments /ok-to-test (re-needed after each push). -->

- [ ] `uv run pytest` passes locally
- [ ] `uv run ruff check . && uv run ruff format --check .`
- [ ] For models: `tests/test_model_contract.py` runs against the new model (not skipped)
- [ ] Ran on synthetic configs: `uv run python run.py -c "configs/generated/synthetic/<model>_*.yaml"`

## Results-table rows affected

<!-- Paste the output of `uv run python scripts/make_results_table.py` for the affected rows,
     or write "none". -->

```
```

## Leakage checklist

- [ ] Nothing is fitted on test data (scalers, encoders, thresholds, early stopping, HPO all use train/val)
- [ ] No identifier columns (Flow ID, IPs, Timestamp) used anywhere
- [ ] Model only uses the `TrainView` it's given in `fit()`; no reaching into `SplitBundle.X_test`
- [ ] Doesn't modify `preprocess.py`, `eval/splits.py` or `data/dedup.py`, **or** the other maintainer has explicitly OK'd it below
- [ ] Accuracy is not reported as a headline number
- [ ] No raw or processed data files committed

## Notes for the reviewer

<!-- Anything non-obvious: design choices, follow-ups, open questions. -->
