# Study brief (one page)

**Question.** Do intrusion-detection models trained on CIC-IDS2017 learn attack
behaviour, or dataset shortcuts (capture artefacts and easy splits)?

**Datasets.** CIC-IDS2017 first (5 weekday captures, ~80 CICFlowMeter features,
benign + ~14 attack types). UNSW-NB15 later for cross-dataset tests (stretch).
A synthetic CIC-shaped dataset with a planted shortcut is used for development
and to validate attribution methods.

**Models.** XGBoost (baseline), MLP, 1D-CNN, FT-Transformer, and an autoencoder
trained on benign traffic only (it flags high reconstruction error). Dummy baselines
give a floor.

**Setups.**
- `random`: shuffle all flows, stratified 80/20.
- `temporal`: train Mon–Wed, test Thu–Fri.
- `shortcut_removal`: same rows as `random`, minus suspected artefact features
  (ports, TCP window/TTL-like fields; IPs and timestamps are already dropped as identifiers).
- `cross_dataset`: train on one dataset, test on the other over a shared feature set (stub).

**Rules.** Same preprocessed features and HPO budget for every model, 3 seeds.
Metrics: macro-F1, per-class recall, PR-AUC, FPR at 95% recall, ECE, training compute.
Accuracy is logged, never headlined.

**Leakage hygiene, enforced by the harness.** Drop identifiers at load time;
de-duplicate identical flows before splitting; fit scalers/encoders on train only;
validation from train only.

**Label mode.** Several attack classes exist only on Thu–Fri, so `temporal` defaults
to `binary`. In multiclass, per-class recall is reported only for classes present in
both train and test, and the excluded classes are logged.

**Headline result.** For each model: the drop from the `random` score to the honest
splits. Then attribution (permutation/SHAP, single-feature probes, counterfactual
perturbations) to show which features explain the drop.

<!-- ok-to-test smoke test; this PR will be closed without merging -->
